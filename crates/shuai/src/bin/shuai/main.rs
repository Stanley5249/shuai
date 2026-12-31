//! Plays, watches and compares generals.io bots.
//!
//! A bot is a client of a server, whether that runs here or at generals.io. Only the arena
//! plays without one.

mod account;
mod arena;
mod bot;
mod device;
mod duel;
mod join;
mod runs;
mod spec;
mod storage;

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand, ValueEnum};
use miette::{IntoDiagnostic, Result, WrapErr, miette};
use shuai::prelude::*;
use shuai_server::{Config, Server, Timing};
use shuai_store::{Setting, Store};
use tokio_util::sync::CancellationToken;
use tracing_subscriber::{EnvFilter, filter::LevelFilter};

use crate::device::{Compute, ComputeArgs, Device};
use crate::join::{At, DEFAULT_ROOM, Entry};
use crate::spec::Spec;

const DEFAULT_PORT: u16 = 8080;

/// Play, watch and compare generals.io bots.
///
/// A <BOT> is `policy[key=value,...]:model`, such as `V4800`, `planned:V4800` or
/// `rollout[games=64,depth=16]:other/model.safetensors`. A bare name or SHA-256 prefix identifies
/// an archived model. The policies are raw (the default), planned, rollout
/// and served.
#[derive(Debug, Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Manage the archived models.
    #[command(subcommand)]
    Model(storage::Model),
    /// Inspect and migrate research records.
    #[command(subcommand)]
    Storage(storage::Storage),
    /// Play against a bot in the browser, or watch several bots play each other.
    Play(PlayArgs),
    /// Let a bot join a room on this computer or at generals.io.
    Join(JoinArgs),
    /// Run the local server and its page.
    Serve(ServeArgs),
    /// Compare a bot with others on paired maps at full speed, without a server.
    Arena(arena::Args),
    /// Play formal games between separate processes, and audit them.
    Duel(duel::Args),
    /// Audit a formal run again.
    Audit { folder: PathBuf },
    /// Manage the generals.io accounts of the bots.
    #[command(subcommand)]
    Account(account::Command),
    /// Show the defaults, or change one: the account, bot, device or room.
    Config {
        setting: Option<Setting>,
        #[arg(requires = "setting")]
        value: Option<String>,
    },
    /// Print the folder of the accounts, models, runs and replays.
    Directory,
}

#[derive(Debug, clap::Args)]
struct ServeArgs {
    #[arg(long, default_value_t = DEFAULT_PORT)]
    port: u16,
    /// Play every game on the map of this seed.
    #[arg(long)]
    seed: Option<u64>,
}

#[derive(Debug, clap::Args)]
struct PlayArgs {
    /// One bot to play against, or more to watch. Without any, the default bot plays.
    bots: Vec<Spec>,
    #[arg(long)]
    room: Option<String>,
    #[command(flatten)]
    compute: ComputeArgs,
    #[command(flatten)]
    server: ServeArgs,
}

#[derive(Debug, clap::Args)]
struct JoinArgs {
    /// Without one, the default bot plays.
    bot: Option<Spec>,
    /// Where to play: local, generals or the URL of a server.
    #[arg(long, default_value = "local")]
    at: At,
    /// The account at generals.io, instead of the default one or the user ID in
    /// `GENERALS_IO_USER_ID`.
    #[arg(long)]
    account: Option<String>,
    /// The room to stay in. Without it, each match at generals.io gets a new room.
    #[arg(long)]
    room: Option<String>,
    /// Queue for the public 1v1 ladder of generals.io. Get permission for the bot first.
    #[arg(long, conflicts_with = "room")]
    ladder: bool,
    /// Stop after this many matches.
    #[arg(long)]
    matches: Option<std::num::NonZeroU32>,
    #[command(flatten)]
    compute: ComputeArgs,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::builder()
                .with_default_directive(LevelFilter::INFO.into())
                .from_env_lossy(),
        )
        .init();
    match Cli::parse().command {
        Command::Model(cmd) => storage::model(cmd),
        Command::Storage(cmd) => storage::storage(cmd),
        Command::Arena(args) => arena::run(&args),
        Command::Audit { folder } => duel::audit(&folder),
        Command::Directory => {
            println!("{}", shuai_store::directory()?.display());
            Ok(())
        }
        command => tokio::runtime::Runtime::new()
            .into_diagnostic()?
            .block_on(online(command)),
    }
}

/// Runs the commands that wait for a server or the store.
async fn online(command: Command) -> Result<()> {
    let shutdown = CancellationToken::new();
    match command {
        Command::Duel(args) => return duel::run(args).await,
        Command::Account(command) => return account::run(command).await,
        Command::Config { setting, value } => return config(setting, value).await,
        Command::Serve(args) => {
            let server = bind(&args).await.into_diagnostic();
            let server = server.wrap_err_with(|| format!("port {} is in use", args.port))?;
            println!("Serving {}", server.url().into_diagnostic()?);
            tokio::select! {
                ending = server.run() => ending.into_diagnostic()?,
                () = cancel_on_ctrl_c(shutdown) => {}
            }
        }
        Command::Join(args) => {
            tokio::spawn(cancel_on_ctrl_c(shutdown.clone()));
            let user_id = join::user_id(&args.at, args.account.as_deref()).await?;
            let bot = match args.bot {
                Some(bot) => bot,
                None => default_bot().await?,
            };
            let room = match &args.at {
                At::Local(_) => Some(local_room(args.room).await?),
                At::Generals | At::Other(_) => args.room,
            };
            let mut entry = Entry::new(args.at, room, args.matches, user_id);
            if args.ladder {
                entry = entry.on_ladder()?;
            }
            let compute = compute(args.compute).await?;
            join::run(&[bot], &entry, compute, &shutdown, || {}).await?;
        }
        Command::Play(args) => {
            tokio::spawn(cancel_on_ctrl_c(shutdown.clone()));
            play(args, &shutdown).await?;
        }
        Command::Storage(_)
        | Command::Model(_)
        | Command::Arena(_)
        | Command::Audit { .. }
        | Command::Directory => {
            unreachable!("they wait for nothing")
        }
    }
    Ok(())
}

/// Shows every setting, or changes one.
async fn config(setting: Option<Setting>, value: Option<String>) -> Result<()> {
    let store = Store::open().await?;
    if let (Some(setting), Some(value)) = (setting, value) {
        if setting == Setting::Bot {
            let bot: Spec = value.parse().map_err(|error| miette!("{error}"))?;
            bot.validate_options()?;
            runs::inputs(&[bot], Device::DEFAULT)?;
        }
        if setting == Setting::Device {
            device(&value)?;
        }
        return store.set(setting, &value).await;
    }
    let settings = store.contents().await?.settings;
    for known in Setting::ALL {
        if setting.is_none_or(|setting| setting == known) {
            let value = settings.get(&known).map_or("(not set)", String::as_str);
            println!("{}: {value}", known.name());
        }
    }
    Ok(())
}

fn device(name: &str) -> Result<Device> {
    Device::from_str(name, false).map_err(|_| {
        let known: Vec<_> = (Device::value_variants().iter())
            .map(|device| device.name())
            .collect();
        miette!("`{name}` is not one of {}", known.join(", "))
    })
}

/// Fills in the default device.
async fn compute(args: ComputeArgs) -> Result<Compute> {
    let default = match args.device {
        Some(device) => device,
        None => (Store::open().await?.setting(Setting::Device).await?)
            .map_or(Ok(Device::DEFAULT), |name| device(&name))?,
    };
    Ok(args.or(default))
}

async fn default_bot() -> Result<Spec> {
    (Store::open().await?.setting(Setting::Bot).await?)
        .ok_or_else(|| miette!("name a bot, or choose a default with `shuai config bot <bot>`"))?
        .parse()
        .map_err(|error| miette!("{error}"))
}

/// Fills in the default room of this computer.
async fn local_room(room: Option<String>) -> Result<String> {
    Ok(match room {
        Some(room) => room,
        None => (Store::open().await?.setting(Setting::Room).await?)
            .unwrap_or_else(|| DEFAULT_ROOM.to_owned()),
    })
}

async fn play(args: PlayArgs, shutdown: &CancellationToken) -> Result<()> {
    let compute = compute(args.compute).await?;
    let bots = if args.bots.is_empty() {
        vec![default_bot().await?]
    } else {
        args.bots
    };
    let room = local_room(args.room).await?;
    let mut url = format!("http://127.0.0.1:{}", args.server.port);
    match bind(&args.server).await {
        Ok(server) => {
            url = server.url().into_diagnostic()?;
            tokio::spawn(server.run());
        }
        Err(error) if error.kind() == ErrorKind::AddrInUse => {
            println!("Using the server that already runs at {url}");
        }
        Err(error) => return Err(error).into_diagnostic(),
    }
    let watches = if bots.len() > 1 { "?watch" } else { "" };
    let page = format!("{url}/games/{room}{watches}");
    let entry = Entry::new(
        At::Local(url.parse().into_diagnostic()?),
        Some(room),
        None,
        None,
    );
    println!("Loading the bots");
    // An earlier page would show a room without them, and ask the user for a bot.
    let ready = || {
        println!("Open {page}");
        open_page(&page);
    };
    join::run(&bots, &entry, compute, shutdown, ready).await
}

async fn bind(args: &ServeArgs) -> std::io::Result<Server> {
    let project = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let site = project.join("web/dist");
    if !site.is_dir() {
        tracing::warn!("the page is not built yet. Run `just build-web`");
    }
    let config = Config {
        replays: runs::replays().map_err(std::io::Error::other)?,
        site,
        seed: args.seed,
        timing: Timing::default(),
        duel: None,
    };
    Server::bind(args.port, config).await
}

/// Opens the browser if there is a screen. The address is on the terminal in any case.
fn open_page(url: &str) {
    let has_screen = ["DISPLAY", "WAYLAND_DISPLAY"]
        .iter()
        .any(|name| std::env::var_os(name).is_some());
    let mut command = if cfg!(windows) {
        let mut command = std::process::Command::new("cmd");
        command.args(["/c", "start", ""]);
        command
    } else if cfg!(target_os = "macos") {
        std::process::Command::new("open")
    } else if has_screen {
        std::process::Command::new("xdg-open")
    } else {
        return;
    };
    if let Err(error) = command.arg(url).spawn() {
        tracing::debug!(%error, "could not open the browser");
    }
}
