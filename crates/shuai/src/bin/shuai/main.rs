//! Plays, watches and compares generals.io bots.
//!
//! A bot is a client of a server, whether that runs here or at generals.io. Only the arena
//! plays without one.

mod account;
mod arena;
mod bot;
mod device;
mod duel;
mod play;
mod runs;
mod seats;
mod spec;
mod storage;

use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use miette::{IntoDiagnostic, Result, WrapErr, miette};
use shuai::prelude::*;
use shuai_server::{Bots, Config, Server, Timing};
use shuai_store::{Setting, Store};
use tokio_util::sync::CancellationToken;
use tracing_subscriber::{EnvFilter, filter::LevelFilter};

use crate::device::{ComputeArgs, Device};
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
    /// Let bots play, by default against you on this computer. The modes are those of generals.io.
    Play(play::Play),
    /// Run the local server and its page, where you choose who plays.
    Serve {
        #[command(flatten)]
        here: ServeArgs,
        #[command(flatten)]
        compute: ComputeArgs,
    },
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
        Command::Serve { here, compute } => {
            tokio::spawn(cancel_on_ctrl_c(shutdown.clone()));
            let bots = seats::offer(None, compute).await?;
            let server = bind(&here, bots).await.into_diagnostic();
            let server = server.wrap_err_with(|| format!("port {} is in use", here.port))?;
            println!("Serving {}", server.url().into_diagnostic()?);
            serve(server, &shutdown).await?;
        }
        Command::Play(args) => {
            tokio::spawn(cancel_on_ctrl_c(shutdown.clone()));
            play::run(args, &shutdown).await?;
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
            Device::parse(&value)?;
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

/// Runs a server until shutdown, which also stops the bots in its seats.
async fn serve(server: Server, shutdown: &CancellationToken) -> Result<()> {
    let ending = shutdown.run_until_cancelled(server.run()).await;
    ending.unwrap_or(Ok(())).into_diagnostic()
}

async fn bind(args: &ServeArgs, bots: Option<Bots>) -> std::io::Result<Server> {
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
        bots,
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
