//! Plays, watches and compares generals.io bots.
//!
//! A bot is a client of a server, whether that runs here or at generals.io. Only the arena
//! plays without one.

mod arena;
mod bot;
mod device;
mod duel;
mod join;

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use miette::{IntoDiagnostic, Result, WrapErr};
use shuai::prelude::*;
use shuai_server::{Config, Server, Timing};
use tokio_util::sync::CancellationToken;
use tracing_subscriber::{EnvFilter, filter::LevelFilter};

use crate::bot::Spec;
use crate::device::Device;
use crate::join::{At, DEFAULT_ROOM, Entry};

const DEFAULT_PORT: u16 = 8080;

/// Play, watch and compare generals.io bots.
///
/// A <BOT> is `policy[key=value,...]:weights`, such as `networks/a.safetensors`,
/// `planned:a.safetensors` or `rollout[games=64,depth=16]:a.safetensors`. The policies are raw
/// (the default), planned, standard, rollout and served.
#[derive(Debug, Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Play against a bot in the browser, or watch several bots play each other.
    Play(PlayArgs),
    /// Let a bot join a room on this computer or at generals.io.
    Join(JoinArgs),
    /// Run the local server and its page.
    Serve(ServeArgs),
    /// Compare two bots on paired maps at full speed, without a server.
    Arena(arena::Args),
    /// Play formal games between separate processes, and audit them.
    Duel(duel::Args),
    /// Audit a formal run again.
    Audit { folder: PathBuf },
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
    /// One bot to play against, or more to watch.
    #[arg(required = true)]
    bots: Vec<Spec>,
    #[arg(long, default_value = DEFAULT_ROOM)]
    room: String,
    #[arg(long, value_enum, default_value_t = Device::Cpu)]
    device: Device,
    #[command(flatten)]
    server: ServeArgs,
}

#[derive(Debug, clap::Args)]
struct JoinArgs {
    bot: Spec,
    /// Where to play: local, generals, ladder or the URL of a server. The user ID for
    /// generals.io comes from `GENERALS_IO_USER_ID`.
    #[arg(long, default_value = "local")]
    at: At,
    /// The room to stay in. Without it, each match at generals.io gets a new room.
    #[arg(long)]
    room: Option<String>,
    /// Stop after this many matches.
    #[arg(long)]
    matches: Option<std::num::NonZeroU32>,
    #[arg(long, value_enum, default_value_t = Device::Cpu)]
    device: Device,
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
        Command::Arena(args) => arena::run(&args),
        Command::Audit { folder } => duel::audit(&folder),
        command => tokio::runtime::Runtime::new()
            .into_diagnostic()?
            .block_on(online(command)),
    }
}

/// Runs the commands that need a server.
async fn online(command: Command) -> Result<()> {
    let shutdown = CancellationToken::new();
    match command {
        Command::Duel(args) => return duel::run(args).await,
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
            let entry = Entry::new(args.at, args.room, args.matches)?;
            join::run(&[args.bot], &entry, args.device, &shutdown).await?;
        }
        Command::Play(args) => {
            tokio::spawn(cancel_on_ctrl_c(shutdown.clone()));
            play(args, &shutdown).await?;
        }
        Command::Arena(_) | Command::Audit { .. } => unreachable!("they run without a server"),
    }
    Ok(())
}

async fn play(args: PlayArgs, shutdown: &CancellationToken) -> Result<()> {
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
    let watches = if args.bots.len() > 1 { "?watch" } else { "" };
    let page = format!("{url}/games/{}{watches}", args.room);
    let entry = Entry::new(
        At::Local(url.parse().into_diagnostic()?),
        Some(args.room),
        None,
    )?;
    let joining = join::run(&args.bots, &entry, args.device, shutdown);
    println!("Open {page}");
    open_page(&page);
    joining.await
}

async fn bind(args: &ServeArgs) -> std::io::Result<Server> {
    let project = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let site = project.join("web/dist");
    if !site.is_dir() {
        tracing::warn!("the page is not built yet. Run `just build-web`");
    }
    let config = Config {
        replays: replays(),
        site,
        seed: args.seed,
        timing: Timing::default(),
        duel: None,
    };
    Server::bind(args.port, config).await
}

/// Returns the folder of the replays that the page lists.
fn replays() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../replays")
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
