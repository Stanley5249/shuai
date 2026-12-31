//! The server of this computer and its page.

use std::path::Path;

use miette::{IntoDiagnostic, Result, WrapErr};
use shuai_server::{Bots, Config, Server, Timing};
use tokio_util::sync::CancellationToken;

use crate::runs;

pub const DEFAULT_PORT: u16 = 8080;

/// Where the server listens, and on which map it plays.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Here {
    pub port: u16,
    /// The seed of the map of every game. Without one, each game has another map.
    pub seed: Option<u64>,
}

impl Default for Here {
    fn default() -> Self {
        Self {
            port: DEFAULT_PORT,
            seed: None,
        }
    }
}

/// Runs a new server until shutdown.
pub async fn run(here: &Here, bots: Option<Bots>, shutdown: &CancellationToken) -> Result<()> {
    let server = bind(here, bots).await.into_diagnostic();
    let server = server.wrap_err_with(|| format!("port {} is in use", here.port))?;
    println!("Serving {}", server.url().into_diagnostic()?);
    serve(server, shutdown).await
}

/// Runs a server until shutdown, which also stops the bots in its seats.
pub async fn serve(server: Server, shutdown: &CancellationToken) -> Result<()> {
    let ending = shutdown.run_until_cancelled(server.run()).await;
    ending.unwrap_or(Ok(())).into_diagnostic()
}

pub async fn bind(here: &Here, bots: Option<Bots>) -> std::io::Result<Server> {
    let project = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let site = project.join("web/dist");
    if !site.is_dir() {
        tracing::warn!("the page is not built yet. Run `just build-web`");
    }
    let config = Config {
        replays: runs::replays().map_err(std::io::Error::other)?,
        site,
        seed: here.seed,
        timing: Timing::default(),
        bots,
        duel: None,
    };
    Server::bind(here.port, config).await
}

/// Opens the browser if there is a screen. The address is on the terminal in any case.
pub fn open_page(url: &str) {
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
