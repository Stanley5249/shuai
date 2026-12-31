//! Plays, watches and compares generals.io bots.
//!
//! A bot is a client of a server, whether that runs here or at generals.io. Only the arena
//! plays without one.

mod account;
mod arena;
mod bot;
mod cli;
mod device;
mod duel;
mod host;
mod play;
mod runs;
mod seats;
mod settings;
mod spec;
mod storage;

use clap::Parser;
use miette::Result;
use tracing_subscriber::{EnvFilter, filter::LevelFilter};

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::builder()
                .with_default_directive(LevelFilter::INFO.into())
                .from_env_lossy(),
        )
        .init();
    cli::Cli::parse().run()
}
