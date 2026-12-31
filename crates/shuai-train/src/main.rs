//! Trains the Shuai network, and runs it on the Tenstorrent card.
//!
//! [`cli`] reads the command line. Everything else takes typed values.

#![expect(clippy::cast_precision_loss, reason = "the counts are small")]

mod bf16;
mod cli;
mod curriculum;
mod device;
mod dream;
mod loss;
mod managed;
mod networks;
mod positions;
mod ppo;
mod recording;
mod rollout;
mod seat;
mod sparse;
mod starts;

use std::error::Error;

use clap::Parser;

fn main() -> Result<(), Box<dyn Error>> {
    let cli = cli::Cli::parse();
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    cli.run()
}
