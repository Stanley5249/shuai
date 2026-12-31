//! Serves the page with fast games and a replay folder of its own, for `web/tests/review.ts`.
#![expect(clippy::expect_used, reason = "a broken setup should stop the review")]

use std::path::PathBuf;
use std::time::Duration;

use clap::Parser;
use shuai_server::{Config, Server, Timing};

/// Serve the page with fast games.
#[derive(Parser)]
struct Args {
    port: u16,
    /// The folder of the replays.
    replays: PathBuf,
    /// The folder of the built page.
    site: PathBuf,
}

#[tokio::main]
async fn main() {
    let args = Args::parse();
    let config = Config {
        replays: args.replays,
        site: args.site,
        seed: Some(125),
        timing: Timing {
            pre_game: Duration::from_millis(200),
            turn: Duration::from_millis(100),
        },
        bots: None,
        duel: None,
    };
    let server = Server::bind(args.port, config)
        .await
        .expect("the port is free");
    server.run().await.expect("the server keeps running");
}
