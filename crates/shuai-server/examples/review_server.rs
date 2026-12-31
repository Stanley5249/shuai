//! Serves the page with fast games and a replay folder of its own, for `web/tests/review.ts`.
//!
//! `review_server <port> <replays> <site>`
#![expect(clippy::expect_used, reason = "a broken setup should stop the review")]

use std::time::Duration;

use shuai_server::{Config, Server, Timing};

#[tokio::main]
async fn main() {
    let mut arguments = std::env::args().skip(1);
    let mut next = |name: &str| arguments.next().unwrap_or_else(|| panic!("missing {name}"));
    let port = next("port").parse().expect("the port is a number");
    let config = Config {
        replays: next("replays").into(),
        site: next("site").into(),
        seed: Some(125),
        timing: Timing {
            pre_game: Duration::from_millis(200),
            turn: Duration::from_millis(100),
        },
        bots: None,
        duel: None,
    };
    let server = Server::bind(port, config).await.expect("the port is free");
    server.run().await.expect("the server keeps running");
}
