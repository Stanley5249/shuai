//! Records live attack-queue behavior for the protocol note in `docs/protocol/`.
//!
//! Each scenario plays one short game in a new private room containing only this
//! program's clients, and ends it by surrendering. Every inbound packet and outbound
//! command is written to `<out>/<scenario>.jsonl`. User IDs are never recorded.
//!
//! The server requires a username to play, so this uses the registered accounts of
//! `shuai account`. Most scenarios need two, and `three` needs three.

use std::path::PathBuf;
use std::time::Duration;

use clap::Parser;
use miette::{IntoDiagnostic, Result, miette};

mod probe;
mod scenarios;

use crate::scenarios::scenario;

const ENDPOINT: &str = "https://ws.generals.io";
const START_TURN: i64 = 20;
const WAIT: Duration = Duration::from_secs(60);
const SCENARIOS: &[&str] = &[
    "fifo",
    "invalid",
    "clear",
    "undo",
    "gaps",
    "early",
    "rematch",
    "rematch_late",
    "leave_after_game",
    "disconnect_after_game",
    "leave_during_game",
    "three",
    "speed",
];

/// Record how the attack queue of generals.io behaves, in private rooms.
#[derive(Parser)]
struct Args {
    /// The folder for the JSON lines of each scenario.
    out: PathBuf,
    /// The scenarios to play. All by default.
    #[arg(value_parser = SCENARIOS.to_vec())]
    scenarios: Vec<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let Args { out, scenarios } = Args::parse();
    std::fs::create_dir_all(&out).into_diagnostic()?;
    let mut failed = 0;
    for name in SCENARIOS {
        if !scenarios.is_empty() && !scenarios.iter().any(|s| s == name) {
            continue;
        }
        println!("running {name}");
        if let Err(error) = scenario(name, &out.join(format!("{name}.jsonl"))).await {
            println!("{name} failed: {error:?}");
            failed += 1;
        }
    }
    if failed > 0 {
        return Err(miette!("{failed} scenarios failed"));
    }
    Ok(())
}
