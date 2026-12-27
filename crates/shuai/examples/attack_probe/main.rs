//! Records live attack-queue behavior for the protocol note in `docs/protocol/`.
//!
//! Each scenario plays one short game in a new private room containing only this
//! program's clients, and ends it by surrendering. Every inbound packet and outbound
//! command is written to `<out>/<scenario>.jsonl`. User IDs are never recorded.
//!
//! The server requires a username to play, so this uses the registered accounts of
//! `shuai account`. Most scenarios need two, and `three` needs three.
//!
//! ```sh
//! cargo run --example attack_probe -- <out-dir> [scenario...]
//! ```

use std::path::PathBuf;
use std::time::Duration;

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

#[tokio::main]
async fn main() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    let first = arguments.next().ok_or_else(|| miette!("missing out dir"))?;
    let out = PathBuf::from(first);
    std::fs::create_dir_all(&out).into_diagnostic()?;
    let selected: Vec<String> = arguments.collect();
    if let Some(unknown) = selected.iter().find(|s| !SCENARIOS.contains(&s.as_str())) {
        return Err(miette!("unknown scenario {unknown:?}"));
    }
    let mut failed = 0;
    for name in SCENARIOS {
        if !selected.is_empty() && !selected.iter().any(|s| s == name) {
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
