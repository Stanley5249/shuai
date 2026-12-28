//! Asks a `shuai-train serve` for the moves, because one process owns the card.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use miette::{IntoDiagnostic, Result, WrapErr, miette};
use serde::Deserialize;
use serde_json::Value;
use shuai_sim::prelude::{Attack, Bot, View};

use crate::spec::{Spec, trainer};

/// Plays one game with the moves of a server.
pub struct Remote<F> {
    server: BufReader<TcpStream>,
    report: F,
}

#[derive(Deserialize)]
struct Answer {
    attack: Option<Attack>,
    insight: Option<Value>,
}

impl<F: FnMut(u32, Value) + Send> Remote<F> {
    /// Connects to `address`, and reports why the server makes its moves.
    pub fn connect(address: &str, report: F) -> Result<Self> {
        let server = TcpStream::connect(address)
            .into_diagnostic()
            .wrap_err_with(|| format!("no `shuai-train serve` answers at {address}"))?;
        server.set_nodelay(true).into_diagnostic()?;
        (server.set_read_timeout(Some(ANSWER_TIMEOUT))).into_diagnostic()?;
        Ok(Self {
            server: BufReader::new(server),
            report,
        })
    }

    /// Sends a view. The server only decides if this player `moves`.
    fn ask(
        &mut self,
        view: &View,
        moves: bool,
        played: Option<Attack>,
    ) -> std::io::Result<Answer> {
        let mut line = serde_json::to_string(&(moves, view, played))?;
        line.push('\n');
        self.server.get_mut().write_all(line.as_bytes())?;
        line.clear();
        self.server.read_line(&mut line)?;
        Ok(serde_json::from_str(&line)?)
    }
}

/// How long one answer may take, even when many games share the card.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(60);

/// Without answers the bot would only wait, and its losses would look like real ones.
const GONE: &str = "the server of the rollout bot answers";

impl<F: FnMut(u32, Value) + Send> Bot for Remote<F> {
    fn decide(&mut self, view: &View) -> Option<Attack> {
        let answer = self.ask(view, true, None).expect(GONE);
        if let Some(insight) = answer.insight {
            (self.report)(view.turn, insight);
        }
        answer.attack
    }

    fn watch(&mut self, view: &View, played: Option<Attack>) {
        self.ask(view, false, played).expect(GONE);
    }
}

/// A `shuai-train serve` that stops when this is dropped.
pub struct Process(Child);

impl Process {
    /// Starts the server, and returns its address once it is ready.
    pub fn start(spec: &Spec, has_clock: bool) -> Result<(Self, String)> {
        let settings = spec.search(has_clock)?.to_string();
        let program = trainer()?;
        let weights = spec.weights()?.expect("the served policy starts nothing");
        let mut child = Command::new(&program)
            .arg("serve")
            .arg(weights)
            .args(["127.0.0.1:0", &settings])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .into_diagnostic()
            .wrap_err_with(|| {
                let program = program.display();
                format!(
                    "cannot start {program}. Build it with `cargo build --release -p shuai-train`"
                )
            })?;
        let stdout = child.stdout.take().expect("the output is piped");
        let process = Self(child);
        let mut lines = BufReader::new(stdout).lines();
        for line in &mut lines {
            let line = line.into_diagnostic()?;
            // The card's own messages can come first.
            let Ok(ready) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if let Some(address) = ready["address"].as_str() {
                let address = address.to_owned();
                // The server stops if nobody reads its reports.
                std::thread::spawn(move || {
                    for report in lines.map_while(Result::ok) {
                        tracing::debug!(report, "the rollout server reported");
                    }
                });
                return Ok((process, address));
            }
        }
        Err(miette!("shuai-train stopped before it was ready"))
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        // It may have stopped by itself.
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
