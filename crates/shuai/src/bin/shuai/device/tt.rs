//! Runs networks on one Tenstorrent chip.
//!
//! It starts `python -m tt_shuai.infer`, and shares encoded boards and answers with it over a
//! memory-mapped file. One thread owns that worker, and puts the boards of games that ask at
//! the same time into one batch.

use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use memmap2::MmapMut;
use miette::{IntoDiagnostic, Result, miette};
use shuai_net::{Evaluator, INPUTS, Network, OUTPUTS, PATCH, SIDE, TOKENS};

const BOARD_INPUTS: usize = TOKENS * INPUTS;
const BOARD_OUTPUTS: usize = TOKENS * OUTPUTS;
/// The worker has room for this many networks.
const SLOTS: usize = 2;
/// How long the first request of a batch waits for others.
const LINGER: Duration = Duration::from_micros(150);
/// How long Drop waits for a clean worker exit before sending SIGKILL.
const DROP_GRACE: Duration = Duration::from_secs(5);

static SHM_COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Loads networks on the card.
pub fn open(models: &[(PathBuf, Arc<Network>)], games: usize) -> Result<Vec<Arc<dyn Evaluator>>> {
    if models.len() > SLOTS {
        return Err(miette!("the card holds {SLOTS} networks at a time"));
    }
    let batch = if games > 1 { 64 } else { 16 };
    let paths: Vec<&Path> = models.iter().map(|(path, _)| path.as_path()).collect();
    let worker = Card::start(&paths, batch)?;
    let (requests, waiting) = channel();
    std::thread::spawn(move || answer(worker, batch, &waiting));
    Ok((models.iter().enumerate())
        .map(|(slot, (_, network))| -> Arc<dyn Evaluator> {
            Arc::new(TtEvaluator {
                slot,
                batch,
                requests: requests.clone(),
                fallback: Arc::clone(network),
            })
        })
        .collect())
}

/// Asks the thread that owns the card. Larger maps than 24x24 run on the CPU instead.
#[derive(Debug)]
struct TtEvaluator {
    slot: usize,
    batch: usize,
    requests: Sender<Request>,
    fallback: Arc<Network>,
}

struct Request {
    slot: usize,
    inputs: Vec<f32>,
    answer: Sender<Vec<f32>>,
}

impl Request {
    fn boards(&self) -> usize {
        self.inputs.len() / BOARD_INPUTS
    }
}

impl Evaluator for TtEvaluator {
    fn forward(&self, inputs: &[f32]) -> Vec<f32> {
        self.forward_batch(inputs, 1)
    }

    fn forward_batch(&self, inputs: &[f32], count: usize) -> Vec<f32> {
        assert_eq!(inputs.len(), count * BOARD_INPUTS);
        let parts: Vec<_> = (inputs.chunks(self.batch * BOARD_INPUTS))
            .map(|inputs| {
                let (answer, answered) = channel();
                let request = Request {
                    slot: self.slot,
                    inputs: inputs.to_vec(),
                    answer,
                };
                // If the worker is gone, nobody answers either.
                let _ = self.requests.send(request);
                answered
            })
            .collect();
        (parts.iter())
            .flat_map(|part| part.recv().expect("the worker of the card answers"))
            .collect()
    }

    fn forward_grid_batch(
        &self,
        inputs: &[f32],
        count: usize,
        token_rows: usize,
        token_cols: usize,
    ) -> Vec<f32> {
        if [token_rows, token_cols] == [SIDE / PATCH; 2] {
            return self.forward_batch(inputs, count);
        }
        (self.fallback).forward_grid_batch(inputs, count, token_rows, token_cols)
    }
}

/// Runs batches of boards.
trait Worker {
    fn infer(&mut self, slot: usize, inputs: &[&[f32]]) -> Result<&[f32]>;
}

/// Answers requests until every evaluator is gone or the worker fails. A failure drops the
/// requests, which stops whoever waits for them.
fn answer(mut worker: impl Worker, batch: usize, requests: &Receiver<Request>) {
    let mut waiting: VecDeque<Request> = VecDeque::new();
    loop {
        if waiting.is_empty() {
            let Ok(first) = requests.recv() else { return };
            waiting.push_back(first);
        }
        // The oldest request picks the network, so neither network has to wait for long.
        let slot = waiting[0].slot;
        let deadline = Instant::now() + LINGER;
        let boards = |waiting: &VecDeque<Request>| -> usize {
            let same = waiting.iter().filter(|request| request.slot == slot);
            same.map(Request::boards).sum()
        };
        while boards(&waiting) < batch
            && let left = deadline.saturating_duration_since(Instant::now())
            && let Ok(next) = requests.recv_timeout(left)
        {
            waiting.push_back(next);
        }
        let mut taken: Vec<Request> = Vec::new();
        let mut count = 0;
        waiting.retain_mut(|request| {
            let fits = request.slot == slot && count + request.boards() <= batch;
            if fits {
                count += request.boards();
                taken.push(Request {
                    slot,
                    inputs: std::mem::take(&mut request.inputs),
                    answer: request.answer.clone(),
                });
            }
            !fits
        });
        let inputs: Vec<&[f32]> = taken.iter().map(|request| &*request.inputs).collect();
        let outputs = match worker.infer(slot, &inputs) {
            Ok(outputs) => outputs,
            Err(error) => {
                tracing::error!(%error, "inference on the card failed");
                return;
            }
        };
        let mut position = 0;
        for request in &taken {
            let end = position + request.boards() * BOARD_OUTPUTS;
            let _ = request.answer.send(outputs[position..end].to_vec());
            position = end;
        }
    }
}

/// The Python process that runs the card.
struct Card {
    child: Child,
    commands: Option<ChildStdin>,
    replies: BufReader<ChildStdout>,
    file: PathBuf,
    memory: MmapMut,
    /// Where the answers start in the memory.
    outputs: usize,
}

impl Card {
    fn start(models: &[&Path], batch: usize) -> Result<Self> {
        let outputs = batch * BOARD_INPUTS * size_of::<f32>();
        let size = outputs + batch * BOARD_OUTPUTS * size_of::<f32>();
        let seq = SHM_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let file = PathBuf::from(format!(
            "/dev/shm/shuai-infer-{}-{seq}",
            std::process::id()
        ));
        let memory = share(&file, size)?;
        let spawn = python().and_then(|mut command| {
            command
                .args(["-m", "tt_shuai.infer"])
                .arg(&file)
                .arg(batch.to_string())
                .arg(models[0])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .into_diagnostic()
        });
        let mut child = match spawn {
            Ok(child) => child,
            Err(error) => {
                let _ = std::fs::remove_file(&file);
                return Err(error);
            }
        };
        let mut card = Self {
            commands: child.stdin.take(),
            replies: BufReader::new(child.stdout.take().expect("the output is piped")),
            child,
            file,
            memory,
            outputs,
        };
        card.wait_for("ready")?;
        for (slot, model) in models.iter().enumerate().skip(1) {
            card.ask(&format!("load {}", model.display()))?;
            card.wait_for(&format!("loaded {slot}"))?;
        }
        Ok(card)
    }

    fn ask(&mut self, command: &str) -> Result<()> {
        let commands = self.commands.as_mut().expect("the worker still runs");
        writeln!(commands, "{command}").into_diagnostic()?;
        commands.flush().into_diagnostic()
    }

    fn wait_for(&mut self, expected: &str) -> Result<()> {
        let mut line = String::new();
        while line.trim() != expected {
            line.clear();
            if self.replies.read_line(&mut line).into_diagnostic()? == 0 {
                return Err(miette!(
                    "the worker of the card stopped before `{expected}`"
                ));
            }
        }
        Ok(())
    }
}

impl Worker for Card {
    fn infer(&mut self, slot: usize, inputs: &[&[f32]]) -> Result<&[f32]> {
        let mut position = 0;
        for part in inputs {
            let memory = floats(&mut self.memory[..self.outputs]);
            memory[position..position + part.len()].copy_from_slice(part);
            position += part.len();
        }
        let count = position / BOARD_INPUTS;
        self.ask(&format!("infer {count} {slot}"))?;
        self.wait_for("done")?;
        Ok(&floats(&mut self.memory[self.outputs..])[..count * BOARD_OUTPUTS])
    }
}

impl Drop for Card {
    fn drop(&mut self) {
        // The worker releases the card when its input ends; bound the wait so a wedged
        // device process cannot hang shutdown indefinitely.
        self.commands = None;
        let deadline = Instant::now() + DROP_GRACE;
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) | Err(_) => break,
                Ok(None) if Instant::now() >= deadline => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    break;
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            }
        }
        let _ = std::fs::remove_file(&self.file);
    }
}

/// Returns the Python of `SHUAI_PYTHON` or of the environment in `python/`, ready for TTNN.
fn python() -> Result<Command> {
    let project = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let python = std::env::var("SHUAI_PYTHON").unwrap_or_else(|_| {
        let bundled = project.join(".pixi/envs/tt/bin/python");
        if bundled.is_file() {
            bundled.display().to_string()
        } else {
            "python".to_owned()
        }
    });
    let mut words = python.split_whitespace();
    let program = (words.next()).ok_or_else(|| miette!("SHUAI_PYTHON is empty"))?;
    let mut command = Command::new(program);
    command.args(words);
    let mut sources = project.join("python/src").into_os_string();
    if let Some(others) = std::env::var_os("PYTHONPATH") {
        sources.push(":");
        sources.push(others);
    }
    command.env("PYTHONPATH", sources);
    let mut set_default = |name: &str, value: &Path| {
        if std::env::var_os(name).is_none() {
            command.env(name, value);
        }
    };
    set_default("TT_METAL_LOGS_PATH", Path::new("/tmp/tt-shuai/logs"));
    if let Some(prefix) = Path::new(program).parent().and_then(Path::parent) {
        let library = prefix.join("lib");
        let ttnn = library.join("python3.12/site-packages/ttnn");
        if ttnn.is_dir() {
            set_default("TT_METAL_HOME", &ttnn);
            set_default("TT_METAL_RUNTIME_ROOT", &ttnn);
            // The environment of OpenVINO may have set another one.
            command.env("LD_LIBRARY_PATH", &library);
        }
    }
    Ok(command)
}

fn share(path: &Path, size: usize) -> Result<MmapMut> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .into_diagnostic()?;
    file.set_len(size as u64).into_diagnostic()?;
    #[expect(unsafe_code, reason = "another process shares the memory")]
    // SAFETY: Only the worker maps this file too, and both sides take turns.
    unsafe { MmapMut::map_mut(&file) }.into_diagnostic()
}

fn floats(bytes: &mut [u8]) -> &mut [f32] {
    #[expect(unsafe_code, reason = "the shared bytes hold numbers")]
    // SAFETY: Every pattern of four aligned bytes is a valid `f32`.
    let (before, values, after) = unsafe { bytes.align_to_mut() };
    assert!(before.is_empty() && after.is_empty());
    values
}

#[cfg(test)]
mod tests {
    use shuai_net::Shape;

    use super::*;

    const BATCH: usize = 8;

    /// Answers each board with its first number and the slot. It fails once without boards.
    struct Echo(Vec<f32>);

    impl Worker for Echo {
        fn infer(&mut self, slot: usize, inputs: &[&[f32]]) -> Result<&[f32]> {
            self.0.clear();
            for board in inputs.iter().flat_map(|part| part.chunks(BOARD_INPUTS)) {
                if board[0] < 0.0 {
                    return Err(miette!("a broken card"));
                }
                let offset = if slot == 0 { 100.0 } else { 200.0 };
                self.0.extend(vec![board[0] + offset; BOARD_OUTPUTS]);
            }
            assert!(self.0.len() <= BATCH * BOARD_OUTPUTS);
            Ok(&self.0)
        }
    }

    fn evaluators() -> [TtEvaluator; 2] {
        let shape = Shape {
            width: 16,
            layers: 1,
            heads: 2,
            hidden: 32,
            dynamics: 0,
            spatial: false,
        };
        let network = Network::random(shape, &mut fastrand::Rng::with_seed(7));
        let fallback = Arc::new(network);
        let (requests, waiting) = channel();
        std::thread::spawn(move || answer(Echo(Vec::new()), BATCH, &waiting));
        [0, 1].map(|slot| TtEvaluator {
            slot,
            batch: BATCH,
            requests: requests.clone(),
            fallback: Arc::clone(&fallback),
        })
    }

    #[test]
    fn games_that_ask_together_get_their_own_answers() {
        let evaluators = &evaluators();
        assert_eq!(evaluators[0].forward_batch(&[], 0), [] as [f32; 0]);
        std::thread::scope(|scope| {
            for game in 0..6_u8 {
                scope.spawn(move || {
                    let slot = usize::from(game % 2);
                    // Some requests are larger than a batch.
                    let count = 1 + 3 * usize::from(game);
                    for turn in 0..10_u8 {
                        let mark = f32::from(game * 10 + turn);
                        let inputs = vec![mark; count * BOARD_INPUTS];
                        let outputs = evaluators[slot].forward_batch(&inputs, count);
                        let expected = mark + if slot == 0 { 100.0 } else { 200.0 };
                        assert_eq!(outputs, vec![expected; count * BOARD_OUTPUTS]);
                    }
                });
            }
        });
    }

    #[test]
    fn a_broken_card_stops_the_game_instead_of_blocking_it() {
        let [evaluator, _] = evaluators();
        for _ in 0..2 {
            let ask = || evaluator.forward(&vec![-1.0; BOARD_INPUTS]);
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(ask)).unwrap_err();
        }
    }
}
