use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use memmap2::MmapMut;
use shuai_net::{Answer, CELLS, FORESIGHT, INPUTS, OUTPUTS, Shape, TOKENS};

use crate::bf16::Bf16;
use crate::sparse::{HALF_WORDS, Place, Sheet};

/// The boards that the device computes at once.
pub const BOARDS: usize = 1024;
/// The numbers that one board gives the network.
pub const BOARD_INPUTS: usize = TOKENS * INPUTS;
/// The numbers that the network answers for one board.
pub const BOARD_OUTPUTS: usize = TOKENS * OUTPUTS;

/// Half of the boards. A [`Stream`] computes one half while the host works on the other.
pub const HALF: usize = BOARDS / HALVES;
/// A stream works on one half of the boards while the host works on the other.
pub const HALVES: usize = 2;
/// The chips that share the boards of a half. Each keeps the observations it computed.
pub const CHIPS: usize = 2;

/// Words for the moves of one board and tick.
pub const MOVE_WORDS: usize = 32;

/// The ticks that some boards of each batch imagine.
#[derive(Debug, Clone, Copy)]
pub struct Dreams {
    pub steps: usize,
    pub boards: usize,
    /// The weight of imagining the latent position that the network makes of the real one.
    pub latent: f32,
}

impl Dreams {
    /// The numbers of all outputs of a batch.
    fn numbers(self) -> usize {
        self.boards * TOKENS * (FORESIGHT + self.steps * (OUTPUTS + FORESIGHT))
    }
}

/// Room for the first decisions of the dreams of all batches, and the moves that they follow.
pub struct DreamPlan<'a> {
    pub steps: usize,
    pub boards: usize,
    /// `[batches, chips, steps, boards / chips, MOVE_WORDS]`
    pub moves: &'a mut [u32],
    /// `[batches, 1 + steps, boards]`: where each dream starts, and the real positions after it.
    pub order: &'a mut [u32],
}

/// One of so many boards of each half also gets an answer from the rival. `stream.py` agrees.
pub const RIVAL_STRIDE: usize = 4;

/// The accelerator, behind a Python process that shares memory with this one.
///
/// By default it runs `tt_shuai.worker`, keeping FP32 master weights, EMA average, and `AdamW`
/// moments on device so training steps avoid weight and gradient `PCIe` round-trips. Setting
/// `SHUAI_WORKER=legacy` selects the original host-optimizer worker.
pub struct Device {
    child: Child,
    commands: Option<ChildStdin>,
    replies: BufReader<ChildStdout>,
    path: PathBuf,
    map: MmapMut,
    parts: Parts,
    native_optimizer: bool,
    flight: Option<Flight>,
}

#[derive(serde::Serialize, serde::Deserialize, parquet_derive::ParquetRecordWriter)]
pub struct MatrixGradient {
    #[serde(skip)]
    pub round_id: usize,
    #[serde(skip)]
    pub optimizer_step: usize,
    matrix: String,
    gradient_l2: f32,
    max_abs: f32,
    zero_ratio: f32,
    update_ratio: Option<f32>,
}

struct Flight {
    run_id: String,
    attempt_id: usize,
    round_id: usize,
    optimizer_step: usize,
}

/// The answers to learn from, and room for the gradient of the loss for each.
pub struct Batch<'a> {
    pub outputs: &'a [Bf16],
    pub slopes: &'a mut [Bf16],
}

/// Where each array is in the shared bytes.
struct Parts {
    weights: Range<usize>,
    gradient: Range<usize>,
    inputs: Range<usize>,
    outputs: Range<usize>,
    slopes: Range<usize>,
    dream_moves: Range<usize>,
    dream_order: Range<usize>,
    dream_outputs: Range<usize>,
    dream_slopes: Range<usize>,
    rival_outputs: Range<usize>,
}

impl Device {
    /// Starts the worker with `python`, a command line that has TTNN.
    pub fn start(python: &str, shape: Shape, weights: &[f32]) -> Result<Self, Box<dyn Error>> {
        Self::start_with(python, shape, weights, None, None, false)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the layout of the shared memory stays together"
    )]
    fn start_with(
        python: &str,
        shape: Shape,
        weights: &[f32],
        ticks: Option<usize>,
        dreams: Option<Dreams>,
        has_rival: bool,
    ) -> Result<Self, Box<dyn Error>> {
        if ticks.is_some() && (shape.dynamics > 0) != dreams.is_some() {
            return Err("a network with dynamics learns from dreams, and only that one".into());
        }
        let use_legacy = std::env::var("SHUAI_WORKER").as_deref() == Ok("legacy");
        let cpu_optimizer = std::env::var("SHUAI_CPU_OPTIMIZER").as_deref() == Ok("1");
        let native_optimizer = !use_legacy && !cpu_optimizer;

        if !native_optimizer {
            for key in ["SHUAI_CHECKPOINT", "SHUAI_RESUME"] {
                if std::env::var_os(key).is_some() {
                    return Err(format!("{key} requires the TT optimizer. Unset SHUAI_WORKER and SHUAI_CPU_OPTIMIZER.").into());
                }
            }
        }
        let mut end = 0;
        let mut part = |bytes: usize| {
            let start = end;
            end += bytes;
            start..end
        };
        let Dreams { steps, boards, .. } = dreams.unwrap_or(Dreams {
            steps: 0,
            boards: 0,
            latent: 0.0,
        });
        let dream_ticks = ticks.unwrap_or(0);
        let dream_numbers = dreams.map_or(0, Dreams::numbers);
        let parts = Parts {
            weights: part(4 * shape.size()),
            gradient: part(4 * shape.size()),
            inputs: part(2 * BOARDS * BOARD_INPUTS),
            outputs: part(2 * BOARDS * BOARD_OUTPUTS),
            slopes: part(2 * BOARDS * BOARD_OUTPUTS),
            dream_moves: part(4 * dream_ticks * steps * boards * MOVE_WORDS),
            dream_order: part(4 * dream_ticks * (steps + 1) * boards),
            dream_outputs: part(2 * dream_numbers),
            dream_slopes: part(2 * dream_numbers),
            rival_outputs: part(if has_rival {
                2 * BOARDS / RIVAL_STRIDE * BOARD_OUTPUTS
            } else {
                0
            }),
        };
        let path = PathBuf::from(format!("/dev/shm/shuai-train-{}", std::process::id()));
        let mut map = share(&path, end)?;
        write(&mut map[parts.weights.clone()], weights);

        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .ok_or("could not locate workspace root")?;
        let mut words = python.split_whitespace();
        let program = words.next().ok_or("the Python command is empty")?;
        let mut command = Command::new(program);
        command.args(words);
        if use_legacy {
            let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("device/worker.py");
            command.arg(script);
        } else {
            command.args(["-m", "tt_shuai.worker"]);
            let tt_src = repo_root.join("tt-shuai/src");
            if tt_src.is_dir() {
                let pythonpath = match std::env::var("PYTHONPATH") {
                    Ok(existing) if !existing.is_empty() => {
                        format!("{}:{existing}", tt_src.display())
                    }
                    _ => tt_src.display().to_string(),
                };
                command.env("PYTHONPATH", pythonpath);
            }
            if let Some(prefix) = Path::new(program).parent().and_then(Path::parent) {
                let lib_dir = prefix.join("lib");
                let ttnn_dir = prefix.join("lib/python3.12/site-packages/ttnn");
                if lib_dir.is_dir() && std::env::var_os("LD_LIBRARY_PATH").is_none() {
                    command.env("LD_LIBRARY_PATH", &lib_dir);
                }
                if ttnn_dir.is_dir() {
                    if std::env::var_os("TT_METAL_HOME").is_none() {
                        command.env("TT_METAL_HOME", &ttnn_dir);
                    }
                    if std::env::var_os("TT_METAL_RUNTIME_ROOT").is_none() {
                        command.env("TT_METAL_RUNTIME_ROOT", &ttnn_dir);
                    }
                }
            }
            if std::env::var_os("TT_METAL_LOGS_PATH").is_none() {
                command.env("TT_METAL_LOGS_PATH", "/tmp/tt-shuai/logs");
            }
        }
        let mut child = command
            .arg(&path)
            .args(
                [BOARDS, shape.width, shape.layers, shape.heads, shape.hidden]
                    .map(|size| size.to_string()),
            )
            .args((!use_legacy).then(|| shape.dynamics.to_string()))
            .args(ticks.map(|ticks| ticks.to_string()))
            .args(
                dreams
                    .iter()
                    .copied()
                    .chain((has_rival && dreams.is_none()).then_some(Dreams {
                        steps: 0,
                        boards: 0,
                        latent: 0.0,
                    }))
                    .flat_map(|one| {
                        [
                            one.steps.to_string(),
                            one.boards.to_string(),
                            one.latent.to_string(),
                        ]
                    }),
            )
            .args(has_rival.then_some("1"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut device = Self {
            commands: child.stdin.take(),
            replies: BufReader::new(child.stdout.take().ok_or("the worker has no output")?),
            child,
            path,
            map,
            parts,
            native_optimizer,
            flight: None,
        };
        device.wait_for("ready")?;
        Ok(device)
    }

    /// Tags work on the TT timeline without an extra IPC round trip.
    pub fn trace_round(&mut self, run_id: &str, attempt_id: usize, round_id: usize) {
        self.flight = (self.native_optimizer
            && std::env::var_os("TT_METAL_FLIGHT_RECORDER").is_some())
        .then(|| Flight {
            run_id: run_id.to_owned(),
            attempt_id,
            round_id,
            optimizer_step: 0,
        });
    }

    pub fn trace_update(&mut self, optimizer_step: usize) {
        if let Some(flight) = &mut self.flight {
            flight.optimizer_step = optimizer_step;
        }
    }

    pub fn end_round(&mut self) {
        self.flight = None;
    }

    /// Returns whether the worker owns the AdamW+EMA optimizer on device.
    #[must_use]
    pub fn uses_native_optimizer(&self) -> bool {
        self.native_optimizer
    }

    /// Replaces the working weights (leaving optimizer state untouched).
    pub fn load(&mut self, weights: &[f32]) -> Result<(), Box<dyn Error>> {
        write(&mut self.map[self.parts.weights.clone()], weights);
        self.run("load")
    }

    /// Uploads initial weights and resets on-device FP32 AdamW+EMA state.
    pub fn init_optimizer(&mut self, weights: &[f32], keep: f32) -> Result<(), Box<dyn Error>> {
        write(&mut self.map[self.parts.weights.clone()], weights);
        self.run(&format!("init {keep}"))
    }

    /// Returns the memory for the inputs of [`BOARDS`] boards.
    pub fn inputs(&mut self) -> &mut [Bf16] {
        numbers_mut(&mut self.map[self.parts.inputs.clone()])
    }

    /// Answers the boards in [`Self::inputs`].
    pub fn answer(&mut self) -> Result<&[Bf16], Box<dyn Error>> {
        self.run("answer")?;
        Ok(numbers(&self.map[self.parts.outputs.clone()]))
    }

    /// Answers like [`Self::answer`], and remembers what [`Self::backward`] or [`Self::step`] needs.
    ///
    /// The gradient of the loss for each answer goes into the slopes.
    pub fn learn(&mut self) -> Result<Batch<'_>, Box<dyn Error>> {
        self.run("learn")?;
        let start = self.parts.outputs.start;
        let middle = self.parts.outputs.end - start;
        let (outputs, slopes) = self.map[start..self.parts.slopes.end].split_at_mut(middle);
        Ok(Batch {
            outputs: numbers(outputs),
            slopes: numbers_mut(slopes),
        })
    }

    /// Returns the gradient of the weights after [`Self::learn`].
    pub fn backward(&mut self) -> Result<&[f32], Box<dyn Error>> {
        self.run("backward")?;
        Ok(numbers(&self.map[self.parts.gradient.clone()]))
    }

    /// Runs backward, multi-chip reduction, clipping, and fused AdamW+EMA on device.
    ///
    /// Returns the pre-clip gradient L2 norm without transferring gradients or weights over `PCIe`.
    pub fn step(&mut self, rate: f32, max_norm: f32, keep: f32) -> Result<f32, Box<dyn Error>> {
        Ok(self.train_step(rate, max_norm, keep, false)?.0)
    }

    pub fn train_step(
        &mut self,
        rate: f32,
        max_norm: f32,
        keep: f32,
        sample: bool,
    ) -> Result<(f32, Vec<MatrixGradient>), Box<dyn Error>> {
        let suffix = if sample { " stats" } else { "" };
        self.send(&format!(
            "step {rate:.8e} {max_norm:.8e} {keep:.8e}{suffix}"
        ))?;
        self.norm_reply(sample)
    }

    fn norm_reply(&mut self, sample: bool) -> Result<(f32, Vec<MatrixGradient>), Box<dyn Error>> {
        let reply = self.wait_for("done")?;
        let norm_str = reply
            .strip_prefix("done ")
            .ok_or("worker did not return gradient norm")?;
        if sample {
            let (norm, rows) = norm_str
                .split_once(' ')
                .ok_or("missing gradient statistics")?;
            Ok((norm.parse()?, serde_json::from_str(rows)?))
        } else {
            Ok((norm_str.parse()?, Vec::new()))
        }
    }

    /// Switches active device BF16 weights to the FP32 EMA average with zero `PCIe` transfer.
    pub fn use_average(&mut self) -> Result<(), Box<dyn Error>> {
        self.run("use_average")
    }

    /// Switches active device BF16 weights to the FP32 training weights with zero `PCIe` transfer.
    pub fn use_weights(&mut self) -> Result<(), Box<dyn Error>> {
        self.run("use_weights")
    }

    /// Reads the FP32 EMA weights from device into shared memory for saving.
    pub fn export_average(&mut self) -> Result<&[f32], Box<dyn Error>> {
        self.run("export_average")?;
        Ok(numbers(&self.map[self.parts.weights.clone()]))
    }

    /// Saves full FP32 weights, EMA average, moments, and step counter to `path`.
    pub fn save_checkpoint(&mut self, path: &Path) -> Result<(), Box<dyn Error>> {
        self.run(&format!("save_checkpoint {}", path.display()))
    }

    /// Restores full FP32 optimizer state from `path` and returns the restored step count.
    pub fn load_checkpoint(&mut self, path: &Path) -> Result<usize, Box<dyn Error>> {
        let reply = self.run_reply(&format!("load_checkpoint {}", path.display()))?;
        let steps_str = reply
            .strip_prefix("done ")
            .ok_or("worker did not return step count")?;
        Ok(steps_str.trim().parse::<usize>()?)
    }

    fn run(&mut self, command: &str) -> Result<(), Box<dyn Error>> {
        let _ = self.run_reply(command)?;
        Ok(())
    }

    fn run_reply(&mut self, command: &str) -> Result<String, Box<dyn Error>> {
        self.send(command)?;
        self.wait_for("done")
    }

    fn send(&mut self, command: &str) -> Result<(), Box<dyn Error>> {
        let commands = self.commands.as_mut().ok_or("the worker has stopped")?;
        if let Some(f) = &self.flight
            && [
                "answer", "learn", "step", "play", "backward", "wait", "update",
            ]
            .contains(&command.split(' ').next().unwrap_or_default())
        {
            writeln!(
                commands,
                "{command} @ {} {} {} {}",
                f.run_id, f.attempt_id, f.round_id, f.optimizer_step
            )?;
        } else {
            writeln!(commands, "{command}")?;
        }
        Ok(())
    }

    /// Skips the log lines of TTNN, which share the output.
    ///
    /// A stream keeps asking instead of sleeping. A thread that wakes up between busy ones can
    /// wait longer for a core than the card needs for an answer.
    fn wait_for(&mut self, prefix: &str) -> Result<String, Box<dyn Error>> {
        let mut line = String::new();
        loop {
            line.clear();
            let length = loop {
                match self.replies.read_line(&mut line) {
                    Err(error) if error.kind() == ErrorKind::WouldBlock => std::hint::spin_loop(),
                    other => break other?,
                }
            };
            if length == 0 {
                return Err(format!("the worker stopped before it was {prefix}").into());
            }
            let trimmed = line.trim();
            if trimmed == prefix || trimmed.starts_with(&format!("{prefix} ")) {
                return Ok(trimmed.to_owned());
            }
        }
    }
}

/// Gives the last of each [`RIVAL_STRIDE`] boards the moves of the rival, if its table meets one.
///
/// All other boards keep the answer of the policy, because it learns from what it did there.
fn copy_rival_moves(outputs: &mut [Bf16], rival: &[Bf16], meets: impl Iterator<Item = bool>) {
    let boards = (outputs.chunks_mut(BOARD_OUTPUTS))
        .skip(RIVAL_STRIDE - 1)
        .step_by(RIVAL_STRIDE);
    let pass = Answer::pass_outputs()
        .next()
        .expect("each token has a share");
    for ((board, rival), meets) in boards.zip(rival.chunks(BOARD_OUTPUTS)).zip(meets) {
        if !meets {
            continue;
        }
        for (token, rival) in board.chunks_mut(OUTPUTS).zip(rival.chunks(OUTPUTS)) {
            token[..8 * CELLS].copy_from_slice(&rival[..8 * CELLS]);
            token[pass] = rival[pass];
        }
    }
}

/// A [`Device`] that keeps the observations of a round, for PPO.
///
/// `play`, `learn` and `backward` return before the card is done. The host may only touch the
/// inputs of a half once the card has answered them, and the slopes of a half before `backward`.
pub struct Stream(Device, Option<Dreams>);

impl Stream {
    /// Starts a worker with room for `ticks` ticks and the one after them.
    pub fn start(
        python: &str,
        shape: Shape,
        weights: &[f32],
        ticks: usize,
        dreams: Option<Dreams>,
        has_rival: bool,
    ) -> Result<Self, Box<dyn Error>> {
        if ["SHUAI_WORKER", "SHUAI_CPU_OPTIMIZER"]
            .iter()
            .any(|name| std::env::var_os(name).is_some())
        {
            return Err("PPO needs the TT optimizer".into());
        }
        // The order of a round uses the space of the gradient.
        if ticks * BOARDS > shape.size() {
            return Err("the network is too small for the order of a round".into());
        }
        let device = Device::start_with(python, shape, weights, Some(ticks), dreams, has_rival)?;
        never_block(device.replies.get_ref())?;
        Ok(Self(device, dreams))
    }

    /// Returns the device for weights, checkpoints and tracing.
    pub fn device(&mut self) -> &mut Device {
        &mut self.0
    }

    /// Lets a network with other weights choose the moves of the last seat of every second table.
    pub fn load_rival(&mut self, weights: &[f32]) -> Result<(), Box<dyn Error>> {
        let range = self.0.parts.weights.clone();
        write(&mut self.0.map[range], weights);
        self.0.run("load_rival")
    }

    /// Replaces the moves of the boards where a rival plays by its own, after [`Self::wait`]. What the critic
    /// thinks of them stays.
    pub fn take_rival(&mut self, half: usize, meets: impl Iterator<Item = bool>) {
        let parts = &self.0.parts;
        let (start, middle) = (parts.outputs.start, parts.rival_outputs.start);
        let (outputs, rival) =
            self.0.map[start..parts.rival_outputs.end].split_at_mut(middle - start);
        let answers = HALF / RIVAL_STRIDE * BOARD_OUTPUTS;
        copy_rival_moves(
            &mut numbers_mut(outputs)[half * HALF * BOARD_OUTPUTS..][..HALF * BOARD_OUTPUTS],
            &numbers(rival)[half * answers..][..answers],
            meets,
        );
    }

    /// Returns the outputs of a half after [`Self::wait`], and room for its next boards.
    pub fn turn(&mut self, half: usize) -> (&[Bf16], Sheet<'_>) {
        let parts = &self.0.parts;
        let (start, middle) = (parts.inputs.start, parts.outputs.start);
        let (inputs, outputs) = self.0.map[start..parts.outputs.end].split_at_mut(middle - start);
        (
            &numbers(outputs)[half * HALF * BOARD_OUTPUTS..][..HALF * BOARD_OUTPUTS],
            Sheet::new(&mut numbers_mut(inputs)[half * HALF_WORDS..][..HALF_WORDS]),
        )
    }

    /// Returns the outputs of a half after [`Self::wait`], and room for their slopes.
    pub fn batch(&mut self, half: usize) -> Batch<'_> {
        let parts = &self.0.parts;
        let (start, middle) = (parts.outputs.start, parts.slopes.start);
        let (outputs, slopes) = self.0.map[start..parts.slopes.end].split_at_mut(middle - start);
        let range = half * HALF * BOARD_OUTPUTS..(half + 1) * HALF * BOARD_OUTPUTS;
        Batch {
            outputs: &numbers(outputs)[range.clone()],
            slopes: &mut numbers_mut(slopes)[range],
        }
    }

    /// Keeps the boards of a half as those of `tick` and starts to answer them.
    ///
    /// `places` tells where the last sheet of the half has them.
    pub fn play(
        &mut self,
        tick: usize,
        half: usize,
        places: &[Place],
    ) -> Result<(), Box<dyn Error>> {
        let range = self.0.parts.inputs.clone();
        let table = &mut numbers_mut(&mut self.0.map[range])[HALVES * HALF_WORDS..];
        let (table, _) = table.as_chunks_mut::<{ size_of::<Place>() / 4 }>();
        table[half * HALF..][..HALF].copy_from_slice(places);
        let last = places.iter().map(|place| place[0]).max().unwrap_or(0);
        self.0.send(&format!("play {tick} {half} {}", last + 1))
    }

    /// Chooses the decisions of every batch, numbered `tick * BOARDS + board`.
    ///
    /// Each half of a batch takes equal runs from each chip, as [`chip_of`] tells.
    pub fn set_order(&mut self, order: &[u32]) {
        let range = self.0.parts.gradient.clone();
        numbers_mut(&mut self.0.map[range])[..order.len()].copy_from_slice(order);
    }

    /// Returns room to plan the dreams of a round, before the first [`Self::learn`].
    pub fn dream_plan(&mut self) -> Option<DreamPlan<'_>> {
        let Dreams { steps, boards, .. } = self.1?;
        let parts = &self.0.parts;
        let (start, middle) = (parts.dream_moves.start, parts.dream_order.start);
        let (moves, order) = self.0.map[start..parts.dream_order.end].split_at_mut(middle - start);
        Some(DreamPlan {
            steps,
            boards,
            moves: numbers_mut(moves),
            order: numbers_mut(order),
        })
    }

    /// Returns the first decisions of the dreams of a batch, their outputs after [`Self::wait`],
    /// and room for their slopes. The worker takes them as a third half.
    pub fn dream(&mut self, batch: usize) -> Option<(&[u32], Batch<'_>)> {
        let Dreams { steps, boards, .. } = self.1?;
        let parts = &self.0.parts;
        let (first, rest) = self.0.map[parts.dream_order.start..parts.dream_slopes.end]
            .split_at_mut(parts.dream_order.len());
        let (outputs, slopes) = rest.split_at_mut(parts.dream_outputs.len());
        Some((
            &numbers(first)[batch * (steps + 1) * boards..][..boards],
            Batch {
                outputs: numbers(outputs),
                slopes: numbers_mut(slopes),
            },
        ))
    }

    /// Starts to answer both halves of a batch of the order.
    pub fn learn(&mut self, batch: usize) -> Result<(), Box<dyn Error>> {
        self.0.send(&format!("learn {batch}"))
    }

    /// Waits for the outputs of the next half, in the order of [`Self::play`] and
    /// [`Self::learn`], which starts both halves.
    pub fn wait(&mut self) -> Result<(), Box<dyn Error>> {
        self.0.wait_for("done").map(drop)
    }

    /// Starts the backward pass of a half from its slopes.
    pub fn backward(&mut self, half: usize) -> Result<(), Box<dyn Error>> {
        self.0.send(&format!("backward {half}"))
    }

    /// Starts to update the weights from both halves. The next batch can already follow.
    pub fn update(
        &mut self,
        rate: f32,
        max_norm: f32,
        keep: f32,
        sample: bool,
    ) -> Result<(), Box<dyn Error>> {
        let suffix = if sample { " stats" } else { "" };
        self.0.send(&format!(
            "update {rate:.8e} {max_norm:.8e} {keep:.8e}{suffix}"
        ))
    }

    /// Waits for the gradient norm of the last update before clipping.
    pub fn norm(&mut self, sample: bool) -> Result<(f32, Vec<MatrixGradient>), Box<dyn Error>> {
        self.0.norm_reply(sample)
    }
}

/// Returns the chip that keeps the observation of a decision.
#[must_use]
pub fn chip_of(decision: usize) -> usize {
    decision / (HALF / CHIPS) % CHIPS
}

impl Drop for Device {
    fn drop(&mut self) {
        // The worker closes the device and leaves once its input ends.
        self.commands = None;
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.path);
    }
}

fn never_block(pipe: &ChildStdout) -> Result<(), Box<dyn Error>> {
    // SAFETY: The descriptor is open, and the flags are plain numbers.
    #[expect(
        unsafe_code,
        reason = "the standard library cannot set this for a pipe"
    )]
    let result = unsafe {
        let flags = libc::fcntl(pipe.as_raw_fd(), libc::F_GETFL);
        libc::fcntl(pipe.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK)
    };
    if result < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

fn share(path: &Path, size: usize) -> Result<MmapMut, Box<dyn Error>> {
    let file: File = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    file.set_len(size as u64)?;
    // SAFETY: The worker and trainer take turns on each region. During step, the worker
    // reads slopes and the trainer may write the disjoint inputs. A stream takes turns on halves.
    #[expect(unsafe_code, reason = "another process shares the memory")]
    let map = unsafe { MmapMut::map_mut(&file) }?;
    Ok(map)
}

/// The chunks and places of a stream must fit where dense inputs would be.
const _: () =
    assert!(HALVES * HALF_WORDS * 4 + BOARDS * size_of::<Place>() <= 2 * BOARDS * BOARD_INPUTS);

/// A number that any bytes of its size can hold.
trait Plain: Copy {}
impl Plain for f32 {}
impl Plain for Bf16 {}
impl Plain for u32 {}

fn numbers<T: Plain>(bytes: &[u8]) -> &[T] {
    // SAFETY: Every bit pattern is a valid `Plain` number.
    #[expect(unsafe_code, reason = "the shared bytes hold numbers")]
    let (before, numbers, after) = unsafe { bytes.align_to() };
    assert!(before.is_empty() && after.is_empty());
    numbers
}

fn numbers_mut<T: Plain>(bytes: &mut [u8]) -> &mut [T] {
    // SAFETY: Every bit pattern is a valid `Plain` number.
    #[expect(unsafe_code, reason = "the shared bytes hold numbers")]
    let (before, numbers, after) = unsafe { bytes.align_to_mut() };
    assert!(before.is_empty() && after.is_empty());
    numbers
}

fn write(bytes: &mut [u8], weights: &[f32]) {
    numbers_mut(bytes).copy_from_slice(weights);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_tables_that_meet_a_rival_take_its_moves() {
        let (own, other) = (Bf16::from(1.0), Bf16::from(2.0));
        let mut outputs = vec![own; 2 * RIVAL_STRIDE * BOARD_OUTPUTS];
        let rival = vec![other; 2 * BOARD_OUTPUTS];
        copy_rival_moves(&mut outputs, &rival, [false, true].into_iter());
        let (kept, taken) = outputs.split_at((2 * RIVAL_STRIDE - 1) * BOARD_OUTPUTS);
        assert!(kept.iter().all(|&number| number == own));
        let win = Answer::win_outputs().next().unwrap();
        assert_eq!((taken[0], taken[win]), (other, own));
    }
}
