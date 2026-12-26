use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use memmap2::MmapMut;
use shuai_net::{INPUTS, OUTPUTS, Shape, TOKENS};

use crate::bf16::Bf16;

/// The boards that the device computes at once.
pub const BOARDS: usize = 1024;
/// The numbers that one board gives the network.
pub const BOARD_INPUTS: usize = TOKENS * INPUTS;
/// The numbers that the network answers for one board.
pub const BOARD_OUTPUTS: usize = TOKENS * OUTPUTS;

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
}

impl Device {
    /// Starts the worker with `python`, a command line that has TTNN.
    pub fn start(python: &str, shape: Shape, weights: &[f32]) -> Result<Self, Box<dyn Error>> {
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
        let parts = Parts {
            weights: part(4 * shape.size()),
            gradient: part(4 * shape.size()),
            inputs: part(2 * BOARDS * BOARD_INPUTS),
            outputs: part(2 * BOARDS * BOARD_OUTPUTS),
            slopes: part(2 * BOARDS * BOARD_OUTPUTS),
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
        self.train_step_with_inputs(rate, max_norm, keep, sample, |_| {})
    }

    /// Prepares the next batch while the worker reads slopes and updates weights.
    pub fn train_step_with_inputs(
        &mut self,
        rate: f32,
        max_norm: f32,
        keep: f32,
        sample: bool,
        prepare: impl FnOnce(&mut [Bf16]),
    ) -> Result<(f32, Vec<MatrixGradient>), Box<dyn Error>> {
        let suffix = if sample { " stats" } else { "" };
        self.send(&format!(
            "step {rate:.8e} {max_norm:.8e} {keep:.8e}{suffix}"
        ))?;
        prepare(self.inputs());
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
            && (command == "answer" || command == "learn" || command.starts_with("step "))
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
    fn wait_for(&mut self, prefix: &str) -> Result<String, Box<dyn Error>> {
        let mut line = String::new();
        loop {
            line.clear();
            if self.replies.read_line(&mut line)? == 0 {
                return Err(format!("the worker stopped before it was {prefix}").into());
            }
            let trimmed = line.trim();
            if trimmed == prefix || trimmed.starts_with(&format!("{prefix} ")) {
                return Ok(trimmed.to_owned());
            }
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // The worker closes the device and leaves once its input ends.
        self.commands = None;
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.path);
    }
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
    // reads slopes and the trainer may write the disjoint inputs.
    #[expect(unsafe_code, reason = "another process shares the memory")]
    let map = unsafe { MmapMut::map_mut(&file) }?;
    Ok(map)
}

/// A number that any bytes of its size can hold.
trait Plain: Copy {}
impl Plain for f32 {}
impl Plain for Bf16 {}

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
