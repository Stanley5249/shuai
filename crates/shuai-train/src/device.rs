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
/// It only computes answers and gradients. Every call waits for the result.
pub struct Device {
    child: Child,
    commands: Option<ChildStdin>,
    replies: BufReader<ChildStdout>,
    path: PathBuf,
    map: MmapMut,
    parts: Parts,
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

        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("device/worker.py");
        let mut words = python.split_whitespace();
        let mut child = Command::new(words.next().ok_or("the Python command is empty")?)
            .args(words)
            .arg(script)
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
        };
        device.wait_for("ready")?;
        Ok(device)
    }

    /// Replaces the weights.
    pub fn load(&mut self, weights: &[f32]) -> Result<(), Box<dyn Error>> {
        write(&mut self.map[self.parts.weights.clone()], weights);
        self.run("load")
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

    /// Answers like [`Self::answer`], and remembers what [`Self::backward`] needs.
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

    fn run(&mut self, command: &str) -> Result<(), Box<dyn Error>> {
        let commands = self.commands.as_mut().ok_or("the worker has stopped")?;
        writeln!(commands, "{command}")?;
        self.wait_for("done")
    }

    /// Skips the log lines of TTNN, which share the output.
    fn wait_for(&mut self, reply: &str) -> Result<(), Box<dyn Error>> {
        let mut line = String::new();
        while line.trim() != reply {
            line.clear();
            if self.replies.read_line(&mut line)? == 0 {
                return Err(format!("the worker stopped before it was {reply}").into());
            }
        }
        Ok(())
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
    // SAFETY: Only the worker opens this file too, and the two take turns.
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
