//! Tenstorrent inference backend for live [`shuai_net::Shuai`] gameplay.
//!
//! Spawns `python -m tt_shuai.infer` on a single Wormhole chip and exchanges encoded boards and
//! logits over a shared memory file, keeping the CPU [`shuai_net::Network`] available as reference.

use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use memmap2::MmapMut;
use miette::{IntoDiagnostic, Result, miette};
use shuai_net::{Evaluator, INPUTS, Network, OUTPUTS, TOKENS};

const MAX_BATCH: usize = 16;
const BOARD_INPUTS: usize = TOKENS * INPUTS;
const BOARD_OUTPUTS: usize = TOKENS * OUTPUTS;
static INSTANCE_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Evaluates [`shuai_net::Shuai`] positions on a Tenstorrent card over shared memory.
///
/// Maps up to `24x24` run on the fast traced single-chip TT path (up to 16 boards/batch).
/// Larger dynamic grids (`32x32`, `50x50+`) fall back cleanly to the bundled CPU [`Network`].
pub struct TtEvaluator {
    inner: Mutex<TtClient>,
    fallback: Network,
    model_path: PathBuf,
}

struct TtClient {
    child: Child,
    commands: Option<ChildStdin>,
    replies: BufReader<ChildStdout>,
    shm_path: PathBuf,
    map: MmapMut,
    in_bytes: usize,
}

impl fmt::Debug for TtEvaluator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TtEvaluator")
            .field("model_path", &self.model_path)
            .finish_non_exhaustive()
    }
}

impl TtEvaluator {
    /// Starts the single-chip Tenstorrent inference worker for `model_path`.
    ///
    /// Uses `python` when provided; otherwise reads `SHUAI_PYTHON` or defaults to the bundled
    /// `tt-shuai` Pixi environment.
    ///
    /// # Errors
    /// Returns an error if the shared-memory buffer cannot be created or the worker fails to start.
    pub fn start(model_path: &Path, python: Option<&str>) -> Result<Self> {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .ok_or_else(|| miette!("could not locate workspace root"))?;
        let python_cmd = match python {
            Some(cmd) => cmd.to_owned(),
            None => std::env::var("SHUAI_PYTHON").unwrap_or_else(|_| {
                let bundled = repo_root.join("tt-shuai/.pixi/envs/default/bin/python");
                if bundled.is_file() {
                    bundled.display().to_string()
                } else {
                    "python".to_owned()
                }
            }),
        };

        let in_bytes = MAX_BATCH * BOARD_INPUTS * size_of::<f32>();
        let out_bytes = MAX_BATCH * BOARD_OUTPUTS * size_of::<f32>();
        let total_bytes = in_bytes + out_bytes;
        let id = INSTANCE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let shm_path = PathBuf::from(format!("/dev/shm/shuai-infer-{}-{id}", std::process::id()));
        let map = share(&shm_path, total_bytes)?;

        let mut words = python_cmd.split_whitespace();
        let program = words
            .next()
            .ok_or_else(|| miette!("SHUAI_PYTHON command is empty"))?;
        let mut command = Command::new(program);
        command.args(words).args(["-m", "tt_shuai.infer"]);

        let tt_src = repo_root.join("tt-shuai/src");
        if tt_src.is_dir() {
            let pythonpath = match std::env::var("PYTHONPATH") {
                Ok(existing) if !existing.is_empty() => format!("{}:{existing}", tt_src.display()),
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

        let mut child = command
            .arg(&shm_path)
            .arg(MAX_BATCH.to_string())
            .arg(model_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .into_diagnostic()?;

        let mut client = TtClient {
            commands: child.stdin.take(),
            replies: BufReader::new(
                child
                    .stdout
                    .take()
                    .ok_or_else(|| miette!("inference worker has no stdout"))?,
            ),
            child,
            shm_path,
            map,
            in_bytes,
        };
        client.wait_for("ready")?;
        let fallback =
            Network::decode(&std::fs::read(model_path).into_diagnostic()?).into_diagnostic()?;
        Ok(Self {
            inner: Mutex::new(client),
            fallback,
            model_path: model_path.to_path_buf(),
        })
    }
}

impl Evaluator for TtEvaluator {
    fn forward(&self, inputs: &[f32]) -> Vec<f32> {
        self.forward_batch(inputs, 1)
    }

    fn forward_batch(&self, inputs: &[f32], count: usize) -> Vec<f32> {
        assert_eq!(inputs.len(), count * BOARD_INPUTS);
        let mut out = Vec::with_capacity(count * BOARD_OUTPUTS);
        let mut client = self
            .inner
            .lock()
            .expect("TT inference client mutex is never poisoned");
        for chunk in inputs.chunks(MAX_BATCH * BOARD_INPUTS) {
            let chunk_boards = chunk.len() / BOARD_INPUTS;
            let result = client
                .infer(chunk, chunk_boards)
                .expect("TT inference worker remains alive during evaluation");
            out.extend_from_slice(result);
        }
        out
    }
    fn forward_grid_batch(
        &self,
        inputs: &[f32],
        count: usize,
        token_rows: usize,
        token_cols: usize,
    ) -> Vec<f32> {
        if token_rows == 8 && token_cols == 8 {
            return self.forward_batch(inputs, count);
        }
        self.fallback
            .forward_grid_batch(inputs, count, token_rows, token_cols)
    }
}

impl TtClient {
    fn infer(&mut self, inputs: &[f32], count: usize) -> Result<&[f32]> {
        assert!((1..=MAX_BATCH).contains(&count));
        let in_slice = floats_mut(&mut self.map[..self.in_bytes]);
        in_slice[..count * BOARD_INPUTS].copy_from_slice(inputs);
        let commands = self
            .commands
            .as_mut()
            .ok_or_else(|| miette!("TT inference worker has stopped"))?;
        writeln!(commands, "infer {count}").into_diagnostic()?;
        commands.flush().into_diagnostic()?;
        self.wait_for("done")?;
        let out_slice = floats(&self.map[self.in_bytes..]);
        Ok(&out_slice[..count * BOARD_OUTPUTS])
    }

    fn wait_for(&mut self, expected: &str) -> Result<()> {
        let mut line = String::new();
        while line.trim() != expected {
            line.clear();
            if self.replies.read_line(&mut line).into_diagnostic()? == 0 {
                return Err(miette!("TT inference worker exited before '{expected}'"));
            }
        }
        Ok(())
    }
}

impl Drop for TtClient {
    fn drop(&mut self) {
        self.commands = None;
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.shm_path);
    }
}

fn share(path: &Path, size: usize) -> Result<MmapMut> {
    let file: File = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .into_diagnostic()?;
    file.set_len(size as u64).into_diagnostic()?;
    // SAFETY: Only the spawned inference worker maps this file, and access is strictly turn-taking.
    #[expect(unsafe_code, reason = "shared memory with the TT inference worker")]
    let map = unsafe { MmapMut::map_mut(&file) }.into_diagnostic()?;
    Ok(map)
}

fn floats(bytes: &[u8]) -> &[f32] {
    // SAFETY: Every 4-byte aligned bit pattern is valid as an `f32` value.
    #[expect(unsafe_code, reason = "the shared memory buffer stores f32 values")]
    let (before, values, after) = unsafe { bytes.align_to() };
    assert!(before.is_empty() && after.is_empty());
    values
}

fn floats_mut(bytes: &mut [u8]) -> &mut [f32] {
    // SAFETY: Every 4-byte aligned bit pattern is valid as an `f32` value.
    #[expect(unsafe_code, reason = "the shared memory buffer stores f32 values")]
    let (before, values, after) = unsafe { bytes.align_to_mut() };
    assert!(before.is_empty() && after.is_empty());
    values
}
