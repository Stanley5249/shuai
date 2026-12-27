//! High-throughput Tenstorrent-accelerated paired development arena and latency profiler.
//!
//! Runs multiple paired games concurrently on CPU threads feeding a single shared Wormhole chip
//! through a dynamic batching dispatcher, overlapping CPU PUCT/encoding with traced TT execution.
//! Supports comparing two different checkpoints (even of different shapes) on the same chip via
//! `tt_shuai.infer`'s multi-slot `load` command, and includes an optional sequential
//! `--latency-games` pass to audit exact single-client p50/p95/p99 latency against the 500 ms
//! live tick budget.
//!
//! ```text
//! tt_arena <first spec> <second spec> [games] [start_seed]
//!   [--concurrency N] [--max-batch N] [--latency-games N] [--linger-us N] [--replays <dir>]
//! ```

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime};

use memmap2::MmapMut;
use miette::{IntoDiagnostic, Result, miette};
use shuai_net::{Evaluator, INPUTS, Network, OUTPUTS, SearchConfig, Shuai, TOKENS};
use shuai_sim::prelude::{Attack, Bot, Game, Replay, Terrain, View, random_map};

const MAX_TURNS: u32 = 2000;
const FAST_TOKEN_SIDE: usize = 8;
const BOARD_INPUTS: usize = TOKENS * INPUTS;
const BOARD_OUTPUTS: usize = TOKENS * OUTPUTS;
const LISTED_REPLAYS: usize = 10;

type BotBuilder = fn(Arc<Network>) -> Shuai;
type ReplySlot = Arc<(Mutex<ReplyState>, Condvar)>;

static SHM_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq, Eq)]
enum ReplyState {
    Pending,
    Done,
    Failed(String),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PolicyMode {
    Standard,
    Raw,
    Search,
    Hybrid,
}

struct Spec {
    raw_arg: String,
    path: String,
    network: Arc<Network>,
    mode: PolicyMode,
    build: BotBuilder,
    config: SearchConfig,
}

struct Cli {
    first: String,
    second: String,
    games: u64,
    seed_offset: u64,
    concurrency: Option<usize>,
    max_batch: Option<usize>,
    latency_games: u64,
    linger_us: u64,
    replays_dir: Option<PathBuf>,
}

fn parse_cli() -> Result<Cli> {
    let mut positional: Vec<String> = Vec::new();
    let mut concurrency: Option<usize> = None;
    let mut max_batch: Option<usize> = None;
    let mut latency_games = 0_u64;
    let mut linger_us = 150_u64;
    let mut replays_dir: Option<PathBuf> = None;

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--concurrency" | "-j" => {
                concurrency = Some(
                    it.next()
                        .ok_or_else(|| miette!("missing value for {arg}"))?
                        .parse::<usize>()
                        .into_diagnostic()?
                        .max(1),
                );
            }
            "--max-batch" => {
                max_batch = Some(
                    it.next()
                        .ok_or_else(|| miette!("missing value for --max-batch"))?
                        .parse::<usize>()
                        .into_diagnostic()?
                        .max(1),
                );
            }
            "--latency-games" => {
                latency_games = it
                    .next()
                    .ok_or_else(|| miette!("missing value for --latency-games"))?
                    .parse()
                    .into_diagnostic()?;
            }
            "--linger-us" => {
                linger_us = it
                    .next()
                    .ok_or_else(|| miette!("missing value for --linger-us"))?
                    .parse()
                    .into_diagnostic()?;
            }
            "--replays" => {
                replays_dir = Some(PathBuf::from(
                    it.next()
                        .ok_or_else(|| miette!("missing value for --replays"))?,
                ));
            }
            "-h" | "--help" => {
                eprintln!(
                    "usage: tt_arena <first spec> <second spec> [games] [start_seed] [--concurrency N] [--max-batch N] [--latency-games N] [--linger-us N] [--replays <dir>]"
                );
                std::process::exit(0);
            }
            _ if arg.starts_with('-') => return Err(miette!("unknown flag: {arg}")),
            _ => positional.push(arg),
        }
    }
    let [first, second, rest @ ..] = positional.as_slice() else {
        return Err(miette!(
            "usage: tt_arena <first spec> <second spec> [games] [start_seed]"
        ));
    };
    let games: u64 = rest
        .first()
        .map_or(Ok(20), |s| s.parse())
        .into_diagnostic()?;
    let seed_offset: u64 = rest.get(1).map_or(Ok(0), |s| s.parse()).into_diagnostic()?;
    Ok(Cli {
        first: first.clone(),
        second: second.clone(),
        games,
        seed_offset,
        concurrency,
        max_batch,
        latency_games: latency_games.min(games),
        linger_us,
        replays_dir,
    })
}

// ============================================================================
// Dynamic Multi-Slot Batching TT Inference Worker
// ============================================================================

struct TtProcess {
    child: Child,
    commands: Option<ChildStdin>,
    replies: BufReader<ChildStdout>,
    shm_path: PathBuf,
    map: MmapMut,
    in_bytes: usize,
    max_batch: usize,
}

impl TtProcess {
    fn start(model_path: &Path, max_batch: usize) -> Result<Self> {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .ok_or_else(|| miette!("could not locate workspace root"))?;
        let python_cmd = std::env::var("SHUAI_PYTHON").unwrap_or_else(|_| {
            let bundled = repo_root.join("tt-shuai/.pixi/envs/default/bin/python");
            if bundled.is_file() {
                bundled.display().to_string()
            } else {
                "python".to_owned()
            }
        });

        let in_bytes = max_batch * BOARD_INPUTS * size_of::<f32>();
        let out_bytes = max_batch * BOARD_OUTPUTS * size_of::<f32>();
        let seq = SHM_SEQ.fetch_add(1, Ordering::Relaxed);
        let shm_path = PathBuf::from(format!(
            "/dev/shm/shuai-tt-arena-{}-{seq}",
            std::process::id()
        ));
        let map = share_mmap(&shm_path, in_bytes + out_bytes)?;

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
            .arg(max_batch.to_string())
            .arg(model_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .into_diagnostic()?;

        let mut proc = Self {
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
            max_batch,
        };
        proc.wait_for("ready")?;
        Ok(proc)
    }

    fn load_slot(&mut self, model_path: &Path) -> Result<usize> {
        let commands = self
            .commands
            .as_mut()
            .ok_or_else(|| miette!("TT inference worker has stopped"))?;
        writeln!(commands, "load {}", model_path.display()).into_diagnostic()?;
        commands.flush().into_diagnostic()?;
        let mut line = String::new();
        loop {
            line.clear();
            if self.replies.read_line(&mut line).into_diagnostic()? == 0 {
                return Err(miette!("TT inference worker exited during 'load'"));
            }
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("loaded ") {
                return rest.parse::<usize>().into_diagnostic();
            }
            if trimmed.starts_with("error") {
                return Err(miette!(
                    "TT inference worker failed during 'load': {trimmed}"
                ));
            }
        }
    }

    fn infer(&mut self, slot: usize, count: usize) -> Result<&[f32]> {
        if slot >= 2 {
            return Err(miette!("invalid TT slot {slot}"));
        }
        if !(1..=self.max_batch).contains(&count) {
            return Err(miette!(
                "invalid TT batch count {count} (max_batch={})",
                self.max_batch
            ));
        }
        let commands = self
            .commands
            .as_mut()
            .ok_or_else(|| miette!("TT inference worker has stopped"))?;
        if slot == 0 {
            writeln!(commands, "infer {count}").into_diagnostic()?;
        } else {
            writeln!(commands, "infer {count} {slot}").into_diagnostic()?;
        }
        commands.flush().into_diagnostic()?;
        self.wait_for("done")?;
        let out_slice = floats(&self.map[self.in_bytes..]);
        Ok(&out_slice[..count * BOARD_OUTPUTS])
    }

    fn input_slice_mut(&mut self) -> &mut [f32] {
        floats_mut(&mut self.map[..self.in_bytes])
    }

    fn wait_for(&mut self, expected: &str) -> Result<()> {
        let mut line = String::new();
        while line.trim() != expected {
            line.clear();
            if self.replies.read_line(&mut line).into_diagnostic()? == 0 {
                return Err(miette!("TT inference worker exited before '{expected}'"));
            }
            let trimmed = line.trim();
            if trimmed.starts_with("error") {
                return Err(miette!("TT inference worker reported error: {trimmed}"));
            }
        }
        Ok(())
    }
}

impl Drop for TtProcess {
    fn drop(&mut self) {
        self.commands = None;
        let _ = self.child.wait();
        let _ = fs::remove_file(&self.shm_path);
    }
}

fn share_mmap(path: &Path, size: usize) -> Result<MmapMut> {
    let file: File = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .into_diagnostic()?;
    file.set_len(size as u64).into_diagnostic()?;
    // SAFETY: Only the spawned inference worker maps this file, and access is strictly turn-taking.
    let map = unsafe { MmapMut::map_mut(&file) }.into_diagnostic()?;
    Ok(map)
}

fn floats(bytes: &[u8]) -> &[f32] {
    // SAFETY: Every 4-byte aligned bit pattern is valid as an `f32` value.
    let (before, values, after) = unsafe { bytes.align_to() };
    assert!(before.is_empty() && after.is_empty());
    values
}

fn floats_mut(bytes: &mut [u8]) -> &mut [f32] {
    // SAFETY: Every 4-byte aligned bit pattern is valid as an `f32` value.
    let (before, values, after) = unsafe { bytes.align_to_mut() };
    assert!(before.is_empty() && after.is_empty());
    values
}

trait BatchWorker: Send {
    fn max_batch(&self) -> usize;
    fn input_slice_mut(&mut self) -> &mut [f32];
    fn infer(&mut self, slot: usize, count: usize) -> Result<&[f32]>;
}

impl BatchWorker for TtProcess {
    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn input_slice_mut(&mut self) -> &mut [f32] {
        Self::input_slice_mut(self)
    }

    fn infer(&mut self, slot: usize, count: usize) -> Result<&[f32]> {
        Self::infer(self, slot, count)
    }
}

struct TtRequest {
    inputs_ptr: *const f32,
    outputs_ptr: *mut f32,
    count: usize,
    done: ReplySlot,
}

// SAFETY: The submitting thread blocks on `done` until the dispatcher marks `Done` or `Failed`,
// guaranteeing exclusive lifetime validity of `inputs_ptr` and `outputs_ptr` throughout.
unsafe impl Send for TtRequest {}

struct DispatchQueue {
    slots: [VecDeque<TtRequest>; 2],
    boards: [usize; 2],
    waiting_games: usize,
    shutdown: bool,
    failed: Option<String>,
}

#[derive(Default)]
struct TtTelemetry {
    calls: AtomicU64,
    boards: AtomicU64,
    exec_ns: AtomicU64,
}

struct DynamicTtHub {
    max_batch: usize,
    queue: Arc<(Mutex<DispatchQueue>, Condvar)>,
    telemetry: Arc<TtTelemetry>,
    dispatcher: Option<std::thread::JoinHandle<()>>,
}

impl DynamicTtHub {
    fn start<W: BatchWorker + 'static>(
        worker: W,
        active_games: Arc<AtomicUsize>,
        linger_us: u64,
    ) -> Self {
        let max_batch = worker.max_batch();
        let queue = Arc::new((
            Mutex::new(DispatchQueue {
                slots: [VecDeque::new(), VecDeque::new()],
                boards: [0, 0],
                waiting_games: 0,
                shutdown: false,
                failed: None,
            }),
            Condvar::new(),
        ));
        let telemetry = Arc::new(TtTelemetry::default());
        let q_clone = Arc::clone(&queue);
        let active_clone = active_games;
        let tel_clone = Arc::clone(&telemetry);

        let dispatcher = std::thread::spawn(move || {
            dispatcher_loop(worker, &q_clone, &active_clone, &tel_clone, linger_us);
        });
        Self {
            max_batch,
            queue,
            telemetry,
            dispatcher: Some(dispatcher),
        }
    }

    fn slot_evaluator(&self, slot: usize, fallback: Arc<Network>) -> Arc<dyn Evaluator> {
        assert!(slot < 2, "TT hub supports slots 0 and 1, got {slot}");
        Arc::new(TtSlotEvaluator {
            slot,
            max_batch: self.max_batch,
            queue: Arc::clone(&self.queue),
            fallback,
        })
    }

    fn reset_telemetry(&self) {
        self.telemetry.calls.store(0, Ordering::Relaxed);
        self.telemetry.boards.store(0, Ordering::Relaxed);
        self.telemetry.exec_ns.store(0, Ordering::Relaxed);
    }

    fn snapshot_telemetry(&self) -> (u64, u64, u64) {
        (
            self.telemetry.calls.load(Ordering::Relaxed),
            self.telemetry.boards.load(Ordering::Relaxed),
            self.telemetry.exec_ns.load(Ordering::Relaxed),
        )
    }

    fn shutdown(&mut self) {
        {
            let (lock, cv) = &*self.queue;
            let mut q = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.shutdown = true;
            cv.notify_all();
        }
        if let Some(handle) = self.dispatcher.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for DynamicTtHub {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn notify_reply(done: &ReplySlot, state: ReplyState) {
    let (rlock, rcv) = &**done;
    *rlock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = state;
    rcv.notify_one();
}

fn fail_all_pending(
    queue: &Arc<(Mutex<DispatchQueue>, Condvar)>,
    picked: &mut Vec<TtRequest>,
    reason: &str,
) {
    let mut to_fail: Vec<TtRequest> = Vec::new();
    to_fail.append(picked);
    {
        let (lock, cv) = &**queue;
        let mut q = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if q.failed.is_none() {
            q.failed = Some(reason.to_owned());
        }
        q.shutdown = true;
        q.boards = [0, 0];
        q.waiting_games = 0;
        for slot in &mut q.slots {
            to_fail.extend(slot.drain(..));
        }
        cv.notify_all();
    }
    for req in to_fail {
        notify_reply(&req.done, ReplyState::Failed(reason.to_owned()));
    }
}

struct FailOnUnwind<'a> {
    queue: &'a Arc<(Mutex<DispatchQueue>, Condvar)>,
    picked: Vec<TtRequest>,
    armed: bool,
}

impl Drop for FailOnUnwind<'_> {
    fn drop(&mut self) {
        if self.armed {
            fail_all_pending(
                self.queue,
                &mut self.picked,
                "TT dispatcher thread panicked unexpectedly",
            );
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "single event loop owns linger coalescing, fair slot scheduling, and error propagation"
)]
fn dispatcher_loop<W: BatchWorker>(
    mut worker: W,
    queue: &Arc<(Mutex<DispatchQueue>, Condvar)>,
    active_games: &Arc<AtomicUsize>,
    telemetry: &Arc<TtTelemetry>,
    linger_us: u64,
) {
    let max_batch = worker.max_batch();
    let linger = Duration::from_micros(linger_us);
    let mut guard = FailOnUnwind {
        queue,
        picked: Vec::with_capacity(max_batch),
        armed: true,
    };
    let mut skipped = [0_u8; 2];

    loop {
        guard.picked.clear();
        let (slot, total_boards) = {
            let (lock, cv) = &**queue;
            let mut q = lock.lock().expect("dispatch queue not poisoned");
            while q.boards[0] == 0 && q.boards[1] == 0 && !q.shutdown {
                q = cv.wait(q).expect("dispatch queue not poisoned");
            }
            if q.boards[0] == 0 && q.boards[1] == 0 && q.shutdown {
                guard.armed = false;
                return;
            }

            // Briefly linger only if active CPU threads are still encoding and we haven't filled
            // a batch yet; fires immediately once all active games are waiting or batch is full.
            if linger_us > 0 {
                let deadline = Instant::now() + linger;
                loop {
                    let best_boards = q.boards[0].max(q.boards[1]);
                    let active = active_games.load(Ordering::Relaxed).max(1);
                    if best_boards >= max_batch || q.waiting_games >= active || q.shutdown {
                        break;
                    }
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    if rem.is_zero() {
                        break;
                    }
                    let (wait_guard, timeout) = cv
                        .wait_timeout(q, rem)
                        .expect("dispatch queue not poisoned");
                    q = wait_guard;
                    if timeout.timed_out() {
                        break;
                    }
                }
            }

            // Pick the fuller slot, with a starvation cap so mixed workloads stay balanced.
            let chosen_slot = if q.boards[0] > 0 && skipped[0] >= 2 {
                0
            } else if q.boards[1] > 0 && skipped[1] >= 2 {
                1
            } else {
                usize::from(q.boards[1] > q.boards[0])
            };
            let other_slot = 1 - chosen_slot;
            skipped[chosen_slot] = 0;
            if q.boards[other_slot] > 0 {
                skipped[other_slot] = skipped[other_slot].saturating_add(1);
            } else {
                skipped[other_slot] = 0;
            }

            let mut acc = 0_usize;
            while let Some(front) = q.slots[chosen_slot].front() {
                if acc > 0 && acc + front.count > max_batch {
                    break;
                }
                let req = q.slots[chosen_slot].pop_front().expect("checked non-empty");
                q.boards[chosen_slot] -= req.count;
                q.waiting_games = q.waiting_games.saturating_sub(1);
                acc += req.count;
                guard.picked.push(req);
                if acc >= max_batch {
                    break;
                }
            }
            (chosen_slot, acc)
        };

        let t0 = Instant::now();
        {
            let shm_in = worker.input_slice_mut();
            let mut offset = 0_usize;
            for req in &guard.picked {
                let len = req.count * BOARD_INPUTS;
                // SAFETY: caller blocks on `req.done` until `Done` or `Failed` is signaled below.
                let src = unsafe { std::slice::from_raw_parts(req.inputs_ptr, len) };
                shm_in[offset..offset + len].copy_from_slice(src);
                offset += len;
            }
        }
        let outputs = match worker.infer(slot, total_boards) {
            Ok(out) => out,
            Err(err) => {
                let reason = format!("TT inference worker failed: {err}");
                fail_all_pending(queue, &mut guard.picked, &reason);
                guard.armed = false;
                return;
            }
        };
        let exec_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        telemetry.calls.fetch_add(1, Ordering::Relaxed);
        telemetry
            .boards
            .fetch_add(total_boards as u64, Ordering::Relaxed);
        telemetry.exec_ns.fetch_add(exec_ns, Ordering::Relaxed);

        let mut offset = 0_usize;
        for req in guard.picked.drain(..) {
            let len = req.count * BOARD_OUTPUTS;
            // SAFETY: caller blocks on `req.done` until notified below, and owns `outputs_ptr`.
            let dst = unsafe { std::slice::from_raw_parts_mut(req.outputs_ptr, len) };
            dst.copy_from_slice(&outputs[offset..offset + len]);
            offset += len;
            notify_reply(&req.done, ReplyState::Done);
        }
    }
}

struct TtSlotEvaluator {
    slot: usize,
    max_batch: usize,
    queue: Arc<(Mutex<DispatchQueue>, Condvar)>,
    fallback: Arc<Network>,
}

impl std::fmt::Debug for TtSlotEvaluator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TtSlotEvaluator")
            .field("slot", &self.slot)
            .field("max_batch", &self.max_batch)
            .finish_non_exhaustive()
    }
}

impl Evaluator for TtSlotEvaluator {
    fn forward(&self, inputs: &[f32]) -> Vec<f32> {
        self.forward_batch(inputs, 1)
    }

    fn forward_batch(&self, inputs: &[f32], count: usize) -> Vec<f32> {
        assert_eq!(inputs.len(), count * BOARD_INPUTS);
        if count == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0_f32; count * BOARD_OUTPUTS];
        let mut out_offset = 0_usize;
        for chunk in inputs.chunks(self.max_batch * BOARD_INPUTS) {
            let chunk_boards = chunk.len() / BOARD_INPUTS;
            let out_len = chunk_boards * BOARD_OUTPUTS;
            let done: ReplySlot = Arc::new((Mutex::new(ReplyState::Pending), Condvar::new()));
            let early_error: Option<String> = {
                let (lock, cv) = &*self.queue;
                let mut q = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(reason) = &q.failed {
                    Some(reason.clone())
                } else if q.shutdown {
                    Some("TT hub already shut down".to_owned())
                } else {
                    q.boards[self.slot] += chunk_boards;
                    q.waiting_games += 1;
                    q.slots[self.slot].push_back(TtRequest {
                        inputs_ptr: chunk.as_ptr(),
                        outputs_ptr: out[out_offset..out_offset + out_len].as_mut_ptr(),
                        count: chunk_boards,
                        done: Arc::clone(&done),
                    });
                    cv.notify_one();
                    None
                }
            };
            if let Some(reason) = early_error {
                panic!("{reason}");
            }
            // Wait unconditionally until dispatcher finishes touching `chunk`/`out` pointers.
            let failed_reason: Option<String> = {
                let (rlock, rcv) = &*done;
                let mut state = rlock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                while *state == ReplyState::Pending {
                    state = rcv
                        .wait(state)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                match &*state {
                    ReplyState::Failed(reason) => Some(reason.clone()),
                    ReplyState::Done | ReplyState::Pending => None,
                }
            };
            if let Some(reason) = failed_reason {
                panic!("{reason}");
            }
            out_offset += out_len;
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
        if token_rows == FAST_TOKEN_SIDE && token_cols == FAST_TOKEN_SIDE {
            return self.forward_batch(inputs, count);
        }
        self.fallback
            .forward_grid_batch(inputs, count, token_rows, token_cols)
    }
}

// ============================================================================
// Game Execution & Telemetry
// ============================================================================

#[derive(Default)]
struct SideStats {
    land_at_50_sum: u64,
    army_at_300_sum: u64,
    cities_at_300_sum: u64,
    max_stack_ratio_300_sum: f64,
    at_50_count: u64,
    at_300_count: u64,
    lat_us: Vec<u32>,
}

impl SideStats {
    fn merge(&mut self, other: &Self) {
        self.land_at_50_sum += other.land_at_50_sum;
        self.army_at_300_sum += other.army_at_300_sum;
        self.cities_at_300_sum += other.cities_at_300_sum;
        self.max_stack_ratio_300_sum += other.max_stack_ratio_300_sum;
        self.at_50_count += other.at_50_count;
        self.at_300_count += other.at_300_count;
        self.lat_us.extend_from_slice(&other.lat_us);
    }
}

struct Outcome {
    number: u64,
    winner: Option<usize>,
    turns: u32,
    stats: [SideStats; 2],
    replay: Option<Replay>,
}

struct TimedBot {
    inner: Shuai,
    lat_us: Vec<u32>,
}

impl TimedBot {
    fn decide_timed(&mut self, view: &View) -> Option<Attack> {
        let t0 = Instant::now();
        let mv = self.inner.decide(view);
        self.lat_us
            .push(u32::try_from(t0.elapsed().as_micros()).unwrap_or(u32::MAX));
        mv
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "stack ratio fits cleanly in f64"
)]
fn play_one(
    specs: &[Spec; 2],
    evals: &[Option<Arc<dyn Evaluator>>; 2],
    seed_offset: u64,
    number: u64,
    replay_slots: &AtomicUsize,
) -> Outcome {
    let seed = seed_offset + number / 2;
    let swapped = number % 2 == 1;
    let order = if swapped { [1, 0] } else { [0, 1] };
    let setup = random_map(&[1, 2], seed);
    let mut game = Game::new(&setup).expect("generated maps are valid");

    let mut bots: [TimedBot; 2] = order.map(|idx| {
        let spec = &specs[idx];
        let mut bot = (spec.build)(Arc::clone(&spec.network)).with_search_config(spec.config);
        if let Some(ev) = &evals[idx] {
            bot = bot.with_evaluator(Arc::clone(ev));
        }
        TimedBot {
            inner: bot,
            lat_us: Vec::with_capacity(512),
        }
    });
    let mut stats = [SideStats::default(), SideStats::default()];

    for _ in 0..MAX_TURNS {
        if game.winning_team().is_some() {
            break;
        }
        for (seat, bot) in bots.iter_mut().enumerate() {
            if !game.is_dead(seat) {
                let view = game.view(seat, false);
                if let Some(attack) = bot.decide_timed(&view) {
                    game.push_attack(seat, attack, i64::from(game.turn()));
                }
            }
        }
        game.tick();

        let turn = game.turn();
        if turn == 50 {
            let scores = game.scores();
            for seat in 0..2 {
                if let Some(sc) = scores.iter().find(|s| s.player == seat) {
                    let side = &mut stats[order[seat]];
                    side.land_at_50_sum += u64::from(sc.land);
                    side.at_50_count += 1;
                }
            }
        } else if turn == 300 {
            let full = game.view(0, true);
            for seat in 0..2 {
                let side = &mut stats[order[seat]];
                let me = Terrain::Player(u8::try_from(seat).expect("2 seats"));
                let home = full.generals[seat];
                let mut total_army = 0_i64;
                let mut max_non_home = 0_i32;
                for t in 0..full.grid.size() {
                    if full.terrain[t] == me {
                        total_army += i64::from(full.armies[t]);
                        if Some(t) != home {
                            max_non_home = max_non_home.max(full.armies[t] - 1);
                        }
                    }
                }
                let cities = full
                    .cities
                    .iter()
                    .filter(|&&c| full.terrain[c] == me)
                    .count() as u64;
                side.army_at_300_sum += u64::try_from(total_army).unwrap_or(0);
                side.cities_at_300_sum += cities;
                if total_army > 0 {
                    side.max_stack_ratio_300_sum += f64::from(max_non_home) / total_army as f64;
                }
                side.at_300_count += 1;
            }
        }
    }

    for (seat, bot) in bots.into_iter().enumerate() {
        stats[order[seat]].lat_us = bot.lat_us;
    }

    let winner = game.winning_team().map(|team| {
        let side = usize::from(team - 1);
        if swapped { 1 - side } else { side }
    });
    let should_record = winner != Some(0)
        && replay_slots
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |rem| {
                rem.checked_sub(1)
            })
            .is_ok();
    let replay = should_record.then(|| {
        let names = order.map(|idx| ["First", "Second"][idx].to_owned());
        Replay::record(String::new(), names.into(), setup, &game)
    });

    Outcome {
        number,
        winner,
        turns: game.turn(),
        stats,
        replay,
    }
}

#[expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "orchestrates TT worker startup, optional latency audit pass, concurrent arena, and reporting"
)]
fn main() -> Result<()> {
    let cli = parse_cli()?;
    let specs = [parse_spec(&cli.first)?, parse_spec(&cli.second)?];

    let any_search = specs
        .iter()
        .any(|s| matches!(s.mode, PolicyMode::Search | PolicyMode::Hybrid));
    let cpu_cores = std::thread::available_parallelism().map_or(8, std::num::NonZero::get);
    let default_concurrency = if any_search { cpu_cores.min(16) } else { 64 };
    let concurrency = cli
        .concurrency
        .unwrap_or(default_concurrency)
        .min(usize::try_from(cli.games.max(1)).unwrap_or(64))
        .max(1);
    let max_batch = cli
        .max_batch
        .unwrap_or(if concurrency == 1 { 16 } else { 64 });

    let t_boot = Instant::now();
    let mut proc = TtProcess::start(Path::new(&specs[0].path), max_batch)?;
    let same_weights = specs[0].path == specs[1].path;
    let second_slot: Option<usize> = if same_weights {
        Some(0)
    } else {
        match proc.load_slot(Path::new(&specs[1].path)) {
            Ok(slot) => Some(slot),
            Err(err) => {
                eprintln!(
                    "tt_arena: worker does not support dual-slot load ({err}); restarting slot 0 on TT and using CPU for second checkpoint"
                );
                drop(proc);
                proc = TtProcess::start(Path::new(&specs[0].path), max_batch)?;
                None
            }
        }
    };
    let boot_s = t_boot.elapsed().as_secs_f64();

    let active_games = Arc::new(AtomicUsize::new(1));
    let mut hub = DynamicTtHub::start(proc, Arc::clone(&active_games), cli.linger_us);
    let evals: [Option<Arc<dyn Evaluator>>; 2] = [
        Some(hub.slot_evaluator(0, Arc::clone(&specs[0].network))),
        second_slot.map(|slot| hub.slot_evaluator(slot, Arc::clone(&specs[1].network))),
    ];
    let replay_slots = AtomicUsize::new(if cli.replays_dir.is_some() {
        LISTED_REPLAYS
    } else {
        0
    });

    let mut outcomes: Vec<Outcome> = Vec::with_capacity(usize::try_from(cli.games).unwrap_or(0));

    // Phase 1 (optional): strict sequential latency audit for exact single-client 500 ms check.
    if cli.latency_games > 0 {
        active_games.store(1, Ordering::Relaxed);
        hub.reset_telemetry();
        let t_lat = Instant::now();
        let mut lat0 = Vec::new();
        let mut lat1 = Vec::new();
        for number in 0..cli.latency_games {
            let out = play_one(&specs, &evals, cli.seed_offset, number, &replay_slots);
            lat0.extend_from_slice(&out.stats[0].lat_us);
            lat1.extend_from_slice(&out.stats[1].lat_us);
            outcomes.push(out);
        }
        let lat_s = t_lat.elapsed().as_secs_f64();
        println!(
            "Single-client latency audit ({} sequential games in {lat_s:.1} s):",
            cli.latency_games
        );
        report_latency("  first ", &mut lat0);
        report_latency("  second", &mut lat1);
    }

    // Phase 2: high-throughput concurrent paired games overlapping CPU and TT execution.
    let started = Instant::now();
    hub.reset_telemetry();
    let remaining_games = cli.games.saturating_sub(cli.latency_games);
    if remaining_games > 0 {
        let workers = concurrency.min(usize::try_from(remaining_games).unwrap_or(concurrency));
        active_games.store(workers, Ordering::Relaxed);
        let next_game = AtomicU64::new(cli.latency_games);
        let par_outcomes: Vec<Outcome> = std::thread::scope(|scope| {
            let run_worker = || {
                let mut local = Vec::new();
                loop {
                    let number = next_game.fetch_add(1, Ordering::Relaxed);
                    if number >= cli.games {
                        break;
                    }
                    local.push(play_one(
                        &specs,
                        &evals,
                        cli.seed_offset,
                        number,
                        &replay_slots,
                    ));
                }
                active_games.fetch_sub(1, Ordering::Relaxed);
                local
            };
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(run_worker)).collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("arena game thread does not panic"))
                .collect()
        });
        outcomes.extend(par_outcomes);
    }
    let play_s = started.elapsed().as_secs_f64();
    let (tt_calls, tt_boards, tt_exec_ns) = hub.snapshot_telemetry();
    hub.shutdown();

    outcomes.sort_unstable_by_key(|o| o.number);
    let wins = outcomes.iter().filter(|o| o.winner == Some(0)).count();
    let losses = outcomes.iter().filter(|o| o.winner == Some(1)).count();
    let draws = outcomes.iter().filter(|o| o.winner.is_none()).count();
    let total_turns: u64 = outcomes.iter().map(|o| u64::from(o.turns)).sum();

    let avg_batch = if tt_calls > 0 {
        tt_boards as f64 / tt_calls as f64
    } else {
        0.0
    };
    let tt_seconds = tt_exec_ns as f64 / 1e9;
    let tt_util_pct = if play_s > 0.0 {
        100.0 * tt_seconds / play_s
    } else {
        0.0
    };
    let boards_per_s = if play_s > 0.0 {
        tt_boards as f64 / play_s
    } else {
        0.0
    };
    println!(
        "{} {wins} - {losses} {}, {draws} draws ({} games, {total_turns} turns in {play_s:.2} s play + {boot_s:.1} s boot; concurrency={concurrency}, max_batch={max_batch}, dual_tt={})",
        specs[0].raw_arg,
        specs[1].raw_arg,
        cli.games,
        second_slot.is_some()
    );
    println!(
        "  TT throughput: {tt_boards} boards / {tt_calls} calls (avg_batch={avg_batch:.1}, {boards_per_s:.0} boards/s, TT active={tt_util_pct:.1}%)"
    );

    let mut agg = [SideStats::default(), SideStats::default()];
    for o in &outcomes {
        agg[0].merge(&o.stats[0]);
        agg[1].merge(&o.stats[1]);
    }
    report_side("first ", &mut agg[0]);
    report_side("second", &mut agg[1]);

    if let Some(folder) = &cli.replays_dir {
        let run = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .into_diagnostic()?
            .as_nanos();
        fs::create_dir_all(folder).into_diagnostic()?;
        for (number, turns, mut replay) in outcomes
            .into_iter()
            .filter_map(|o| Some((o.number, o.turns, o.replay?)))
            .take(LISTED_REPLAYS)
        {
            replay.id = format!("tt-arena-{run}-{number}");
            let path = folder.join(format!("{}.gior", replay.id));
            fs::File::create_new(path)
                .into_diagnostic()?
                .write_all(&replay.encode())
                .into_diagnostic()?;
            println!("  replay ({turns} turns): {}", replay.id);
        }
    }
    Ok(())
}

fn parse_spec(spec: &str) -> Result<Spec> {
    let mut config = SearchConfig {
        batch_size: 16,
        ..SearchConfig::default()
    };
    let (mode, build, path): (PolicyMode, BotBuilder, &str) = match spec.split_once(':') {
        Some((prefix, path)) => {
            let (mode_str, opts) = match prefix.split_once('[') {
                Some((m, rest)) => (m, rest.strip_suffix(']')),
                None => (prefix, None),
            };
            if let Some(opts) = opts {
                for item in opts.split(',').filter(|s| !s.is_empty()) {
                    let (k, v) = item
                        .split_once('=')
                        .ok_or_else(|| miette!("bad search option: {item}"))?;
                    match k {
                        "sims" => config.simulations = v.parse().into_diagnostic()?,
                        "batch" => config.batch_size = v.parse::<usize>().into_diagnostic()?.max(1),
                        "cpuct" => config.c_puct = v.parse().into_diagnostic()?,
                        "static" => {
                            config.static_eval_weight =
                                v.parse::<f32>().into_diagnostic()?.clamp(0.0, 1.0);
                        }
                        _ => return Err(miette!("unknown search option: {k}")),
                    }
                }
            }
            match mode_str {
                "raw" => (PolicyMode::Raw, Shuai::raw, path),
                "search" => (PolicyMode::Search, Shuai::search, path),
                "hybrid" => (PolicyMode::Hybrid, Shuai::hybrid, path),
                _ => (PolicyMode::Standard, Shuai::new, spec),
            }
        }
        None => (PolicyMode::Standard, Shuai::new, spec),
    };
    let network =
        Arc::new(Network::decode(&std::fs::read(path).into_diagnostic()?).into_diagnostic()?);
    Ok(Spec {
        raw_arg: spec.to_owned(),
        path: path.to_owned(),
        network,
        mode,
        build,
        config,
    })
}

#[expect(
    clippy::cast_precision_loss,
    reason = "sample counts and timings are small"
)]
fn report_latency(label: &str, samples: &mut [u32]) {
    if samples.is_empty() {
        return;
    }
    samples.sort_unstable();
    let n = samples.len();
    let mean_ms = (samples.iter().map(|&v| u64::from(v)).sum::<u64>() as f64 / n as f64) / 1000.0;
    let p50_ms = f64::from(samples[n / 2]) / 1000.0;
    let p95_ms = f64::from(samples[(n * 95 / 100).min(n - 1)]) / 1000.0;
    let p99_ms = f64::from(samples[(n * 99 / 100).min(n - 1)]) / 1000.0;
    println!(
        "{label}: mean {mean_ms:6.2} ms, p50 {p50_ms:6.2} ms, p95 {p95_ms:6.2} ms, p99 {p99_ms:6.2} ms ({n} turns)"
    );
}

#[expect(
    clippy::cast_precision_loss,
    reason = "sample counts and stats fit cleanly in f64"
)]
fn report_side(label: &str, s: &mut SideStats) {
    let land50 = if s.at_50_count > 0 {
        s.land_at_50_sum as f64 / s.at_50_count as f64
    } else {
        0.0
    };
    let army300 = if s.at_300_count > 0 {
        s.army_at_300_sum as f64 / s.at_300_count as f64
    } else {
        0.0
    };
    let cities300 = if s.at_300_count > 0 {
        s.cities_at_300_sum as f64 / s.at_300_count as f64
    } else {
        0.0
    };
    let conc300 = if s.at_300_count > 0 {
        100.0 * s.max_stack_ratio_300_sum / s.at_300_count as f64
    } else {
        0.0
    };
    s.lat_us.sort_unstable();
    let n = s.lat_us.len().max(1);
    let mean_ms = (s.lat_us.iter().map(|&v| u64::from(v)).sum::<u64>() as f64 / n as f64) / 1000.0;
    let p50_ms = f64::from(s.lat_us.get(n / 2).copied().unwrap_or(0)) / 1000.0;
    let p95_ms = f64::from(
        s.lat_us
            .get((n * 95 / 100).min(n - 1))
            .copied()
            .unwrap_or(0),
    ) / 1000.0;
    let p99_ms = f64::from(
        s.lat_us
            .get((n * 99 / 100).min(n - 1))
            .copied()
            .unwrap_or(0),
    ) / 1000.0;
    println!(
        "  {label}: land@50={land50:4.1} army@300={army300:5.1} cities@300={cities300:4.2} stack@300={conc300:4.1}% | turn mean={mean_ms:6.2}ms p50={p50_ms:6.2}ms p95={p95_ms:6.2}ms p99={p99_ms:6.2}ms ({n} turns)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use shuai_net::Shape;

    enum FailureMode {
        None,
        ErrorOnCall(usize),
        PanicOnCall(usize),
    }

    struct MockWorker {
        max_batch: usize,
        inputs: Vec<f32>,
        outputs: Vec<f32>,
        calls: usize,
        failure: FailureMode,
    }

    impl MockWorker {
        fn new(max_batch: usize, failure: FailureMode) -> Self {
            Self {
                max_batch,
                inputs: vec![0.0; max_batch * BOARD_INPUTS],
                outputs: vec![0.0; max_batch * BOARD_OUTPUTS],
                calls: 0,
                failure,
            }
        }
    }

    impl BatchWorker for MockWorker {
        fn max_batch(&self) -> usize {
            self.max_batch
        }

        fn input_slice_mut(&mut self) -> &mut [f32] {
            &mut self.inputs
        }

        fn infer(&mut self, slot: usize, count: usize) -> Result<&[f32]> {
            self.calls += 1;
            match self.failure {
                FailureMode::ErrorOnCall(n) if self.calls == n => {
                    return Err(miette!("simulated worker error on call {n}"));
                }
                FailureMode::PanicOnCall(n) if self.calls == n => {
                    panic!("simulated worker panic on call {n}");
                }
                _ => {}
            }
            #[expect(clippy::cast_precision_loss, reason = "slot is 0 or 1")]
            let slot_bias = (slot + 1) as f32 * 100.0;
            for b in 0..count {
                let tag = self.inputs[b * BOARD_INPUTS];
                let out_slice = &mut self.outputs[b * BOARD_OUTPUTS..(b + 1) * BOARD_OUTPUTS];
                out_slice.fill(slot_bias + tag);
            }
            Ok(&self.outputs[..count * BOARD_OUTPUTS])
        }
    }

    fn tiny_net() -> Arc<Network> {
        let mut rng = fastrand::Rng::with_seed(7);
        Arc::new(Network::random(
            Shape {
                width: 16,
                layers: 1,
                heads: 2,
                hidden: 32,
                dynamics: 0,
            },
            &mut rng,
        ))
    }

    #[test]
    fn hub_coalesces_batches_and_routes_two_slots() {
        let active = Arc::new(AtomicUsize::new(4));
        let mut hub = DynamicTtHub::start(MockWorker::new(8, FailureMode::None), active, 500);
        let fallback = tiny_net();
        let ev0 = hub.slot_evaluator(0, Arc::clone(&fallback));
        let ev1 = hub.slot_evaluator(1, fallback);

        assert_eq!(ev0.forward_batch(&[], 0), [] as [f32; 0]);

        std::thread::scope(|scope| {
            for t in 0..4_usize {
                let ev = if t % 2 == 0 {
                    Arc::clone(&ev0)
                } else {
                    Arc::clone(&ev1)
                };
                let expected_bias = if t % 2 == 0 { 100.0_f32 } else { 200.0_f32 };
                scope.spawn(move || {
                    for iter in 0..10_usize {
                        let count = 2;
                        let mut inp = vec![0.0_f32; count * BOARD_INPUTS];
                        #[expect(clippy::cast_precision_loss, reason = "small test counters")]
                        let tag0 = (t * 100 + iter * 2) as f32;
                        #[expect(clippy::cast_precision_loss, reason = "small test counters")]
                        let tag1 = (t * 100 + iter * 2 + 1) as f32;
                        inp[0] = tag0;
                        inp[BOARD_INPUTS] = tag1;
                        let out = ev.forward_batch(&inp, count);
                        assert_eq!(out.len(), count * BOARD_OUTPUTS);
                        assert!((out[0] - (expected_bias + tag0)).abs() < 1e-6);
                        assert!((out[BOARD_OUTPUTS] - (expected_bias + tag1)).abs() < 1e-6);
                    }
                });
            }
        });

        let (calls, boards, _) = hub.snapshot_telemetry();
        assert_eq!(boards, 4 * 10 * 2);
        assert!(calls > 0 && calls <= boards);
        hub.shutdown();
    }

    #[test]
    fn hub_propagates_worker_error_without_deadlock() {
        let active = Arc::new(AtomicUsize::new(2));
        let mut hub =
            DynamicTtHub::start(MockWorker::new(4, FailureMode::ErrorOnCall(2)), active, 0);
        let ev = hub.slot_evaluator(0, tiny_net());

        // First call succeeds.
        let inp = vec![3.0_f32; BOARD_INPUTS];
        let out = ev.forward(&inp);
        assert!((out[0] - 103.0).abs() < 1e-6);

        // Second call fails cleanly without hanging.
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ev.forward(&inp);
        }));
        assert!(res.is_err());

        // Subsequent call also fails immediately without hanging.
        let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ev.forward(&inp);
        }));
        assert!(res2.is_err());
        hub.shutdown();
    }

    #[test]
    fn hub_propagates_worker_panic_without_deadlock() {
        let active = Arc::new(AtomicUsize::new(2));
        let mut hub =
            DynamicTtHub::start(MockWorker::new(4, FailureMode::PanicOnCall(1)), active, 0);
        let ev = hub.slot_evaluator(0, tiny_net());
        let inp = vec![1.0_f32; BOARD_INPUTS];
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ev.forward(&inp);
        }));
        assert!(res.is_err());
        hub.shutdown();
    }
}
