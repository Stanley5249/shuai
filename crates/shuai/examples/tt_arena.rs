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
type ReplyFlag = Arc<(Mutex<bool>, Condvar)>;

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
        let shm_path = PathBuf::from(format!("/dev/shm/shuai-tt-arena-{}", std::process::id()));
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
            if let Some(rest) = line.trim().strip_prefix("loaded ") {
                return rest.parse::<usize>().into_diagnostic();
            }
        }
    }

    fn infer(&mut self, slot: usize, count: usize) -> Result<&[f32]> {
        assert!((1..=self.max_batch).contains(&count));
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

struct TtRequest {
    inputs_ptr: *const f32,
    outputs_ptr: *mut f32,
    count: usize,
    done: ReplyFlag,
}

// SAFETY: The submitting thread blocks on `done` until the dispatcher finishes reading
// `inputs_ptr` and writing `outputs_ptr`, guaranteeing exclusive lifetime validity.
unsafe impl Send for TtRequest {}

struct DispatchQueue {
    slots: [VecDeque<TtRequest>; 2],
    boards: [usize; 2],
    waiting_games: usize,
    shutdown: bool,
}

#[derive(Default)]
struct TtTelemetry {
    calls: AtomicU64,
    boards: AtomicU64,
    exec_ns: AtomicU64,
}

struct DynamicTtHub {
    max_batch: usize,
    active_games: Arc<AtomicUsize>,
    queue: Arc<(Mutex<DispatchQueue>, Condvar)>,
    telemetry: Arc<TtTelemetry>,
    dispatcher: Option<std::thread::JoinHandle<()>>,
}

impl DynamicTtHub {
    fn start(proc: TtProcess, active_games: Arc<AtomicUsize>, linger_us: u64) -> Self {
        let max_batch = proc.max_batch;
        let queue = Arc::new((
            Mutex::new(DispatchQueue {
                slots: [VecDeque::new(), VecDeque::new()],
                boards: [0, 0],
                waiting_games: 0,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let telemetry = Arc::new(TtTelemetry::default());
        let q_clone = Arc::clone(&queue);
        let active_clone = Arc::clone(&active_games);
        let tel_clone = Arc::clone(&telemetry);

        let dispatcher = std::thread::spawn(move || {
            dispatcher_loop(proc, &q_clone, &active_clone, &tel_clone, linger_us);
        });
        Self {
            max_batch,
            active_games,
            queue,
            telemetry,
            dispatcher: Some(dispatcher),
        }
    }

    fn slot_evaluator(&self, slot: usize, fallback: Arc<Network>) -> Arc<dyn Evaluator> {
        Arc::new(TtSlotEvaluator {
            slot,
            max_batch: self.max_batch,
            active_games: Arc::clone(&self.active_games),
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
            let mut q = lock.lock().expect("dispatch queue not poisoned");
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

fn dispatcher_loop(
    mut proc: TtProcess,
    queue: &Arc<(Mutex<DispatchQueue>, Condvar)>,
    active_games: &Arc<AtomicUsize>,
    telemetry: &Arc<TtTelemetry>,
    linger_us: u64,
) {
    let max_batch = proc.max_batch;
    let linger = Duration::from_micros(linger_us);
    let mut picked: Vec<TtRequest> = Vec::with_capacity(max_batch);

    loop {
        picked.clear();
        let (slot, total_boards) = {
            let (lock, cv) = &**queue;
            let mut q = lock.lock().expect("dispatch queue not poisoned");
            while q.boards[0] == 0 && q.boards[1] == 0 && !q.shutdown {
                q = cv.wait(q).expect("dispatch queue not poisoned");
            }
            if q.boards[0] == 0 && q.boards[1] == 0 && q.shutdown {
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
                    let (guard, timeout) = cv
                        .wait_timeout(q, rem)
                        .expect("dispatch queue not poisoned");
                    q = guard;
                    if timeout.timed_out() {
                        break;
                    }
                }
            }

            let chosen_slot = usize::from(q.boards[1] > q.boards[0]);
            let mut acc = 0_usize;
            while let Some(front) = q.slots[chosen_slot].front() {
                if acc > 0 && acc + front.count > max_batch {
                    break;
                }
                let req = q.slots[chosen_slot].pop_front().expect("checked non-empty");
                q.boards[chosen_slot] -= req.count;
                q.waiting_games = q.waiting_games.saturating_sub(1);
                acc += req.count;
                picked.push(req);
                if acc >= max_batch {
                    break;
                }
            }
            (chosen_slot, acc)
        };

        let t0 = Instant::now();
        {
            let shm_in = proc.input_slice_mut();
            let mut offset = 0_usize;
            for req in &picked {
                let len = req.count * BOARD_INPUTS;
                // SAFETY: caller blocks on `req.done` until notified below.
                let src = unsafe { std::slice::from_raw_parts(req.inputs_ptr, len) };
                shm_in[offset..offset + len].copy_from_slice(src);
                offset += len;
            }
        }
        let outputs = proc
            .infer(slot, total_boards)
            .expect("TT inference worker remains alive during arena");
        let exec_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        telemetry.calls.fetch_add(1, Ordering::Relaxed);
        telemetry
            .boards
            .fetch_add(total_boards as u64, Ordering::Relaxed);
        telemetry.exec_ns.fetch_add(exec_ns, Ordering::Relaxed);

        let mut offset = 0_usize;
        for req in picked.drain(..) {
            let len = req.count * BOARD_OUTPUTS;
            // SAFETY: caller blocks on `req.done` until notified below, and owns `outputs_ptr`.
            let dst = unsafe { std::slice::from_raw_parts_mut(req.outputs_ptr, len) };
            dst.copy_from_slice(&outputs[offset..offset + len]);
            offset += len;
            let (rlock, rcv) = &*req.done;
            *rlock.lock().expect("reply lock not poisoned") = true;
            rcv.notify_one();
        }
    }
}

struct TtSlotEvaluator {
    slot: usize,
    max_batch: usize,
    active_games: Arc<AtomicUsize>,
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
        let mut out = vec![0.0_f32; count * BOARD_OUTPUTS];
        let mut out_offset = 0_usize;
        for chunk in inputs.chunks(self.max_batch * BOARD_INPUTS) {
            let chunk_boards = chunk.len() / BOARD_INPUTS;
            let out_len = chunk_boards * BOARD_OUTPUTS;
            let done: ReplyFlag = Arc::new((Mutex::new(false), Condvar::new()));
            {
                let (lock, cv) = &*self.queue;
                let mut q = lock.lock().expect("dispatch queue not poisoned");
                q.boards[self.slot] += chunk_boards;
                q.waiting_games += 1;
                q.slots[self.slot].push_back(TtRequest {
                    inputs_ptr: chunk.as_ptr(),
                    outputs_ptr: out[out_offset..out_offset + out_len].as_mut_ptr(),
                    count: chunk_boards,
                    done: Arc::clone(&done),
                });
                let active = self.active_games.load(Ordering::Relaxed).max(1);
                let _ = active;
                cv.notify_one();
            }
            let (rlock, rcv) = &*done;
            let mut finished = rlock.lock().expect("reply lock not poisoned");
            while !*finished {
                finished = rcv.wait(finished).expect("reply lock not poisoned");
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
            let view = game.view(seat, false);
            if let Some(attack) = bot.decide_timed(&view) {
                game.push_attack(seat, attack, i64::from(game.turn()));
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
