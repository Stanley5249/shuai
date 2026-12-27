//! High-throughput paired development arena for comparing two Shuai checkpoints or policies.
//!
//! ```text
//! cargo run --release --example arena -- networks/a.safetensors networks/b.safetensors [games]
//! ```
//!
//! Use `raw:`, `planned:`, `latent:`, `search:`, `hybrid:`, or unprefixed (standard) before either weight path.
//! Styles of the strategy use brackets too: `standard[patience=2,watch=12]:path`.
//! The latent search takes `latent[sims=64,width=16,depth=16,scale=0.1,replies=likely]:path`.
//! Search options use bracket syntax: `search[sims=64,batch=16,cpuct=1.35,static=0.25]:path`.
//!
//! Optional flags:
//! - `--threads N`       Worker thread budget (defaults to all available CPU cores).
//! - `--seed N`          Starting map pair seed (default: `0`).
//! - `--no-replays`      Skip writing `.gior` replay files.
//! - `--replays FOLDER` Write the replay of every game into a folder.
//! - `--results FILE`   Write one CSV row per game, from the first model's perspective.
//! - `--reference`       Use stock [`Network`] evaluator instead of the pre-packed AVX2 backend.
//! - `--verify-kernel`   Verify max output difference of the fast CPU backend against [`Network`].

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::error::Error;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Instant, SystemTime};

use shuai_net::{
    Evaluator, INPUTS, LatentConfig, Network, OUTPUTS, Replies, SearchConfig, Shape, Shuai, Style,
    TOKENS,
};
use shuai_sim::prelude::*;

const LAB: &str = "http://127.0.0.1:8080";
const MAX_TURNS: u32 = 2000;
const LISTED: usize = 10;
const FAST_TOKEN_SIDE: usize = 8;
const EPSILON: f32 = 1e-6;
const KC: usize = 256;

type BotBuilder = fn(Arc<Network>) -> Shuai;

#[derive(Debug, Clone)]
struct Cli {
    first: String,
    second: String,
    games: u64,
    seed_offset: u64,
    threads: usize,
    no_replays: bool,
    replays: Option<PathBuf>,
    results: Option<PathBuf>,
    reference: bool,
    verify_kernel: bool,
}

fn parse_cli() -> Result<Cli, Box<dyn Error>> {
    let mut positional: Vec<String> = Vec::new();
    let mut seed_offset = 0_u64;
    let mut threads = std::thread::available_parallelism()?.get();
    let mut no_replays = false;
    let mut replays = None;
    let mut results = None;
    let mut reference = false;
    let mut verify_kernel = false;

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--threads" => {
                threads = it
                    .next()
                    .ok_or("missing value for --threads")?
                    .parse::<usize>()?
                    .max(1);
            }
            "--seed" => {
                seed_offset = it.next().ok_or("missing value for --seed")?.parse()?;
            }
            "--no-replays" => no_replays = true,
            "--replays" => replays = Some(PathBuf::from(it.next().ok_or("missing folder")?)),
            "--results" => results = Some(PathBuf::from(it.next().ok_or("missing results path")?)),
            "--reference" => reference = true,
            "--verify-kernel" => verify_kernel = true,
            "-h" | "--help" => {
                eprintln!(
                    "usage: arena <first> <second> [games] [--threads N] [--seed N] [--no-replays] [--results FILE] [--reference] [--verify-kernel]"
                );
                std::process::exit(0);
            }
            _ if arg.starts_with('-') => return Err(format!("unknown flag: {arg}").into()),
            _ => positional.push(arg),
        }
    }
    let [first, second, rest @ ..] = positional.as_slice() else {
        return Err("pass two weight files: cargo run --release --example arena -- <first> <second> [games]".into());
    };
    let games: u64 = rest.first().map_or(Ok(200), |s| s.parse())?;
    Ok(Cli {
        first: first.clone(),
        second: second.clone(),
        games,
        seed_offset,
        threads,
        no_replays,
        replays,
        results,
        reference,
        verify_kernel,
    })
}

#[derive(Debug, Default, Clone)]
struct SideStats {
    land_at_50_sum: u64,
    army_at_50_sum: u64,
    at_50_count: u64,
    army_at_300_sum: u64,
    cities_at_300_sum: u64,
    max_stack_ratio_300_sum: f64,
    at_300_count: u64,
    lat_us: Vec<u32>,
}

impl SideStats {
    fn merge(&mut self, other: &Self) {
        self.land_at_50_sum += other.land_at_50_sum;
        self.army_at_50_sum += other.army_at_50_sum;
        self.at_50_count += other.at_50_count;
        self.army_at_300_sum += other.army_at_300_sum;
        self.cities_at_300_sum += other.cities_at_300_sum;
        self.max_stack_ratio_300_sum += other.max_stack_ratio_300_sum;
        self.at_300_count += other.at_300_count;
        self.lat_us.extend_from_slice(&other.lat_us);
    }
}

struct Outcome {
    number: u64,
    /// Which of the two checkpoints won, or `None` for a game without a winner in time.
    winner: Option<usize>,
    turns: u32,
    replay: Option<Replay>,
    stats: [SideStats; 2],
}

struct Entry {
    path: String,
    network: Arc<Network>,
    build: BotBuilder,
    config: SearchConfig,
    latent: LatentConfig,
    style: Style,
}

// ============================================================================
// Persistent Adaptive Fork-Join Pool (eliminates tail & low-game idle cores)
// ============================================================================

struct Completion {
    remaining: AtomicUsize,
    notified: std::sync::atomic::AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

impl Completion {
    fn new(count: usize) -> Self {
        Self {
            remaining: AtomicUsize::new(count),
            notified: std::sync::atomic::AtomicBool::new(count == 0),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            panic: Mutex::new(None),
        }
    }

    fn record_panic(&self, payload: Box<dyn std::any::Any + Send>) {
        let mut slot = self
            .panic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(payload);
        }
    }

    fn take_panic(&self) -> Option<Box<dyn std::any::Any + Send>> {
        self.panic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }

    fn finish_one(&self) {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            {
                let _guard = self.lock.lock().expect("completion lock not poisoned");
                self.cv.notify_one();
            }
            // Final access to `self`; `wait()` never returns before observing `true`.
            self.notified.store(true, Ordering::Release);
        }
    }

    fn wait(&self) {
        for _ in 0..4_000 {
            if self.notified.load(Ordering::Acquire) {
                return;
            }
            std::hint::spin_loop();
        }
        {
            let mut guard = self.lock.lock().expect("completion lock not poisoned");
            while self.remaining.load(Ordering::Acquire) > 0 {
                guard = self.cv.wait(guard).expect("completion lock not poisoned");
            }
        }
        while !self.notified.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
    }
}

struct WaitOnDrop<'a>(&'a Completion);

impl Drop for WaitOnDrop<'_> {
    fn drop(&mut self) {
        self.0.wait();
    }
}

struct FinishOnDrop(*const Completion);

impl Drop for FinishOnDrop {
    fn drop(&mut self) {
        // SAFETY: caller's `WaitOnDrop` keeps `*self.0` alive until `finish_one()` completes.
        unsafe { (*self.0).finish_one() };
    }
}

struct RawTask {
    func: unsafe fn(usize, usize),
    ctx: usize,
    chunk: usize,
    done: *const Completion,
}

// SAFETY: `RawTask` is only waited on synchronously inside `ForkPool::parallel_for` before
// any referenced stack data goes out of scope.
unsafe impl Send for RawTask {}

struct ForkQueue {
    tasks: VecDeque<RawTask>,
    shutdown: bool,
}

struct ForkPool {
    total_threads: usize,
    active_games: Arc<AtomicUsize>,
    queue: Arc<(Mutex<ForkQueue>, Condvar)>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl std::fmt::Debug for ForkPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForkPool")
            .field("total_threads", &self.total_threads)
            .finish_non_exhaustive()
    }
}

impl ForkPool {
    fn start(total_threads: usize, active_games: Arc<AtomicUsize>) -> Arc<Self> {
        let queue = Arc::new((
            Mutex::new(ForkQueue {
                tasks: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let helper_count = total_threads.saturating_sub(1);
        let mut workers = Vec::with_capacity(helper_count);
        for _ in 0..helper_count {
            let queue = Arc::clone(&queue);
            workers.push(std::thread::spawn(move || {
                loop {
                    let task = {
                        let (lock, cv) = &*queue;
                        let mut q = lock.lock().expect("fork queue not poisoned");
                        while q.tasks.is_empty() && !q.shutdown {
                            q = cv.wait(q).expect("fork queue not poisoned");
                        }
                        if q.tasks.is_empty() && q.shutdown {
                            return;
                        }
                        q.tasks.pop_front()
                    };
                    if let Some(task) = task {
                        // Ensure `finish_one` always executes and worker survives task panics.
                        let _finish = FinishOnDrop(task.done);
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            // SAFETY: caller's `WaitOnDrop` blocks on `done` until all chunks end.
                            unsafe { (task.func)(task.ctx, task.chunk) };
                        }));
                        if let Err(payload) = res {
                            // SAFETY: `task.done` remains live until `_finish` drops below.
                            unsafe { (*task.done).record_panic(payload) };
                        }
                    }
                }
            }));
        }
        Arc::new(Self {
            total_threads,
            active_games,
            queue,
            workers,
        })
    }

    fn desired_split(&self, max_chunks: usize) -> usize {
        if self.total_threads <= 1 || max_chunks <= 1 {
            return 1;
        }
        let active = self.active_games.load(Ordering::Relaxed).max(1);
        (self.total_threads / active).clamp(1, max_chunks)
    }

    /// Runs `f(chunk_idx, split)` for `chunk_idx in 0..split` in parallel across idle helpers.
    fn parallel_chunks<F>(&self, split: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        struct Ctx<'a, F> {
            f: &'a F,
            split: usize,
        }
        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx_ptr: usize, chunk: usize) {
            // SAFETY: `ctx_ptr` points to live `Ctx` on caller's stack until `done.wait()`.
            let ctx = unsafe { &*(ctx_ptr as *const Ctx<'_, F>) };
            (ctx.f)(chunk, ctx.split);
        }

        if split <= 1 {
            f(0, 1);
            return;
        }

        let ctx = Ctx { f: &f, split };
        let ctx_addr = (&raw const ctx) as usize;
        let done = Completion::new(split - 1);
        let done_ptr = &raw const done;
        {
            let (lock, cv) = &*self.queue;
            let mut q = lock.lock().expect("fork queue not poisoned");
            for chunk in 1..split {
                q.tasks.push_back(RawTask {
                    func: trampoline::<F>,
                    ctx: ctx_addr,
                    chunk,
                    done: done_ptr,
                });
            }
            if split == 2 {
                cv.notify_one();
            } else {
                cv.notify_all();
            }
        }
        // Always wait for all helpers before unwinding `ctx` and `done` off the stack.
        let wait_guard = WaitOnDrop(&done);
        f(0, split);
        drop(wait_guard);
        if let Some(payload) = done.take_panic() {
            std::panic::resume_unwind(payload);
        }
    }
}

impl Drop for ForkPool {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.queue;
            let mut q = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.shutdown = true;
            cv.notify_all();
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

// ============================================================================
// Pre-packed FP32 AVX2+FMA CPU Evaluator (exact FP32 math, zero per-call alloc)
// ============================================================================

#[repr(align(32))]
#[derive(Clone, Copy)]
struct F32x8([f32; 8]);

impl std::fmt::Debug for F32x8 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("F32x8").field(&self.0).finish()
    }
}

#[derive(Debug)]
struct PackedMatrix {
    rows: usize,
    cols: usize,
    n_panels: usize,
    /// Packed as `[panel][k][2 x F32x8]`, 32-byte aligned, so each panel is contiguous in memory.
    data: Vec<F32x8>,
}

impl PackedMatrix {
    fn pack(weights: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(weights.len(), rows * cols);
        let n_panels = cols.div_ceil(16);
        let mut data = vec![F32x8([0.0; 8]); n_panels * rows * 2];
        let mut dst_vec = 0_usize;
        for panel in 0..n_panels {
            let col_base = panel * 16;
            for k in 0..rows {
                let row_base = k * cols;
                let mut v0 = [0.0_f32; 8];
                let mut v1 = [0.0_f32; 8];
                for lane in 0..8 {
                    let c0 = col_base + lane;
                    if c0 < cols {
                        v0[lane] = weights[row_base + c0];
                    }
                    let c1 = col_base + 8 + lane;
                    if c1 < cols {
                        v1[lane] = weights[row_base + c1];
                    }
                }
                data[dst_vec] = F32x8(v0);
                data[dst_vec + 1] = F32x8(v1);
                dst_vec += 2;
            }
        }
        Self {
            rows,
            cols,
            n_panels,
            data,
        }
    }

    fn as_f32_ptr(&self) -> *const f32 {
        self.data.as_ptr().cast::<f32>()
    }
}

#[derive(Debug)]
struct LayerWeights {
    attend: PackedMatrix,
    join: PackedMatrix,
    widen: PackedMatrix,
    narrow: PackedMatrix,
}

#[derive(Debug)]
struct FastCpuEvaluator {
    fallback: Arc<Network>,
    shape: Shape,
    embed: PackedMatrix,
    place: Vec<f32>,
    layers: Vec<LayerWeights>,
    answer: PackedMatrix,
    use_avx2: bool,
    pool: Option<Arc<ForkPool>>,
}

#[derive(Default)]
struct ForwardScratch {
    x: Vec<f32>,
    norm: Vec<f32>,
    mixed: Vec<f32>,
    attended: Vec<f32>,
    wide: Vec<f32>,
}

#[derive(Default)]
struct HeadScratch {
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    scores: Vec<f32>,
}

thread_local! {
    static CPU_SCRATCH: RefCell<ForwardScratch> = RefCell::new(ForwardScratch::default());
    static HEAD_SCRATCH: RefCell<HeadScratch> = RefCell::new(HeadScratch::default());
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Epilogue {
    Overwrite,
    AddInPlace,
    Relu,
}

/// Wrapper allowing disjoint-range parallel writes to a slice from `ForkPool::parallel_chunks`.
#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f32);

impl SyncMutPtr {
    fn ptr(self) -> *mut f32 {
        self.0
    }
}

// SAFETY: Every parallel helper writes strictly to its own non-overlapping column/row range.
unsafe impl Send for SyncMutPtr {}
// SAFETY: Every parallel helper writes strictly to its own non-overlapping column/row range.
unsafe impl Sync for SyncMutPtr {}

impl FastCpuEvaluator {
    fn new(network: Arc<Network>, pool: Option<Arc<ForkPool>>) -> Self {
        let shape = network.shape();
        let weights = network.weights();
        let matrices = shape.matrices();
        let mut cursor = 0_usize;
        let mut next_slice = |rows: usize, cols: usize| -> &[f32] {
            let start = cursor;
            cursor += rows * cols;
            &weights[start..cursor]
        };

        let (_, emb_r, emb_c) = &matrices[0];
        let embed = PackedMatrix::pack(next_slice(*emb_r, *emb_c), *emb_r, *emb_c);
        let (_, pl_r, pl_c) = &matrices[1];
        let place = next_slice(*pl_r, *pl_c).to_vec();

        let mut layers = Vec::with_capacity(shape.layers);
        let mut mat_idx = 2;
        for _ in 0..shape.layers {
            let (_, r0, c0) = &matrices[mat_idx];
            let attend = PackedMatrix::pack(next_slice(*r0, *c0), *r0, *c0);
            let (_, r1, c1) = &matrices[mat_idx + 1];
            let join = PackedMatrix::pack(next_slice(*r1, *c1), *r1, *c1);
            let (_, r2, c2) = &matrices[mat_idx + 2];
            let widen = PackedMatrix::pack(next_slice(*r2, *c2), *r2, *c2);
            let (_, r3, c3) = &matrices[mat_idx + 3];
            let narrow = PackedMatrix::pack(next_slice(*r3, *c3), *r3, *c3);
            layers.push(LayerWeights {
                attend,
                join,
                widen,
                narrow,
            });
            mat_idx += 4;
        }
        let (_, ans_r, ans_c) = &matrices[mat_idx];
        let answer = PackedMatrix::pack(next_slice(*ans_r, *ans_c), *ans_r, *ans_c);

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && INPUTS > 0
            && OUTPUTS.is_multiple_of(16)
            && shape.width > 0
            && shape.hidden > 0
            && shape.heads > 0
            && shape.width.is_multiple_of(16)
            && shape.hidden.is_multiple_of(16)
            && shape.width.is_multiple_of(shape.heads)
            && (shape.width / shape.heads).is_multiple_of(8);
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        Self {
            fallback: network,
            shape,
            embed,
            place,
            layers,
            answer,
            use_avx2,
            pool,
        }
    }

    fn forward_fast_batch(&self, inputs: &[f32], count: usize) -> Vec<f32> {
        assert_eq!(inputs.len(), count * TOKENS * INPUTS);
        if count == 0 {
            return Vec::new();
        }
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // When evaluating multiple boards (e.g. PUCT batch=8..16) and idle cores are
            // available, split across boards in ONE fork-join barrier instead of 38 per-layer
            // barriers, keeping each worker's scratch 100% cache-local.
            if count >= 2
                && let Some(pool) = &self.pool
            {
                let sp = pool.desired_split(count);
                if sp > 1 {
                    let board_in = TOKENS * INPUTS;
                    let board_out = TOKENS * OUTPUTS;
                    let mut out = vec![0.0_f32; count * board_out];
                    let out_ptr = SyncMutPtr(out.as_mut_ptr());
                    let next_board = AtomicUsize::new(0);
                    pool.parallel_chunks(sp, |_, _| {
                        loop {
                            let b = next_board.fetch_add(1, Ordering::Relaxed);
                            if b >= count {
                                break;
                            }
                            let sub_in = &inputs[b * board_in..(b + 1) * board_in];
                            // SAFETY: `self.use_avx2` verified runtime `avx2` + `fma` CPU features,
                            // and each unique `b` writes a disjoint board slice of `out`.
                            unsafe {
                                let sub_out = std::slice::from_raw_parts_mut(
                                    out_ptr.ptr().add(b * board_out),
                                    board_out,
                                );
                                self.forward_avx2_batch_into(sub_in, 1, sub_out, 1);
                            }
                        }
                    });
                    return out;
                }
            }
            let split_cap = self.pool.as_ref().map_or(1, |p| p.desired_split(8));
            let mut out = vec![0.0_f32; count * TOKENS * OUTPUTS];
            // SAFETY: `self.use_avx2` verified runtime `avx2` + `fma` CPU features.
            unsafe {
                self.forward_avx2_batch_into(inputs, count, &mut out, split_cap);
            }
            return out;
        }
        self.fallback.forward_batch(inputs, count)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates zero-alloc forward pass with optional intra-board parallel splits"
    )]
    unsafe fn forward_avx2_batch_into(
        &self,
        inputs: &[f32],
        count: usize,
        dst_out: &mut [f32],
        split_cap: usize,
    ) {
        let tokens = TOKENS;
        let total_rows = count * tokens;
        let width = self.shape.width;
        let hidden = self.shape.hidden;
        let heads = self.shape.heads;

        CPU_SCRATCH.with_borrow_mut(|s| {
            ensure_len(&mut s.x, total_rows * width);
            ensure_len(&mut s.norm, total_rows * width);
            ensure_len(&mut s.mixed, total_rows * 3 * width);
            ensure_len(&mut s.attended, total_rows * width);
            ensure_len(&mut s.wide, total_rows * hidden);

            let run_gemm =
                |left: &[f32], right: &PackedMatrix, out: &mut [f32], epilogue: Epilogue| {
                    let sp = split_cap.min(right.n_panels);
                    if sp > 1
                        && let Some(pool) = &self.pool
                    {
                        let out_ptr = SyncMutPtr(out.as_mut_ptr());
                        let out_len = out.len();
                        let next_panel = AtomicUsize::new(0);
                        let step = if right.n_panels >= 32 { 2 } else { 1 };
                        pool.parallel_chunks(sp, |_, _| {
                            loop {
                                let p0 = next_panel.fetch_add(step, Ordering::Relaxed);
                                if p0 >= right.n_panels {
                                    break;
                                }
                                let p1 = (p0 + step).min(right.n_panels);
                                // SAFETY: disjoint panel ranges `[p0..p1)` write disjoint columns.
                                unsafe {
                                    gemm_packed_avx2_panels(
                                        left,
                                        right,
                                        out_ptr.ptr(),
                                        out_len,
                                        total_rows,
                                        p0,
                                        p1,
                                        epilogue,
                                    );
                                }
                            }
                        });
                    } else {
                        // SAFETY: single-threaded full panel range.
                        unsafe {
                            gemm_packed_avx2_panels(
                                left,
                                right,
                                out.as_mut_ptr(),
                                out.len(),
                                total_rows,
                                0,
                                right.n_panels,
                                epilogue,
                            );
                        }
                    }
                };

            let run_norm = |src: &[f32], dst: &mut [f32]| {
                let sp = split_cap.min(total_rows / 16).max(1);
                if sp > 1
                    && let Some(pool) = &self.pool
                {
                    let dst_ptr = SyncMutPtr(dst.as_mut_ptr());
                    pool.parallel_chunks(sp, |chunk, chunks| {
                        let r0 = chunk * total_rows / chunks;
                        let r1 = (chunk + 1) * total_rows / chunks;
                        if r0 < r1 {
                            // SAFETY: disjoint row ranges `[r0..r1)`.
                            unsafe {
                                rmsnorm_avx2_range(src, dst_ptr.ptr(), r0, r1, width);
                            }
                        }
                    });
                } else {
                    // SAFETY: full row range on caller thread.
                    unsafe {
                        rmsnorm_avx2_range(src, dst.as_mut_ptr(), 0, total_rows, width);
                    }
                }
            };

            let run_attend = |mixed: &[f32], attended: &mut [f32]| {
                let total_tasks = count * heads;
                let sp = split_cap.min(total_tasks);
                if sp > 1
                    && let Some(pool) = &self.pool
                {
                    let att_ptr = SyncMutPtr(attended.as_mut_ptr());
                    pool.parallel_chunks(sp, |chunk, chunks| {
                        let t0 = chunk * total_tasks / chunks;
                        let t1 = (chunk + 1) * total_tasks / chunks;
                        if t0 < t1 {
                            // SAFETY: disjoint `(board, head)` pairs write disjoint output columns.
                            unsafe {
                                attend_batch_avx2_tasks(
                                    mixed,
                                    att_ptr.ptr(),
                                    tokens,
                                    width,
                                    heads,
                                    t0,
                                    t1,
                                );
                            }
                        }
                    });
                } else {
                    // SAFETY: full range on caller thread.
                    unsafe {
                        attend_batch_avx2_tasks(
                            mixed,
                            attended.as_mut_ptr(),
                            tokens,
                            width,
                            heads,
                            0,
                            total_tasks,
                        );
                    }
                }
            };

            run_gemm(
                inputs,
                &self.embed,
                &mut s.x[..total_rows * width],
                Epilogue::Overwrite,
            );
            // SAFETY: dimensions match `count * place.len()`.
            unsafe {
                add_place_avx2(&mut s.x[..total_rows * width], &self.place, count);
            }

            for layer in &self.layers {
                run_norm(
                    &s.x[..total_rows * width],
                    &mut s.norm[..total_rows * width],
                );
                run_gemm(
                    &s.norm[..total_rows * width],
                    &layer.attend,
                    &mut s.mixed[..total_rows * 3 * width],
                    Epilogue::Overwrite,
                );
                run_attend(
                    &s.mixed[..total_rows * 3 * width],
                    &mut s.attended[..total_rows * width],
                );
                run_gemm(
                    &s.attended[..total_rows * width],
                    &layer.join,
                    &mut s.x[..total_rows * width],
                    Epilogue::AddInPlace,
                );
                run_norm(
                    &s.x[..total_rows * width],
                    &mut s.norm[..total_rows * width],
                );
                run_gemm(
                    &s.norm[..total_rows * width],
                    &layer.widen,
                    &mut s.wide[..total_rows * hidden],
                    Epilogue::Relu,
                );
                run_gemm(
                    &s.wide[..total_rows * hidden],
                    &layer.narrow,
                    &mut s.x[..total_rows * width],
                    Epilogue::AddInPlace,
                );
            }

            run_norm(
                &s.x[..total_rows * width],
                &mut s.norm[..total_rows * width],
            );
            run_gemm(
                &s.norm[..total_rows * width],
                &self.answer,
                dst_out,
                Epilogue::Overwrite,
            );
        });
    }
}

impl Evaluator for FastCpuEvaluator {
    fn forward(&self, inputs: &[f32]) -> Vec<f32> {
        self.forward_fast_batch(inputs, 1)
    }

    fn forward_batch(&self, inputs: &[f32], count: usize) -> Vec<f32> {
        self.forward_fast_batch(inputs, count)
    }

    fn forward_grid_batch(
        &self,
        inputs: &[f32],
        count: usize,
        token_rows: usize,
        token_cols: usize,
    ) -> Vec<f32> {
        if token_rows == FAST_TOKEN_SIDE && token_cols == FAST_TOKEN_SIDE {
            return self.forward_fast_batch(inputs, count);
        }
        self.fallback
            .forward_grid_batch(inputs, count, token_rows, token_cols)
    }
}

fn ensure_len(buf: &mut Vec<f32>, len: usize) {
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_place_avx2(x: &mut [f32], place: &[f32], count: usize) {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_loadu_ps, _mm256_storeu_ps};
    let board_len = place.len();
    assert_eq!(x.len(), count * board_len);
    for b in 0..count {
        let dst = &mut x[b * board_len..(b + 1) * board_len];
        let mut i = 0;
        while i + 8 <= board_len {
            // SAFETY: `i + 8 <= board_len`.
            unsafe {
                let xv = _mm256_loadu_ps(dst.as_ptr().add(i));
                let pv = _mm256_loadu_ps(place.as_ptr().add(i));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_add_ps(xv, pv));
            }
            i += 8;
        }
        while i < board_len {
            dst[i] += place[i];
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[expect(clippy::cast_precision_loss, reason = "width is small")]
unsafe fn rmsnorm_avx2_range(
    src: &[f32],
    dst_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
    width: usize,
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_storeu_ps,
    };
    assert!(row_end * width <= src.len());
    let inv_width = 1.0 / width as f32;
    for row in row_start..row_end {
        let base = row * width;
        let sp = unsafe { src.as_ptr().add(base) };
        let dp = unsafe { dst_ptr.add(base) };
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= width {
            unsafe {
                let v0 = _mm256_loadu_ps(sp.add(i));
                let v1 = _mm256_loadu_ps(sp.add(i + 8));
                s0 = _mm256_fmadd_ps(v0, v0, s0);
                s1 = _mm256_fmadd_ps(v1, v1, s1);
            }
            i += 16;
        }
        let sum_vec = _mm256_add_ps(s0, s1);
        let mut tmp = [0.0_f32; 8];
        unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), sum_vec) };
        let mut sum_sq: f32 = tmp.iter().sum();
        while i < width {
            let v = unsafe { *sp.add(i) };
            sum_sq += v * v;
            i += 1;
        }
        let scale = 1.0 / (sum_sq * inv_width + EPSILON).sqrt();
        let sv = _mm256_set1_ps(scale);
        let mut j = 0;
        while j + 16 <= width {
            unsafe {
                let v0 = _mm256_loadu_ps(sp.add(j));
                let v1 = _mm256_loadu_ps(sp.add(j + 8));
                _mm256_storeu_ps(dp.add(j), _mm256_mul_ps(v0, sv));
                _mm256_storeu_ps(dp.add(j + 8), _mm256_mul_ps(v1, sv));
            }
            j += 16;
        }
        while j < width {
            unsafe { *dp.add(j) = *sp.add(j) * scale };
            j += 1;
        }
    }
}

/// Cache-blocked FP32 `C = A * B_packed` over panel range `[panel_start..panel_end)` using
/// a 6x16 AVX2+FMA register-blocked microkernel. Computes full K per panel so `C` is written once.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "register-blocked 6x16 AVX2+FMA microkernel kept flat to avoid register spills"
)]
unsafe fn gemm_packed_avx2_panels(
    left: &[f32],
    right: &PackedMatrix,
    c_ptr: *mut f32,
    c_len: usize,
    rows: usize,
    panel_start: usize,
    panel_end: usize,
    epilogue: Epilogue,
) {
    use std::arch::x86_64::{
        _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_load_ps, _mm256_loadu_ps, _mm256_max_ps,
        _mm256_setzero_ps, _mm256_storeu_ps,
    };

    let k_total = right.rows;
    let n_total = right.cols;
    assert_eq!(left.len(), rows * k_total);
    assert_eq!(c_len, rows * n_total);
    assert!(n_total.is_multiple_of(16));
    assert!(panel_end <= right.n_panels);

    let a_ptr = left.as_ptr();
    let b_base = right.as_f32_ptr();
    let zero = _mm256_setzero_ps();

    for panel in panel_start..panel_end {
        let col = panel * 16;
        let bp_col = unsafe { b_base.add(panel * k_total * 16) };

        let mut k0 = 0_usize;
        while k0 < k_total {
            let k_len = (k_total - k0).min(KC);
            let first_k = k0 == 0;
            let last_k = k0 + k_len == k_total;
            let accumulate = !first_k || epilogue == Epilogue::AddInPlace;
            let apply_relu = last_k && epilogue == Epilogue::Relu;
            let bp_panel = unsafe { bp_col.add(k0 * 16) };

            let mut row = 0_usize;
            while row + 6 <= rows {
                let mut c00;
                let mut c01;
                let mut c10;
                let mut c11;
                let mut c20;
                let mut c21;
                let mut c30;
                let mut c31;
                let mut c40;
                let mut c41;
                let mut c50;
                let mut c51;
                if accumulate {
                    unsafe {
                        c00 = _mm256_loadu_ps(c_ptr.add(row * n_total + col));
                        c01 = _mm256_loadu_ps(c_ptr.add(row * n_total + col + 8));
                        c10 = _mm256_loadu_ps(c_ptr.add((row + 1) * n_total + col));
                        c11 = _mm256_loadu_ps(c_ptr.add((row + 1) * n_total + col + 8));
                        c20 = _mm256_loadu_ps(c_ptr.add((row + 2) * n_total + col));
                        c21 = _mm256_loadu_ps(c_ptr.add((row + 2) * n_total + col + 8));
                        c30 = _mm256_loadu_ps(c_ptr.add((row + 3) * n_total + col));
                        c31 = _mm256_loadu_ps(c_ptr.add((row + 3) * n_total + col + 8));
                        c40 = _mm256_loadu_ps(c_ptr.add((row + 4) * n_total + col));
                        c41 = _mm256_loadu_ps(c_ptr.add((row + 4) * n_total + col + 8));
                        c50 = _mm256_loadu_ps(c_ptr.add((row + 5) * n_total + col));
                        c51 = _mm256_loadu_ps(c_ptr.add((row + 5) * n_total + col + 8));
                    }
                } else {
                    c00 = zero;
                    c01 = zero;
                    c10 = zero;
                    c11 = zero;
                    c20 = zero;
                    c21 = zero;
                    c30 = zero;
                    c31 = zero;
                    c40 = zero;
                    c41 = zero;
                    c50 = zero;
                    c51 = zero;
                }

                let a0 = unsafe { a_ptr.add(row * k_total + k0) };
                let a1 = unsafe { a_ptr.add((row + 1) * k_total + k0) };
                let a2 = unsafe { a_ptr.add((row + 2) * k_total + k0) };
                let a3 = unsafe { a_ptr.add((row + 3) * k_total + k0) };
                let a4 = unsafe { a_ptr.add((row + 4) * k_total + k0) };
                let a5 = unsafe { a_ptr.add((row + 5) * k_total + k0) };
                let mut bp = bp_panel;

                for dk in 0..k_len {
                    unsafe {
                        let b0 = _mm256_load_ps(bp);
                        let b1 = _mm256_load_ps(bp.add(8));
                        bp = bp.add(16);

                        let av0 = _mm256_broadcast_ss(&*a0.add(dk));
                        c00 = _mm256_fmadd_ps(av0, b0, c00);
                        c01 = _mm256_fmadd_ps(av0, b1, c01);

                        let av1 = _mm256_broadcast_ss(&*a1.add(dk));
                        c10 = _mm256_fmadd_ps(av1, b0, c10);
                        c11 = _mm256_fmadd_ps(av1, b1, c11);

                        let av2 = _mm256_broadcast_ss(&*a2.add(dk));
                        c20 = _mm256_fmadd_ps(av2, b0, c20);
                        c21 = _mm256_fmadd_ps(av2, b1, c21);

                        let av3 = _mm256_broadcast_ss(&*a3.add(dk));
                        c30 = _mm256_fmadd_ps(av3, b0, c30);
                        c31 = _mm256_fmadd_ps(av3, b1, c31);

                        let av4 = _mm256_broadcast_ss(&*a4.add(dk));
                        c40 = _mm256_fmadd_ps(av4, b0, c40);
                        c41 = _mm256_fmadd_ps(av4, b1, c41);

                        let av5 = _mm256_broadcast_ss(&*a5.add(dk));
                        c50 = _mm256_fmadd_ps(av5, b0, c50);
                        c51 = _mm256_fmadd_ps(av5, b1, c51);
                    }
                }

                if apply_relu {
                    c00 = _mm256_max_ps(c00, zero);
                    c01 = _mm256_max_ps(c01, zero);
                    c10 = _mm256_max_ps(c10, zero);
                    c11 = _mm256_max_ps(c11, zero);
                    c20 = _mm256_max_ps(c20, zero);
                    c21 = _mm256_max_ps(c21, zero);
                    c30 = _mm256_max_ps(c30, zero);
                    c31 = _mm256_max_ps(c31, zero);
                    c40 = _mm256_max_ps(c40, zero);
                    c41 = _mm256_max_ps(c41, zero);
                    c50 = _mm256_max_ps(c50, zero);
                    c51 = _mm256_max_ps(c51, zero);
                }

                unsafe {
                    _mm256_storeu_ps(c_ptr.add(row * n_total + col), c00);
                    _mm256_storeu_ps(c_ptr.add(row * n_total + col + 8), c01);
                    _mm256_storeu_ps(c_ptr.add((row + 1) * n_total + col), c10);
                    _mm256_storeu_ps(c_ptr.add((row + 1) * n_total + col + 8), c11);
                    _mm256_storeu_ps(c_ptr.add((row + 2) * n_total + col), c20);
                    _mm256_storeu_ps(c_ptr.add((row + 2) * n_total + col + 8), c21);
                    _mm256_storeu_ps(c_ptr.add((row + 3) * n_total + col), c30);
                    _mm256_storeu_ps(c_ptr.add((row + 3) * n_total + col + 8), c31);
                    _mm256_storeu_ps(c_ptr.add((row + 4) * n_total + col), c40);
                    _mm256_storeu_ps(c_ptr.add((row + 4) * n_total + col + 8), c41);
                    _mm256_storeu_ps(c_ptr.add((row + 5) * n_total + col), c50);
                    _mm256_storeu_ps(c_ptr.add((row + 5) * n_total + col + 8), c51);
                }
                row += 6;
            }

            // Specialized 4x16 tail (handles 64 % 6 == 4 in ONE pass over B instead of 4).
            if row + 4 <= rows {
                let mut c00;
                let mut c01;
                let mut c10;
                let mut c11;
                let mut c20;
                let mut c21;
                let mut c30;
                let mut c31;
                if accumulate {
                    unsafe {
                        c00 = _mm256_loadu_ps(c_ptr.add(row * n_total + col));
                        c01 = _mm256_loadu_ps(c_ptr.add(row * n_total + col + 8));
                        c10 = _mm256_loadu_ps(c_ptr.add((row + 1) * n_total + col));
                        c11 = _mm256_loadu_ps(c_ptr.add((row + 1) * n_total + col + 8));
                        c20 = _mm256_loadu_ps(c_ptr.add((row + 2) * n_total + col));
                        c21 = _mm256_loadu_ps(c_ptr.add((row + 2) * n_total + col + 8));
                        c30 = _mm256_loadu_ps(c_ptr.add((row + 3) * n_total + col));
                        c31 = _mm256_loadu_ps(c_ptr.add((row + 3) * n_total + col + 8));
                    }
                } else {
                    c00 = zero;
                    c01 = zero;
                    c10 = zero;
                    c11 = zero;
                    c20 = zero;
                    c21 = zero;
                    c30 = zero;
                    c31 = zero;
                }
                let a0 = unsafe { a_ptr.add(row * k_total + k0) };
                let a1 = unsafe { a_ptr.add((row + 1) * k_total + k0) };
                let a2 = unsafe { a_ptr.add((row + 2) * k_total + k0) };
                let a3 = unsafe { a_ptr.add((row + 3) * k_total + k0) };
                let mut bp = bp_panel;
                for dk in 0..k_len {
                    unsafe {
                        let b0 = _mm256_load_ps(bp);
                        let b1 = _mm256_load_ps(bp.add(8));
                        bp = bp.add(16);

                        let av0 = _mm256_broadcast_ss(&*a0.add(dk));
                        c00 = _mm256_fmadd_ps(av0, b0, c00);
                        c01 = _mm256_fmadd_ps(av0, b1, c01);

                        let av1 = _mm256_broadcast_ss(&*a1.add(dk));
                        c10 = _mm256_fmadd_ps(av1, b0, c10);
                        c11 = _mm256_fmadd_ps(av1, b1, c11);

                        let av2 = _mm256_broadcast_ss(&*a2.add(dk));
                        c20 = _mm256_fmadd_ps(av2, b0, c20);
                        c21 = _mm256_fmadd_ps(av2, b1, c21);

                        let av3 = _mm256_broadcast_ss(&*a3.add(dk));
                        c30 = _mm256_fmadd_ps(av3, b0, c30);
                        c31 = _mm256_fmadd_ps(av3, b1, c31);
                    }
                }
                if apply_relu {
                    c00 = _mm256_max_ps(c00, zero);
                    c01 = _mm256_max_ps(c01, zero);
                    c10 = _mm256_max_ps(c10, zero);
                    c11 = _mm256_max_ps(c11, zero);
                    c20 = _mm256_max_ps(c20, zero);
                    c21 = _mm256_max_ps(c21, zero);
                    c30 = _mm256_max_ps(c30, zero);
                    c31 = _mm256_max_ps(c31, zero);
                }
                unsafe {
                    _mm256_storeu_ps(c_ptr.add(row * n_total + col), c00);
                    _mm256_storeu_ps(c_ptr.add(row * n_total + col + 8), c01);
                    _mm256_storeu_ps(c_ptr.add((row + 1) * n_total + col), c10);
                    _mm256_storeu_ps(c_ptr.add((row + 1) * n_total + col + 8), c11);
                    _mm256_storeu_ps(c_ptr.add((row + 2) * n_total + col), c20);
                    _mm256_storeu_ps(c_ptr.add((row + 2) * n_total + col + 8), c21);
                    _mm256_storeu_ps(c_ptr.add((row + 3) * n_total + col), c30);
                    _mm256_storeu_ps(c_ptr.add((row + 3) * n_total + col + 8), c31);
                }
                row += 4;
            }

            while row < rows {
                let mut c00 = if accumulate {
                    unsafe { _mm256_loadu_ps(c_ptr.add(row * n_total + col)) }
                } else {
                    zero
                };
                let mut c01 = if accumulate {
                    unsafe { _mm256_loadu_ps(c_ptr.add(row * n_total + col + 8)) }
                } else {
                    zero
                };
                let a0 = unsafe { a_ptr.add(row * k_total + k0) };
                let mut bp = bp_panel;
                for dk in 0..k_len {
                    unsafe {
                        let b0 = _mm256_load_ps(bp);
                        let b1 = _mm256_load_ps(bp.add(8));
                        bp = bp.add(16);
                        let av0 = _mm256_broadcast_ss(&*a0.add(dk));
                        c00 = _mm256_fmadd_ps(av0, b0, c00);
                        c01 = _mm256_fmadd_ps(av0, b1, c01);
                    }
                }
                if apply_relu {
                    c00 = _mm256_max_ps(c00, zero);
                    c01 = _mm256_max_ps(c01, zero);
                }
                unsafe {
                    _mm256_storeu_ps(c_ptr.add(row * n_total + col), c00);
                    _mm256_storeu_ps(c_ptr.add(row * n_total + col + 8), c01);
                }
                row += 1;
            }
            k0 += k_len;
        }
    }
}

/// Fast 8-wide AVX2+FMA `exp(x)` for non-positive softmax inputs (`x <= 0`), accurate to `< 1e-6`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::{
        _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _mm256_add_epi32, _mm256_castsi256_ps,
        _mm256_cvtps_epi32, _mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_max_ps, _mm256_min_ps,
        _mm256_mul_ps, _mm256_round_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_slli_epi32,
    };
    // Put `x` as the second operand of min/max so NaN propagates as NaN on x86 SSE/AVX.
    let clamped = _mm256_max_ps(
        _mm256_set1_ps(-88.0),
        _mm256_min_ps(_mm256_set1_ps(88.0), x),
    );
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_359_4);
    let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4);

    let fx = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        clamped, log2e,
    ));
    let r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, clamped));

    // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2].
    let mut p = _mm256_set1_ps(1.987_569_1e-4);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.398_199_9e-3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333_452e-3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.166_579_6e-2));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.666_666_6e-1));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0e-1));
    let r2 = _mm256_mul_ps(r, r);
    let poly = _mm256_fmadd_ps(
        p,
        r2,
        _mm256_fmadd_ps(r, _mm256_set1_ps(1.0), _mm256_set1_ps(1.0)),
    );

    let emm0 = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127));
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(emm0));
    _mm256_mul_ps(poly, pow2n)
}

/// Fast L1d-resident multi-head self-attention for flat `(board, head)` task range `[t0..t1)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "uses per-thread scratch buffers and vectorized AVX2 exp for zero-alloc attention"
)]
unsafe fn attend_batch_avx2_tasks(
    mixed: &[f32],
    att_ptr: *mut f32,
    tokens: usize,
    width: usize,
    heads: usize,
    task_start: usize,
    task_end: usize,
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps,
        _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps, _mm256_sub_ps,
    };

    assert!(heads > 0 && width.is_multiple_of(heads));
    let depth = width / heads;
    assert!(depth > 0 && depth.is_multiple_of(8));
    let scale = 1.0 / (depth as f32).sqrt();
    let stride = 3 * width;
    let mixed_board = tokens * stride;
    let att_board = tokens * width;
    assert!(task_end * mixed_board <= mixed.len() * heads);
    let zero = _mm256_setzero_ps();

    HEAD_SCRATCH.with_borrow_mut(|hs| {
        ensure_len(&mut hs.q_buf, tokens * depth);
        ensure_len(&mut hs.k_buf, tokens * depth);
        ensure_len(&mut hs.v_buf, tokens * depth);
        ensure_len(&mut hs.scores, tokens * tokens);

        let q_buf = &mut hs.q_buf[..tokens * depth];
        let k_buf = &mut hs.k_buf[..tokens * depth];
        let v_buf = &mut hs.v_buf[..tokens * depth];
        let scores = &mut hs.scores[..tokens * tokens];

        for task in task_start..task_end {
            let b = task / heads;
            let head = task % heads;
            let h_off = head * depth;
            let board_mixed = &mixed[b * mixed_board..(b + 1) * mixed_board];
            let board_att = unsafe { att_ptr.add(b * att_board) };

            for t in 0..tokens {
                let row = &board_mixed[t * stride..];
                let dst = t * depth;
                q_buf[dst..dst + depth].copy_from_slice(&row[h_off..h_off + depth]);
                k_buf[dst..dst + depth].copy_from_slice(&row[width + h_off..width + h_off + depth]);
                v_buf[dst..dst + depth]
                    .copy_from_slice(&row[2 * width + h_off..2 * width + h_off + depth]);
            }

            let qp = q_buf.as_ptr();
            let kp = k_buf.as_ptr();
            for i in 0..tokens {
                let qi = unsafe { qp.add(i * depth) };
                let score_row = &mut scores[i * tokens..(i + 1) * tokens];
                let mut most = f32::NEG_INFINITY;
                if depth == 32 {
                    let q0 = unsafe { _mm256_loadu_ps(qi) };
                    let q1 = unsafe { _mm256_loadu_ps(qi.add(8)) };
                    let q2 = unsafe { _mm256_loadu_ps(qi.add(16)) };
                    let q3 = unsafe { _mm256_loadu_ps(qi.add(24)) };
                    for (j, slot) in score_row.iter_mut().enumerate() {
                        let kj = unsafe { kp.add(j * 32) };
                        let acc = unsafe {
                            let a0 = _mm256_mul_ps(q0, _mm256_loadu_ps(kj));
                            let a1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(kj.add(8)), a0);
                            let a2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(kj.add(16)), a1);
                            _mm256_fmadd_ps(q3, _mm256_loadu_ps(kj.add(24)), a2)
                        };
                        let mut tmp = [0.0_f32; 8];
                        unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), acc) };
                        let dot = (tmp[0] + tmp[1] + tmp[2] + tmp[3])
                            + (tmp[4] + tmp[5] + tmp[6] + tmp[7]);
                        let val = dot * scale;
                        *slot = val;
                        if val > most {
                            most = val;
                        }
                    }
                } else {
                    for (j, slot) in score_row.iter_mut().enumerate() {
                        let kj = unsafe { kp.add(j * depth) };
                        let mut acc = zero;
                        let mut d = 0;
                        while d + 8 <= depth {
                            unsafe {
                                let qv = _mm256_loadu_ps(qi.add(d));
                                let kv = _mm256_loadu_ps(kj.add(d));
                                acc = _mm256_fmadd_ps(qv, kv, acc);
                            }
                            d += 8;
                        }
                        let mut tmp = [0.0_f32; 8];
                        unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), acc) };
                        let dot = (tmp[0] + tmp[1] + tmp[2] + tmp[3])
                            + (tmp[4] + tmp[5] + tmp[6] + tmp[7]);
                        let val = dot * scale;
                        *slot = val;
                        if val > most {
                            most = val;
                        }
                    }
                }

                // Vectorized AVX2 softmax over `tokens` (64 = 8 x 8).
                let most_v = _mm256_set1_ps(most);
                let mut sum_v = zero;
                let mut j = 0;
                while j + 8 <= tokens {
                    unsafe {
                        let sv = _mm256_loadu_ps(score_row.as_ptr().add(j));
                        let ev = exp_ps_avx2(_mm256_sub_ps(sv, most_v));
                        _mm256_storeu_ps(score_row.as_mut_ptr().add(j), ev);
                        sum_v = _mm256_add_ps(sum_v, ev);
                    }
                    j += 8;
                }
                let mut tmp = [0.0_f32; 8];
                unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), sum_v) };
                let mut sum: f32 = tmp.iter().sum();
                while j < tokens {
                    let e = (score_row[j] - most).exp();
                    score_row[j] = e;
                    sum += e;
                    j += 1;
                }
                let inv_v = _mm256_set1_ps(1.0 / sum);
                let mut k = 0;
                while k + 8 <= tokens {
                    unsafe {
                        let ev = _mm256_loadu_ps(score_row.as_ptr().add(k));
                        _mm256_storeu_ps(score_row.as_mut_ptr().add(k), _mm256_mul_ps(ev, inv_v));
                    }
                    k += 8;
                }
                while k < tokens {
                    score_row[k] /= sum;
                    k += 1;
                }
            }

            // out[i, :] = sum_k scores[i, k] * V[k, :]
            let vp = v_buf.as_ptr();
            let sp = scores.as_ptr();
            for i in 0..tokens {
                let s_row = unsafe { sp.add(i * tokens) };
                let out_row = unsafe { board_att.add(i * width + h_off) };
                if depth == 32 {
                    let mut o0 = zero;
                    let mut o1 = zero;
                    let mut o2 = zero;
                    let mut o3 = zero;
                    for k in 0..tokens {
                        unsafe {
                            let sv = _mm256_broadcast_ss(&*s_row.add(k));
                            let vk = vp.add(k * 32);
                            o0 = _mm256_fmadd_ps(sv, _mm256_loadu_ps(vk), o0);
                            o1 = _mm256_fmadd_ps(sv, _mm256_loadu_ps(vk.add(8)), o1);
                            o2 = _mm256_fmadd_ps(sv, _mm256_loadu_ps(vk.add(16)), o2);
                            o3 = _mm256_fmadd_ps(sv, _mm256_loadu_ps(vk.add(24)), o3);
                        }
                    }
                    unsafe {
                        _mm256_storeu_ps(out_row, o0);
                        _mm256_storeu_ps(out_row.add(8), o1);
                        _mm256_storeu_ps(out_row.add(16), o2);
                        _mm256_storeu_ps(out_row.add(24), o3);
                    }
                } else {
                    let mut d = 0;
                    while d + 8 <= depth {
                        let mut acc = zero;
                        for k in 0..tokens {
                            unsafe {
                                let sv = _mm256_broadcast_ss(&*s_row.add(k));
                                let vk = _mm256_loadu_ps(vp.add(k * depth + d));
                                acc = _mm256_fmadd_ps(sv, vk, acc);
                            }
                        }
                        unsafe { _mm256_storeu_ps(out_row.add(d), acc) };
                        d += 8;
                    }
                }
            }
        }
    });
}

// ============================================================================
// Main Arena Driver
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "orchestrates CLI, kernel verify, adaptive parallel execution, and summary"
)]
fn main() -> Result<(), Box<dyn Error>> {
    let cli = parse_cli()?;
    let mut results = cli.results.as_ref().map(fs::File::create_new).transpose()?;
    let entries = [parse_entry(&cli.first)?, parse_entry(&cli.second)?];

    let game_threads = usize::try_from(cli.games)
        .unwrap_or(cli.threads)
        .min(cli.threads)
        .max(1);
    let active_games = Arc::new(AtomicUsize::new(game_threads));
    let pool = if cli.threads > 1 && !cli.reference {
        Some(ForkPool::start(cli.threads, Arc::clone(&active_games)))
    } else {
        None
    };

    // Share one packed backend when both sides point to the exact same checkpoint path.
    let mut unique_paths: HashMap<String, usize> = HashMap::new();
    let mut backends: Vec<Arc<dyn Evaluator>> = Vec::new();
    let entry_backend_idx: [usize; 2] = [0, 1].map(|i| {
        if let Some(&idx) = unique_paths.get(&entries[i].path) {
            idx
        } else {
            let idx = backends.len();
            let ev: Arc<dyn Evaluator> = if cli.reference {
                Arc::clone(&entries[i].network) as Arc<dyn Evaluator>
            } else {
                Arc::new(FastCpuEvaluator::new(
                    Arc::clone(&entries[i].network),
                    pool.clone(),
                ))
            };
            unique_paths.insert(entries[i].path.clone(), idx);
            backends.push(ev);
            idx
        }
    });

    if cli.verify_kernel {
        verify_fast_kernel(&entries[0].network, pool.as_ref())?;
    }

    let evals = entry_backend_idx.map(|i| Arc::clone(&backends[i]));
    let run = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)?
        .as_nanos();
    let started = Instant::now();
    let next_game = AtomicU64::new(0);
    let replay_slots = AtomicUsize::new(match (&cli.replays, cli.no_replays) {
        (Some(_), _) => usize::MAX,
        (None, true) => 0,
        (None, false) => LISTED,
    });

    let mut outcomes: Vec<Outcome> = std::thread::scope(|scope| {
        let play_some = || {
            let mut local = Vec::new();
            loop {
                let number = next_game.fetch_add(1, Ordering::Relaxed);
                if number >= cli.games {
                    break;
                }
                let record = replay_slots.load(Ordering::Relaxed) > 0;
                let outcome = play_one(
                    &entries,
                    &evals,
                    cli.seed_offset,
                    number,
                    record,
                    &replay_slots,
                );
                local.push(outcome);
            }
            active_games.fetch_sub(1, Ordering::Relaxed);
            local
        };
        let workers: Vec<_> = (0..game_threads).map(|_| scope.spawn(play_some)).collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().expect("a match does not panic"))
            .collect()
    });

    outcomes.sort_unstable_by_key(|outcome| outcome.number);
    if let Some(file) = results.as_mut() {
        writeln!(file, "seed,seat,result,ticks")?;
        for game in &outcomes {
            let result = match game.winner {
                Some(0) => "W",
                Some(_) => "L",
                None => "D",
            };
            writeln!(
                file,
                "{},{},{result},{}",
                cli.seed_offset + game.number / 2,
                game.number % 2,
                game.turns
            )?;
        }
    }

    let count = |winner| {
        outcomes
            .iter()
            .filter(|outcome| outcome.winner == winner)
            .count()
    };
    let wins = count(Some(0));
    let losses = count(Some(1));
    let draws = count(None);
    println!(
        "{} {wins} - {losses} {}, {draws} draws",
        cli.first, cli.second
    );
    let turns: u64 = outcomes
        .iter()
        .map(|outcome| u64::from(outcome.turns))
        .sum();
    let seconds = started.elapsed().as_secs_f64();
    #[expect(clippy::cast_precision_loss, reason = "turn counts are small")]
    let turns_per_s = turns as f64 / seconds.max(1e-6);
    println!(
        "{} games, {turns} turns in {seconds:.2} s ({turns_per_s:.0} turns/s, threads={})",
        cli.games, cli.threads
    );

    let mut agg = [SideStats::default(), SideStats::default()];
    for o in &outcomes {
        agg[0].merge(&o.stats[0]);
        agg[1].merge(&o.stats[1]);
    }
    print_side_summary("first ", &mut agg[0]);
    print_side_summary("second", &mut agg[1]);

    if let Some(folder) = &cli.replays {
        fs::create_dir_all(folder)?;
        for one in &outcomes {
            if let Some(replay) = &one.replay {
                let path = folder.join(format!("{:05}.gior", one.number));
                fs::File::create_new(path)?.write_all(&replay.encode())?;
            }
        }
    } else if !cli.no_replays {
        let folder =
            std::env::var_os("REPLAYS").map_or_else(|| PathBuf::from("replays"), PathBuf::from);
        for (number, turns, mut replay) in outcomes
            .into_iter()
            .filter_map(|one| Some((one.number, one.turns, one.replay?)))
            .take(LISTED)
        {
            replay.id = format!("arena-{run}-{number}");
            fs::create_dir_all(&folder)?;
            let path = folder.join(format!("{}.gior", replay.id));
            fs::File::create_new(path)?.write_all(&replay.encode())?;
            println!("{turns} turns: {LAB}/?replay={}", replay.id);
        }
    }
    Ok(())
}

#[expect(
    clippy::cast_precision_loss,
    reason = "stats counts fit cleanly in f64"
)]
fn print_side_summary(label: &str, s: &mut SideStats) {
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
        "  {label}: land@50={land50:4.1} army@300={army300:5.1} cities@300={cities300:4.2} stack@300={conc300:4.1}% | lat mean={mean_ms:5.2}ms p50={p50_ms:5.2}ms p95={p95_ms:5.2}ms p99={p99_ms:5.2}ms"
    );
}

#[expect(
    clippy::cast_precision_loss,
    reason = "benchmark iteration counts are small"
)]
fn verify_fast_kernel(
    network: &Arc<Network>,
    pool: Option<&Arc<ForkPool>>,
) -> Result<(), Box<dyn Error>> {
    let single = FastCpuEvaluator::new(Arc::clone(network), None);
    let parallel = FastCpuEvaluator::new(Arc::clone(network), pool.cloned());
    let mut rng = fastrand::Rng::with_seed(42);
    for count in [1_usize, 4, 16] {
        let inputs: Vec<f32> = (0..count * TOKENS * INPUTS)
            .map(|_| rng.f32() * 2.0 - 1.0)
            .collect();
        let ref_out = network.forward_batch(&inputs, count);
        let single_out = single.forward_batch(&inputs, count);
        let parallel_out = parallel.forward_batch(&inputs, count);
        let max_diff = ref_out
            .iter()
            .zip(&single_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let par_diff = single_out
            .iter()
            .zip(&parallel_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let iters = if count == 1 {
            40
        } else if count == 4 {
            16
        } else {
            6
        };
        let start_ref = Instant::now();
        for _ in 0..iters {
            std::hint::black_box(network.forward_batch(&inputs, count));
        }
        let ref_ms = start_ref.elapsed().as_secs_f64() * 1000.0 / (iters * count) as f64;
        let start_single = Instant::now();
        for _ in 0..iters {
            std::hint::black_box(single.forward_batch(&inputs, count));
        }
        let single_ms = start_single.elapsed().as_secs_f64() * 1000.0 / (iters * count) as f64;
        let start_par = Instant::now();
        for _ in 0..iters {
            std::hint::black_box(parallel.forward_batch(&inputs, count));
        }
        let par_ms = start_par.elapsed().as_secs_f64() * 1000.0 / (iters * count) as f64;
        println!(
            "kernel verify batch={count:2}: max_diff={max_diff:.2e} par_diff={par_diff:.2e} | ref={ref_ms:.3}ms 1t={single_ms:.3}ms ({:.2}x) mt={par_ms:.3}ms ({:.2}x)",
            ref_ms / single_ms,
            ref_ms / par_ms
        );
        if max_diff > 1e-4 || par_diff > 1e-6 {
            return Err(format!("fast kernel drift {max_diff} / {par_diff} too large").into());
        }
    }
    Ok(())
}

fn parse_entry(spec: &str) -> Result<Entry, Box<dyn Error>> {
    let mut config = SearchConfig::default();
    let mut style = Style::default();
    let mut latent = LatentConfig::default();
    let (build, path): (BotBuilder, &str) = match spec.split_once(':') {
        Some((prefix, path)) => {
            let (mode_str, opts) = match prefix.split_once('[') {
                Some((m, rest)) => (m, rest.strip_suffix(']')),
                None => (prefix, None),
            };
            if let Some(opts) = opts {
                for item in opts.split(',').filter(|s| !s.is_empty()) {
                    let (k, v) = item
                        .split_once('=')
                        .ok_or_else(|| format!("bad search option: {item}"))?;
                    match k {
                        "sims" => {
                            config.simulations = v.parse()?;
                            latent.simulations = config.simulations;
                        }
                        "width" => latent.width = v.parse()?,
                        "depth" => latent.depth = v.parse()?,
                        "scale" => latent.scale = v.parse()?,
                        "visits" => latent.visits = v.parse()?,
                        "replies" => {
                            latent.replies = match v {
                                "unknown" => Replies::Unknown,
                                "likely" => Replies::Likely,
                                "harmful" => Replies::Harmful,
                                _ => return Err(format!("unknown replies: {v}").into()),
                            }
                        }
                        "batch" => config.batch_size = v.parse::<usize>()?.max(1),
                        "views" => {
                            config.views = v.parse()?;
                            latent.views = config.views;
                        }
                        "threads" => latent.threads = v.parse()?,
                        "cpuct" => config.c_puct = v.parse()?,
                        "static" => {
                            config.static_eval_weight = v.parse::<f32>()?.clamp(0.0, 1.0);
                        }
                        "patience" => style.patience = v.parse()?,
                        "caution" => style.caution = v.parse()?,
                        "growth" => style.growth = v.parse()?,
                        "reach" => style.reach = v.parse()?,
                        "cities" => style.cities = v.parse()?,
                        "strike" => style.strike = v.parse()?,
                        "watch" => style.watch = v.parse()?,
                        _ => return Err(format!("unknown search option: {k}").into()),
                    }
                }
            }
            match mode_str {
                "raw" => (Shuai::raw, path),
                "planned" => (Shuai::planned, path),
                "search" => (Shuai::search, path),
                "hybrid" => (Shuai::hybrid, path),
                "latent" => (Shuai::latent, path),
                "standard" => (Shuai::new, path),
                _ => (Shuai::new, spec),
            }
        }
        None => (Shuai::new, spec),
    };
    Ok(Entry {
        path: path.to_owned(),
        network: Arc::new(Network::decode(&std::fs::read(path)?)?),
        build,
        config,
        latent,
        style,
    })
}

#[expect(
    clippy::cast_precision_loss,
    reason = "stack ratio fits cleanly in f64"
)]
fn play_one(
    entries: &[Entry; 2],
    evals: &[Arc<dyn Evaluator>; 2],
    seed_offset: u64,
    number: u64,
    allow_record: bool,
    replay_slots: &AtomicUsize,
) -> Outcome {
    let seed = seed_offset + number / 2;
    let swapped = number % 2 == 1;
    let order = if swapped { [1, 0] } else { [0, 1] };
    // The lab numbers teams from 1, and a map depends on the teams.
    let setup = random_map(&[1, 2], seed);
    let mut game = Game::new(&setup).expect("generated maps are valid");
    let mut bots: [Shuai; 2] = order.map(|index| {
        let entry = &entries[index];
        (entry.build)(Arc::clone(&entry.network))
            .with_search_config(entry.config)
            .with_latent_config(entry.latent)
            .with_style(entry.style)
            .with_evaluator(Arc::clone(&evals[index]))
    });
    let mut stats = [SideStats::default(), SideStats::default()];

    while game.winning_team().is_none() && game.turn() < MAX_TURNS {
        for seat in 0..2 {
            if !game.is_dead(seat) {
                let view = game.view(seat, false);
                let t0 = Instant::now();
                let attack = bots[seat].decide(&view);
                let us = u32::try_from(t0.elapsed().as_micros()).unwrap_or(u32::MAX);
                stats[order[seat]].lat_us.push(us);
                if let Some(attack) = attack {
                    game.push_attack(seat, attack, game.turn().into());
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
                    side.army_at_50_sum += u64::try_from(sc.army).unwrap_or(0);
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

    let winner = game.winning_team().map(|team| {
        let side = usize::from(team - 1);
        if swapped { 1 - side } else { side }
    });
    let should_record = allow_record
        // A list of lost games is short, but a folder holds every game.
        && (winner != Some(0) || replay_slots.load(Ordering::Relaxed) > LISTED)
        && replay_slots
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |rem| {
                rem.checked_sub(1)
            })
            .is_ok();
    let replay = should_record.then(|| {
        let names = order.map(|index| ["First", "Second"][index].to_owned());
        Replay::record(String::new(), names.into(), setup, &game)
    });
    Outcome {
        replay,
        number,
        winner,
        turns: game.turn(),
        stats,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn exp_ps_avx2_accuracy_and_nan_propagation() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
            return;
        }
        let mut xs = Vec::new();
        for i in 0..=1200 {
            xs.push(-0.1 * f32::from(u16::try_from(i).expect("fits")));
        }
        while !xs.len().is_multiple_of(8) {
            xs.push(0.0);
        }
        let mut max_abs = 0.0_f32;
        let mut max_rel = 0.0_f32;
        for chunk in xs.as_chunks::<8>().0 {
            let mut out = [0.0_f32; 8];
            // SAFETY: checked `avx2` + `fma` above.
            unsafe {
                let v = std::arch::x86_64::_mm256_loadu_ps(chunk.as_ptr());
                let e = exp_ps_avx2(v);
                std::arch::x86_64::_mm256_storeu_ps(out.as_mut_ptr(), e);
            }
            for (&x, &got) in chunk.iter().zip(&out) {
                let expected = x.exp();
                let abs = (got - expected).abs();
                max_abs = max_abs.max(abs);
                if expected > 1e-30 {
                    max_rel = max_rel.max(abs / expected);
                }
            }
        }
        assert!(max_abs < 1e-6, "exp_ps_avx2 max_abs={max_abs}");
        assert!(max_rel < 2e-6, "exp_ps_avx2 max_rel={max_rel}");

        // Verify NaN is never masked into a finite value.
        let nan_in = [f32::NAN, -1.0, 0.0, -50.0, f32::NAN, -88.0, -100.0, 0.0];
        let mut nan_out = [0.0_f32; 8];
        // SAFETY: checked `avx2` + `fma` above.
        unsafe {
            let v = std::arch::x86_64::_mm256_loadu_ps(nan_in.as_ptr());
            let e = exp_ps_avx2(v);
            std::arch::x86_64::_mm256_storeu_ps(nan_out.as_mut_ptr(), e);
        }
        assert!(nan_out[0].is_nan());
        assert!(nan_out[4].is_nan());
        assert!((nan_out[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn fast_cpu_matches_reference_across_shapes_and_batches() {
        let active = Arc::new(AtomicUsize::new(1));
        let pool = ForkPool::start(4, active);
        let shapes = [
            // depth == 32 fast path
            Shape {
                width: 64,
                layers: 2,
                heads: 2,
                hidden: 192,
                dynamics: 0,
            },
            // depth == 16 general AVX2 path
            Shape {
                width: 48,
                layers: 2,
                heads: 3,
                hidden: 96,
                dynamics: 0,
            },
            // non-multiple-of-16 fallback path
            Shape {
                width: 24,
                layers: 1,
                heads: 3,
                hidden: 48,
                dynamics: 0,
            },
        ];

        let mut rng = fastrand::Rng::with_seed(1337);
        for shape in shapes {
            let net = Arc::new(Network::random(shape, &mut rng));
            let single = FastCpuEvaluator::new(Arc::clone(&net), None);
            let parallel = FastCpuEvaluator::new(Arc::clone(&net), Some(Arc::clone(&pool)));
            if !shape.width.is_multiple_of(16) {
                assert!(!single.use_avx2);
            }
            assert_eq!(single.forward_batch(&[], 0), [] as [f32; 0]);
            assert_eq!(parallel.forward_batch(&[], 0), [] as [f32; 0]);

            for count in [1_usize, 4, 8] {
                let inputs: Vec<f32> = (0..count * TOKENS * INPUTS)
                    .map(|_| rng.f32() * 2.0 - 1.0)
                    .collect();
                let ref_out = net.forward_batch(&inputs, count);
                let single_out = single.forward_batch(&inputs, count);
                let parallel_out = parallel.forward_batch(&inputs, count);

                let max_diff = ref_out
                    .iter()
                    .zip(&single_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let par_diff = single_out
                    .iter()
                    .zip(&parallel_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff < 1e-4,
                    "shape={shape:?} count={count} max_diff={max_diff}"
                );
                assert!(
                    par_diff < 1e-6,
                    "shape={shape:?} count={count} par_diff={par_diff}"
                );
            }
        }
    }

    #[test]
    fn fork_pool_survives_caller_and_worker_panics() {
        let active = Arc::new(AtomicUsize::new(1));
        let pool = ForkPool::start(4, active);

        // 1. Caller panic on chunk 0 must still wait for all helpers before unwinding.
        let completed = AtomicUsize::new(0);
        let caller_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.parallel_chunks(4, |chunk, _| {
                assert_ne!(chunk, 0, "simulated caller panic");
                std::thread::sleep(std::time::Duration::from_millis(5));
                completed.fetch_add(1, Ordering::Relaxed);
            });
        }));
        assert!(caller_panic.is_err());
        assert_eq!(completed.load(Ordering::Relaxed), 3);

        // 2. Worker panic on chunk 2 must not deadlock and must propagate to caller.
        let worker_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.parallel_chunks(4, |chunk, _| {
                assert_ne!(chunk, 2, "simulated worker panic");
            });
        }));
        assert!(worker_panic.is_err());

        // 3. Pool remains healthy and usable after both panics.
        let sum = AtomicUsize::new(0);
        pool.parallel_chunks(4, |chunk, _| {
            sum.fetch_add(chunk + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 10);
    }
}
