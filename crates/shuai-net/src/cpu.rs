//! The fast forward pass for the CPU.
#![expect(
    unsafe_code,
    reason = "vector instructions and shared output need pointers"
)]

#[expect(
    clippy::undocumented_unsafe_blocks,
    reason = "each function checks its slices first, and its caller owns the range that it writes"
)]
mod kernel;
mod pool;

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use kernel::{
    Epilogue, PackedMatrix, SyncMutPtr, add_place_avx2, attend_batch_avx2_tasks, ensure_len,
    gemm_packed_avx2_panels, rmsnorm_avx2_range,
};
pub use pool::ForkPool;

use crate::network::shift5_2d_into;
use crate::{Evaluator, INPUTS, Network, OUTPUTS, PATCH, SIDE, Shape, TOKENS};

#[derive(Debug)]
struct LayerWeights {
    attend: PackedMatrix,
    join: PackedMatrix,
    widen: PackedMatrix,
    narrow: PackedMatrix,
}

#[derive(Debug)]
/// Runs a [`Network`] with packed weights, much faster than the reference and equal up to
/// rounding. It falls back to the reference without AVX2 and FMA, or on large maps.
pub struct CpuEvaluator {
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
    shifted: Vec<f32>,
}

thread_local! {
    static CPU_SCRATCH: RefCell<ForwardScratch> = RefCell::new(ForwardScratch::default());
}

impl CpuEvaluator {
    /// Packs the weights. A pool also splits single forward passes.
    #[must_use]
    pub fn new(network: Arc<Network>, pool: Option<Arc<ForkPool>>) -> Self {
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
        let (place, mut mat_idx) = if shape.spatial {
            (Vec::new(), 1)
        } else {
            let (_, pl_r, pl_c) = &matrices[1];
            (next_slice(*pl_r, *pl_c).to_vec(), 2)
        };

        let mut layers = Vec::with_capacity(shape.layers);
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
            if self.shape.spatial {
                ensure_len(&mut s.shifted, total_rows * hidden);
            }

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
            if !self.shape.spatial {
                // SAFETY: dimensions match `count * place.len()`.
                unsafe {
                    add_place_avx2(&mut s.x[..total_rows * width], &self.place, count);
                }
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
                let narrow_in = if self.shape.spatial {
                    shift5_2d_into(
                        &s.wide[..total_rows * hidden],
                        &mut s.shifted[..total_rows * hidden],
                        count,
                        SIDE / PATCH,
                        SIDE / PATCH,
                        hidden,
                    );
                    &s.shifted[..total_rows * hidden]
                } else {
                    &s.wide[..total_rows * hidden]
                };
                run_gemm(
                    narrow_in,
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

impl Evaluator for CpuEvaluator {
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
        if token_rows == SIDE / PATCH && token_cols == SIDE / PATCH {
            return self.forward_fast_batch(inputs, count);
        }
        self.fallback
            .forward_grid_batch(inputs, count, token_rows, token_cols)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_cpu_matches_reference_across_shapes_and_batches() {
        let pool = ForkPool::start(4, 1);
        let shapes = [
            // depth == 32 fast path
            Shape {
                width: 64,
                layers: 2,
                heads: 2,
                hidden: 192,
                dynamics: 0,
                spatial: false,
            },
            // GeoViT spatial shift AVX2 path
            Shape {
                width: 64,
                layers: 2,
                heads: 2,
                hidden: 192,
                dynamics: 0,
                spatial: true,
            },
            // depth == 16 general AVX2 path
            Shape {
                width: 48,
                layers: 2,
                heads: 3,
                hidden: 96,
                dynamics: 0,
                spatial: false,
            },
            // non-multiple-of-16 fallback path
            Shape {
                width: 24,
                layers: 1,
                heads: 3,
                hidden: 48,
                dynamics: 0,
                spatial: false,
            },
        ];

        let mut rng = fastrand::Rng::with_seed(1337);
        for shape in shapes {
            let net = Arc::new(Network::random(shape, &mut rng));
            let single = CpuEvaluator::new(Arc::clone(&net), None);
            let parallel = CpuEvaluator::new(Arc::clone(&net), Some(Arc::clone(&pool)));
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
        let pool = ForkPool::start(4, 1);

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
