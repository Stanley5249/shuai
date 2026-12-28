//! AVX2 and FMA kernels over packed weights.

use std::cell::RefCell;

const EPSILON: f32 = 1e-6;
const KC: usize = 256;

#[repr(align(32))]
#[derive(Clone, Copy)]
struct F32x8([f32; 8]);

impl std::fmt::Debug for F32x8 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("F32x8").field(&self.0).finish()
    }
}

#[derive(Debug)]
pub(super) struct PackedMatrix {
    rows: usize,
    cols: usize,
    pub(super) n_panels: usize,
    /// Packed as `[panel][k][2 x F32x8]`, 32-byte aligned, so each panel is contiguous in memory.
    data: Vec<F32x8>,
}

impl PackedMatrix {
    pub(super) fn pack(weights: &[f32], rows: usize, cols: usize) -> Self {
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

#[derive(Default)]
struct HeadScratch {
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    scores: Vec<f32>,
}

thread_local! {
    static HEAD_SCRATCH: RefCell<HeadScratch> = RefCell::new(HeadScratch::default());
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Epilogue {
    Overwrite,
    AddInPlace,
    Relu,
}

/// Wrapper allowing disjoint-range parallel writes to a slice from `ForkPool::parallel_chunks`.
#[derive(Clone, Copy)]
pub(super) struct SyncMutPtr(pub(super) *mut f32);

impl SyncMutPtr {
    pub(super) fn ptr(self) -> *mut f32 {
        self.0
    }
}

// SAFETY: Every parallel helper writes strictly to its own non-overlapping column/row range.
unsafe impl Send for SyncMutPtr {}
// SAFETY: Every parallel helper writes strictly to its own non-overlapping column/row range.
unsafe impl Sync for SyncMutPtr {}

pub(super) fn ensure_len(buf: &mut Vec<f32>, len: usize) {
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn add_place_avx2(x: &mut [f32], place: &[f32], count: usize) {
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
pub(super) unsafe fn rmsnorm_avx2_range(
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
pub(super) unsafe fn gemm_packed_avx2_panels(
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
pub(super) unsafe fn exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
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
pub(super) unsafe fn attend_batch_avx2_tasks(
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
}
