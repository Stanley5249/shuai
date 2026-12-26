// Shared 64x32-head softmax for the fused Shuai attention kernels.
//
// Each step runs for a batch of heads before the next one starts, because switching the data
// formats and the math mode costs about as much as the math of one head.

#pragma once

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/transpose.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

inline void fill_neg_large_2() {
    for (int i = 0; i < 32; ++i) {
        sfpi::dst_reg[0] = -1e30f;
        sfpi::dst_reg[32] = -1e30f;
        sfpi::dst_reg++;
    }
}

inline void init_scaled_exp(uint32_t factor_bits) { sfpi::vConstFloatPrgm0 = Converter::as_float(factor_bits); }

// exp(x * scale) for x <= 0 with 21 bits, which the BF16 result cannot tell from more.
// The factor is scale / ln 2. See `_sfpu_exp_21f_bf16_` in TT-Metal.
inline void scaled_exp_tile() {
    const sfpi::vFloat c1 = 7.839635491371155e-08f;
    const sfpi::vFloat c2 = 4.791750143340323e-15f;
    for (int i = 0; i < 32; ++i) {
        sfpi::vFloat power = sfpi::dst_reg[0] * sfpi::vConstFloatPrgm0 + 127.0f;
        power = sfpi::clamp(power, 0.0f, 255.0f);
        const sfpi::vFloat z = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(power));
        const sfpi::vInt whole = sfpi::exexp(z, sfpi::ExponentMode::Biased);
        const sfpi::vMag rest = sfpi::exman(z);
        sfpi::vFloat part = sfpi::convert<sfpi::vFloat>(rest, sfpi::RoundMode::Nearest);
        part = (part * c2 + c1) * part + 1.0017248f;
        sfpi::dst_reg[0] = sfpi::setexp(part, whole);
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

// Elementwise products at full fidelity. HiFi2 drops low bits of one factor, which shrinks them.
template <BroadcastType kind>
inline void exact_mul_init(uint32_t cb_a, uint32_t cb_b, bool adds) {
    if constexpr (kind == BroadcastType::COL) {
        mul_bcast_cols_init(cb_a, cb_b, adds);
    } else {
        binary_tiles_init<true, EltwiseBinaryType::ELWMUL>(cb_a, cb_b, adds);
    }
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, kind, MathFidelity::HiFi4>(cb_a, cb_b, adds)));
}

template <BroadcastType kind>
inline void exact_mul(uint32_t cb_a, uint32_t cb_b, uint32_t a, uint32_t b, uint32_t to) {
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          kind,
          DST_ACCUM_MODE,
          MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(cb_a, cb_b, to, true)));
    UNPACK((llk_unpack_AB<kind>(cb_a, cb_b, a, b)));
}

template <uint32_t count>
inline void pack_tiles(uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < count; ++i) {
        pack_tile(i, cb);
    }
    tile_regs_release();
}

// Computes P = softmax(Q @ K^T * scale), four tiles per unit, into `cb_p`.
// `exp_bits` is scale / ln 2. With `scaled_bits`, `cb_ps` also gets P * scale.
template <bool emit_scaled>
inline void compute_softmax_64x64(
    uint32_t units,
    uint32_t cb_q,
    uint32_t cb_k,
    uint32_t cb_ones,
    uint32_t cb_s,
    uint32_t cb_max,
    uint32_t cb_e,
    uint32_t cb_invz,
    uint32_t cb_p,
    uint32_t exp_bits,
    uint32_t cb_ps = 0,
    uint32_t scaled_bits = 0) {
    // 1. S = Q @ K^T
    cb_reserve_back(cb_s, 4 * units);
    reconfig_data_format(cb_k, cb_q);
    pack_reconfig_data_format(cb_s);
    matmul_init(cb_q, cb_k, 1);
    for (uint32_t u = 0; u < units; ++u) {
        tile_regs_acquire();
        matmul_tiles(cb_q, cb_k, 2 * u, 2 * u, 0);
        matmul_tiles(cb_q, cb_k, 2 * u, 2 * u + 1, 1);
        matmul_tiles(cb_q, cb_k, 2 * u + 1, 2 * u, 2);
        matmul_tiles(cb_q, cb_k, 2 * u + 1, 2 * u + 1, 3);
        pack_tiles<4>(cb_s);
    }
    cb_push_back(cb_s, 4 * units);
    cb_wait_front(cb_s, 4 * units);

    // 2. The largest S of each row
    cb_reserve_back(cb_max, 2 * units);
    reconfig_data_format(cb_s, cb_ones);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_ones, cb_max);
    for (uint32_t u = 0; u < units; ++u) {
        tile_regs_acquire();
        MATH((_llk_math_eltwise_unary_sfpu_params_(::ckernel::sfpu::fill_neg_large_2, 0, VectorMode::None)));
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_ones, 4 * u, 0, 0);
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_ones, 4 * u + 1, 0, 0);
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_ones, 4 * u + 2, 0, 1);
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_ones, 4 * u + 3, 0, 1);
        pack_tiles<2>(cb_max);
    }
    reduce_uninit();
    cb_push_back(cb_max, 2 * units);
    cb_wait_front(cb_max, 2 * units);

    // 3. E = exp((S - max) * scale)
    cb_reserve_back(cb_e, 4 * units);
    reconfig_data_format(cb_s, cb_max);
    sub_bcast_cols_init(cb_s, cb_max);
    exp_tile_init<false>();
    MATH((::ckernel::sfpu::init_scaled_exp(exp_bits)));
    for (uint32_t u = 0; u < units; ++u) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) {
            sub_tiles_bcast_cols(cb_s, cb_max, 4 * u + i, 2 * u + i / 2, i);
        }
        for (uint32_t i = 0; i < 4; ++i) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(::ckernel::sfpu::scaled_exp_tile, i, VectorMode::None)));
        }
        pack_tiles<4>(cb_e);
    }
    cb_push_back(cb_e, 4 * units);
    cb_pop_front(cb_s, 4 * units);
    cb_pop_front(cb_max, 2 * units);
    cb_wait_front(cb_e, 4 * units);

    // 4. inv_z = 1 / (E @ ones), and inv_z * scale in the third and fourth tile
    constexpr uint32_t sums = emit_scaled ? 4 : 2;
    cb_reserve_back(cb_invz, sums * units);
    reconfig_data_format(cb_ones, cb_e);
    pack_reconfig_data_format(cb_invz);
    for (uint32_t u = 0; u < units; ++u) {
        // The reciprocal replaces the replay buffer of the matmul.
        matmul_init(cb_e, cb_ones, 0);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 2 * sums; ++i) {
            matmul_tiles(cb_e, cb_ones, 4 * u + i % 4, 0, i / 2);
        }
        recip_tile_init();
        for (uint32_t i = 0; i < sums; ++i) {
            recip_tile(i, VectorMode::C);
        }
        if constexpr (emit_scaled) {
            binop_with_scalar_tile_init();
            mul_unary_tile(2, scaled_bits);
            mul_unary_tile(3, scaled_bits);
        }
        pack_tiles<sums>(cb_invz);
    }
    cb_push_back(cb_invz, sums * units);
    cb_wait_front(cb_invz, sums * units);

    // 5. P = E * inv_z
    cb_reserve_back(cb_p, 4 * units);
    reconfig_data_format(cb_e, cb_invz);
    pack_reconfig_data_format(cb_p);
    exact_mul_init<BroadcastType::COL>(cb_e, cb_invz, false);
    for (uint32_t u = 0; u < units; ++u) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) {
            exact_mul<BroadcastType::COL>(cb_e, cb_invz, 4 * u + i, sums * u + i / 2, i);
        }
        pack_tiles<4>(cb_p);
    }
    cb_push_back(cb_p, 4 * units);
    if constexpr (emit_scaled) {
        cb_reserve_back(cb_ps, 4 * units);
        for (uint32_t u = 0; u < units; ++u) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                exact_mul<BroadcastType::COL>(cb_e, cb_invz, 4 * u + i, sums * u + 2 + i / 2, i);
            }
            pack_tiles<4>(cb_ps);
        }
        cb_push_back(cb_ps, 4 * units);
    }
    cb_pop_front(cb_e, 4 * units);
    cb_pop_front(cb_invz, sums * units);
}

// Multiplies 64x64 weights by two tiles for each unit.
inline void mix(uint32_t units, uint32_t cb_weights, uint32_t cb_values, uint32_t cb_out) {
    cb_reserve_back(cb_out, 2 * units);
    reconfig_data_format(cb_values, cb_weights);
    pack_reconfig_data_format(cb_out);
    matmul_init(cb_weights, cb_values, 0);
    for (uint32_t u = 0; u < units; ++u) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) {
            matmul_tiles(cb_weights, cb_values, 4 * u + i, 2 * u + i % 2, i / 2);
        }
        pack_tiles<2>(cb_out);
    }
    cb_push_back(cb_out, 2 * units);
}
