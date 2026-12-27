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
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/transpose.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// 512, then the exponent bias of a float, then the shift of `scaled_exp_tile`.
constexpr float EXP_BIAS = 512.0f + 127.0f - 50.0f;

inline void init_scaled_exp(uint32_t factor_bits) {
    sfpi::vConstFloatPrgm0 = Converter::as_float(factor_bits);
    sfpi::vConstFloatPrgm1 = EXP_BIAS;
}

// exp(x * scale) * 2^-50 within 0.2 percent, which is less than BF16 rounds away.
//
// The factor is scale / ln 2. Next to 512, a float holds the power of two with 14 bits after the
// point, and a shift by 9 moves its whole part into the exponent and the rest into the mantissa.
// The polynomial then turns the mantissa 1 + f into 2^f. A softmax divides 2^-50 out again, so
// it needs no maximum: x * scale can reach 119 before the sum of a row overflows, and the
// largest of a row can fall to -53 before the row is lost. Trained networks stay within -4 and 48.
inline void scaled_exp_tile() {
    const sfpi::vFloat c0 = 0.68127789f;
    const sfpi::vFloat c1 = -0.01674258f;
    const sfpi::vFloat c2 = 0.33718944f;
    for (int i = 0; i < 32; ++i) {
        sfpi::vFloat power = sfpi::dst_reg[0] * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        power = sfpi::max(power, 512.0f);
        const sfpi::vFloat z = sfpi::as<sfpi::vFloat>(sfpi::shft(sfpi::as<sfpi::vUInt>(power), 9));
        const sfpi::vFloat rest = sfpi::setexp(z, 127);
        sfpi::dst_reg[0] = sfpi::copyexp((rest * c2 + c1) * rest + c0, z);
        sfpi::dst_reg++;
    }
}

// Reciprocals of the first column, which is all that a broadcast reads.
inline void recip_column_tile() {
    for (int i = 0; i < 4; ++i) {
        // The third face is 16 vectors after the first.
        sfpi::dst_reg[0] = sfpu_reciprocal_iter<1>(sfpi::vFloat(sfpi::dst_reg[0]));
        sfpi::dst_reg[16] = sfpu_reciprocal_iter<1>(sfpi::vFloat(sfpi::dst_reg[16]));
        sfpi::dst_reg += 2;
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

// Computes E = exp(Q @ K^T * scale) * 2^-50, four tiles per unit, and the reciprocals of its row
// sums, two tiles per unit. `exp_bits` is scale / ln 2.
inline void compute_shares(
    uint32_t units, uint32_t cb_q, uint32_t cb_k, uint32_t cb_ones, uint32_t cb_e, uint32_t cb_invz, uint32_t exp_bits) {
    cb_reserve_back(cb_e, 4 * units);
    reconfig_data_format(cb_k, cb_q);
    pack_reconfig_data_format(cb_e);
    matmul_block_init(cb_q, cb_k, 1, 2, 2, 1);
    exp_tile_init<false>();
    MATH((::ckernel::sfpu::init_scaled_exp(exp_bits)));
    for (uint32_t u = 0; u < units; ++u) {
        tile_regs_acquire();
        matmul_block(cb_q, cb_k, 2 * u, 2 * u, 0, 1, 2, 2, 1);
        for (uint32_t i = 0; i < 4; ++i) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(::ckernel::sfpu::scaled_exp_tile, i, VectorMode::None)));
        }
        pack_tiles<4>(cb_e);
    }
    cb_push_back(cb_e, 4 * units);
    cb_wait_front(cb_e, 4 * units);

    cb_reserve_back(cb_invz, 2 * units);
    reconfig_data_format(cb_ones, cb_e);
    pack_reconfig_data_format(cb_invz);
    recip_tile_init();
    matmul_block_init(cb_e, cb_ones, 0, 1, 2, 2);
    for (uint32_t u = 0; u < units; ++u) {
        tile_regs_acquire();
        matmul_block_k(cb_e, cb_ones, 4 * u, 0, 0, 0, 1, 2, 2, 2, 0);
        for (uint32_t i = 0; i < 2; ++i) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(::ckernel::sfpu::recip_column_tile, i, VectorMode::None)));
        }
        pack_tiles<2>(cb_invz);
    }
    cb_push_back(cb_invz, 2 * units);
    cb_wait_front(cb_invz, 2 * units);
}

// Multiplies 64x64 weights by two tiles for each unit.
inline void mix(uint32_t units, uint32_t cb_weights, uint32_t cb_values, uint32_t cb_out) {
    cb_reserve_back(cb_out, 2 * units);
    reconfig_data_format(cb_values, cb_weights);
    pack_reconfig_data_format(cb_out);
    matmul_block_init(cb_weights, cb_values, 0, 1, 2, 2);
    for (uint32_t u = 0; u < units; ++u) {
        tile_regs_acquire();
        matmul_block_k(cb_weights, cb_values, 4 * u, 2 * u, 0, 0, 1, 2, 2, 2, 1);
        pack_tiles<2>(cb_out);
    }
    cb_push_back(cb_out, 2 * units);
}
