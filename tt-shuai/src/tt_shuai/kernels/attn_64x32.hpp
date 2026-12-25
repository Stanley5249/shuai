// Shared 64x32-head softmax helper for fused Shuai attention forward and backward kernels.
//
// Batches both query tile-rows (r = 0, 1) together to halve LLK reconfigurations and DST syncs,
// producing 4 probability tiles [P_00, P_01, P_10, P_11] (64x64) in `cb_p`.

#pragma once

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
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

}  // namespace ckernel::sfpu
#endif

// Computes 4 tiles of P = softmax(Q @ K^T * scale) into `cb_p`.
// Caller ensures `cb_q` (2 tiles), `cb_k` (2 tiles), and `cb_ones` (1 tile) are available at front.
inline void compute_softmax_64x64(
    uint32_t cb_q,
    uint32_t cb_k,
    uint32_t cb_ones,
    uint32_t cb_s,
    uint32_t cb_max,
    uint32_t cb_e,
    uint32_t cb_esum,
    uint32_t cb_invz,
    uint32_t cb_p,
    uint32_t scale_bits) {
    // 1. All 4 tiles of S = Q @ K^T * scale in one DST pass
    cb_reserve_back(cb_s, 4);
    reconfig_data_format(cb_k, cb_q);
    matmul_init(cb_q, cb_k, 1);
    tile_regs_acquire();
    matmul_tiles(cb_q, cb_k, 0, 0, 0);
    matmul_tiles(cb_q, cb_k, 0, 1, 1);
    matmul_tiles(cb_q, cb_k, 1, 0, 2);
    matmul_tiles(cb_q, cb_k, 1, 1, 3);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, scale_bits);
    mul_unary_tile(1, scale_bits);
    mul_unary_tile(2, scale_bits);
    mul_unary_tile(3, scale_bits);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_s);
    for (uint32_t i = 0; i < 4; ++i) {
        pack_tile(i, cb_s);
    }
    tile_regs_release();
    cb_push_back(cb_s, 4);

    // 2. Both row_max tiles (r = 0 -> DST 0, r = 1 -> DST 1) in one DST pass
    cb_wait_front(cb_s, 4);
    cb_reserve_back(cb_max, 2);
    reconfig_data_format(cb_s, cb_ones);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_ones, cb_max);
    tile_regs_acquire();
    MATH((_llk_math_eltwise_unary_sfpu_params_(::ckernel::sfpu::fill_neg_large_2, 0, VectorMode::None)));
    reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_ones, 0, 0, 0);
    reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_ones, 1, 0, 0);
    reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_ones, 2, 0, 1);
    reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_ones, 3, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_max);
    pack_tile(0, cb_max);
    pack_tile(1, cb_max);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(cb_max, 2);

    // 3. E = exp(S - row_max) and E_sum = E_r0 + E_r1 (fast approx exp)
    cb_wait_front(cb_max, 2);
    cb_reserve_back(cb_e, 4);
    cb_reserve_back(cb_esum, 2);
    reconfig_data_format(cb_s, cb_max);
    sub_bcast_cols_init(cb_s, cb_max);
    for (uint32_t r = 0; r < 2; ++r) {
        tile_regs_acquire();
        sub_tiles_bcast_cols(cb_s, cb_max, 2 * r + 0, r, 0);
        sub_tiles_bcast_cols(cb_s, cb_max, 2 * r + 1, r, 1);
        exp_tile_init<false>();
        exp_tile<false>(0);
        exp_tile<false>(1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 2);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_e);
        pack_tile(0, cb_e);
        pack_tile(1, cb_e);
        pack_reconfig_data_format(cb_esum);
        pack_tile(2, cb_esum);
        tile_regs_release();
    }
    cb_push_back(cb_e, 4);
    cb_push_back(cb_esum, 2);
    cb_pop_front(cb_s, 4);
    cb_pop_front(cb_max, 2);

    // 4. Both inv_z tiles = 1 / (E_sum @ ones) in one DST pass
    cb_wait_front(cb_esum, 2);
    cb_reserve_back(cb_invz, 2);
    reconfig_data_format(cb_ones, cb_esum);
    matmul_init(cb_esum, cb_ones, 0);
    tile_regs_acquire();
    matmul_tiles(cb_esum, cb_ones, 0, 0, 0);
    matmul_tiles(cb_esum, cb_ones, 1, 0, 1);
    recip_tile_init();
    recip_tile(0);
    recip_tile(1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_invz);
    pack_tile(0, cb_invz);
    pack_tile(1, cb_invz);
    tile_regs_release();
    cb_push_back(cb_invz, 2);
    cb_pop_front(cb_esum, 2);

    // 5. All 4 tiles of P = E * inv_z in one DST pass
    cb_wait_front(cb_e, 4);
    cb_wait_front(cb_invz, 2);
    cb_reserve_back(cb_p, 4);
    reconfig_data_format(cb_e, cb_invz);
    binary_tiles_init<true, EltwiseBinaryType::ELWMUL>(cb_e, cb_invz, false);
    tile_regs_acquire();
    mul_tiles(cb_e, cb_invz, 0, 0, 0);
    mul_tiles(cb_e, cb_invz, 1, 0, 1);
    mul_tiles(cb_e, cb_invz, 2, 1, 2);
    mul_tiles(cb_e, cb_invz, 3, 1, 3);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_p);
    for (uint32_t i = 0; i < 4; ++i) {
        pack_tile(i, cb_p);
    }
    tile_regs_release();
    cb_push_back(cb_p, 4);
    cb_pop_front(cb_e, 4);
    cb_pop_front(cb_invz, 2);
}
