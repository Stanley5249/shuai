// Shared steps of the RMSNorm kernels. Each step runs for a batch of rows before the next one,
// because switching the data formats costs more than the math of a row.

#pragma once

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

// Tiles that the FP32 registers hold.
constexpr uint32_t DST_TILES = 4;

inline uint32_t least(uint32_t a, uint32_t b) { return a < b ? a : b; }

inline void pack_tiles(uint32_t cb, uint32_t count) {
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < count; ++i) {
        pack_tile(i, cb);
    }
    tile_regs_release();
}

inline void scale_init(uint32_t cb_a, uint32_t cb_b, bool adds) {
    reconfig_data_format(cb_a, cb_b);
    binary_tiles_init<true, EltwiseBinaryType::ELWMUL>(cb_a, cb_b, adds);
}

// Sums a * b over the `width` tiles of each row, which leaves the sum over 32 columns to do.
inline void dot_rows(uint32_t cb_a, uint32_t cb_b, uint32_t cb_out, uint32_t rows, uint32_t width) {
    cb_reserve_back(cb_out, rows);
    pack_reconfig_data_format(cb_out);
    scale_init(cb_a, cb_b, true);
    for (uint32_t row = 0; row < rows; row += DST_TILES) {
        const uint32_t tiles = least(DST_TILES, rows - row);
        tile_regs_acquire();
        for (uint32_t i = 0; i < tiles; ++i) {
            for (uint32_t j = 0; j < width; ++j) {
                mul_tiles(cb_a, cb_b, (row + i) * width + j, (row + i) * width + j, i);
            }
        }
        pack_tiles(cb_out, tiles);
    }
    cb_push_back(cb_out, rows);
    cb_wait_front(cb_out, rows);
}

#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_converter.h"
namespace ckernel::sfpu {

// Runs `step` on the first column, which is all that a broadcast reads. The third face is 16
// vectors after the first.
template <typename Step>
inline void on_first_column(Step&& step) {
    for (int i = 0; i < 4; ++i) {
        step(0);
        step(16);
        sfpi::dst_reg += 2;
    }
}

}  // namespace ckernel::sfpu
#endif
