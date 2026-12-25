// Fused [optional residual add] + RMSNorm forward -> normal (BFP8/BF16), optional x_out (BF16), optional inv_rms (BF16).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    constexpr uint32_t cb_x = 0, cb_dx = 1, cb_ones = 2, cb_xbuf = 3, cb_sq = 4, cb_stat = 5;
    constexpr uint32_t cb_norm_out = 16, cb_x_out = 17, cb_scale_out = 18;

    constexpr uint32_t width = get_compile_time_arg_val(0);
    constexpr uint32_t block = get_compile_time_arg_val(1);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(2);
    constexpr uint32_t mean_bits = get_compile_time_arg_val(3);
    constexpr bool has_residual = get_compile_time_arg_val(4);
    constexpr bool emit_scale = get_compile_time_arg_val(5);
    static_assert(width % block == 0);

    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    compute_kernel_hw_startup(cb_x, cb_x, cb_norm_out);
    cb_wait_front(cb_ones, 1);

    constexpr uint32_t src_cb = has_residual ? cb_xbuf : cb_x;

    for (uint32_t row = 0; row < count; ++row) {
        if constexpr (has_residual) {
            cb_wait_front(cb_x, width);
            cb_wait_front(cb_dx, width);
            cb_reserve_back(cb_xbuf, width);
            reconfig_data_format(cb_x, cb_dx);
            binary_tiles_init<true, EltwiseBinaryType::ELWADD>(cb_x, cb_dx, false);
            pack_reconfig_data_format(cb_xbuf);
            for (uint32_t j = 0; j < width; j += block) {
                cb_reserve_back(cb_x_out, block);
                tile_regs_acquire();
                for (uint32_t i = 0; i < block; ++i) {
                    add_tiles(cb_x, cb_dx, j + i, j + i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < block; ++i) {
                    pack_tile(i, cb_xbuf);
                    pack_tile(i, cb_x_out);
                }
                tile_regs_release();
                cb_push_back(cb_x_out, block);
            }
            cb_push_back(cb_xbuf, width);
            cb_pop_front(cb_x, width);
            cb_pop_front(cb_dx, width);
        }

        cb_wait_front(src_cb, width);
        cb_reserve_back(cb_sq, 1);
        reconfig_data_format(src_cb, src_cb);
        binary_tiles_init<true, EltwiseBinaryType::ELWMUL>(src_cb, src_cb, true);
        tile_regs_acquire();
        for (uint32_t j = 0; j < width; ++j) {
            mul_tiles(src_cb, src_cb, j, j, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_sq);
        pack_tile(0, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, 1);

        cb_wait_front(cb_sq, 1);
        cb_reserve_back(cb_stat, 1);
        if constexpr (emit_scale) {
            cb_reserve_back(cb_scale_out, 1);
        }
        reconfig_data_format(cb_ones, cb_sq);
        matmul_init(cb_sq, cb_ones, 0);
        tile_regs_acquire();
        matmul_tiles(cb_sq, cb_ones, 0, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, mean_bits);
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_stat);
        pack_tile(0, cb_stat);
        if constexpr (emit_scale) {
            pack_tile(0, cb_scale_out);
            cb_push_back(cb_scale_out, 1);
        }
        tile_regs_release();
        cb_push_back(cb_stat, 1);
        cb_pop_front(cb_sq, 1);

        cb_wait_front(cb_stat, 1);
        reconfig_data_format(src_cb, cb_stat);
        binary_tiles_init<true, EltwiseBinaryType::ELWMUL>(src_cb, cb_stat, false);
        pack_reconfig_data_format(cb_norm_out);
        for (uint32_t j = 0; j < width; j += block) {
            cb_reserve_back(cb_norm_out, block);
            tile_regs_acquire();
            for (uint32_t i = 0; i < block; ++i) {
                mul_tiles(src_cb, cb_stat, j + i, 0, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < block; ++i) {
                pack_tile(i, cb_norm_out);
            }
            tile_regs_release();
            cb_push_back(cb_norm_out, block);
        }
        cb_pop_front(cb_stat, 1);
        cb_pop_front(src_cb, width);
    }
}
