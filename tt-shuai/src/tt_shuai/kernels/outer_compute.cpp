// L1-resident K-split outer product: computes X_slice^T @ G_slice with FP32 destination accumulation.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/transpose.h"

void kernel_main() {
    constexpr uint32_t cb_x = 0, cb_g = 1, cb_xt = 2, cb_out = 16;
    constexpr uint32_t M_t = get_compile_time_arg_val(0);
    constexpr uint32_t N_t = get_compile_time_arg_val(1);
    constexpr uint32_t sub_m = get_compile_time_arg_val(2);
    constexpr uint32_t sub_n = get_compile_time_arg_val(3);
    constexpr uint32_t sub_tiles = sub_m * sub_n;
    static_assert(M_t % sub_m == 0);
    static_assert(N_t % sub_n == 0);
    static_assert(sub_tiles <= 4);

    const uint32_t k_count = get_arg_val<uint32_t>(1);
    if (k_count == 0) {
        return;
    }

    compute_kernel_hw_startup(cb_x, cb_g, cb_xt);

    // 1. Transpose all k_count tile-rows of x into L1 buffer `cb_xt` (layout: k * M_t + m).
    const uint32_t xt_total = k_count * M_t;
    cb_reserve_back(cb_xt, xt_total);
    reconfig_data_format_srca(cb_x);
    transpose_init(cb_x);
    pack_reconfig_data_format(cb_xt);
    for (uint32_t k = 0; k < k_count; ++k) {
        cb_wait_front(cb_x, M_t);
        for (uint32_t m = 0; m < M_t; m += 4) {
            const uint32_t chunk = (M_t - m < 4) ? (M_t - m) : 4;
            tile_regs_acquire();
            for (uint32_t i = 0; i < chunk; ++i) {
                transpose_tile(cb_x, m + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < chunk; ++i) {
                pack_tile(i, cb_xt);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_x, M_t);
    }
    cb_push_back(cb_xt, xt_total);

    // 2. Compute all [M_t, N_t] output tiles purely from L1 (cb_xt and cb_g).
    const uint32_t g_total = k_count * N_t;
    cb_wait_front(cb_xt, xt_total);
    cb_wait_front(cb_g, g_total);

    reconfig_data_format(cb_g, cb_xt);
    matmul_init(cb_xt, cb_g, 0);
    pack_reconfig_data_format(cb_out);

    for (uint32_t m0 = 0; m0 < M_t; m0 += sub_m) {
        for (uint32_t n0 = 0; n0 < N_t; n0 += sub_n) {
            cb_reserve_back(cb_out, sub_tiles);
            tile_regs_acquire();
            for (uint32_t k = 0; k < k_count; ++k) {
                const uint32_t x_base = k * M_t + m0;
                const uint32_t g_base = k * N_t + n0;
                for (uint32_t dm = 0; dm < sub_m; ++dm) {
                    for (uint32_t dn = 0; dn < sub_n; ++dn) {
                        matmul_tiles(cb_xt, cb_g, x_base + dm, g_base + dn, dm * sub_n + dn);
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < sub_tiles; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, sub_tiles);
        }
    }

    cb_pop_front(cb_xt, xt_total);
    cb_pop_front(cb_g, g_total);
}
