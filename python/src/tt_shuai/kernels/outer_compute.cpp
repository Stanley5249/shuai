// Computes X_slice^T @ G_slice and then adds up the tiles of the sum that this core owns.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/transpose.h"

constexpr uint32_t cb_x = 0, cb_g = 1, cb_xt = 2, cb_parts = 3, cb_part = 16, cb_out = 17;
constexpr uint32_t M_t = get_compile_time_arg_val(0);
constexpr uint32_t N_t = get_compile_time_arg_val(1);
constexpr uint32_t wide = get_compile_time_arg_val(2);
constexpr uint32_t slots = get_compile_time_arg_val(3);

inline void multiply(uint32_t k_count) {
    // The tiles of one column of x end up side by side, as matmul_block_k reads them.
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
                pack_tile<true>(i, cb_xt, (m + i) * k_count + k);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_x, M_t);
    }
    cb_push_back(cb_xt, xt_total);

    const uint32_t g_total = k_count * N_t;
    cb_wait_front(cb_xt, xt_total);
    cb_wait_front(cb_g, g_total);

    reconfig_data_format(cb_g, cb_xt);
    matmul_block_init(cb_xt, cb_g, 0, wide, 1, k_count);
    pack_reconfig_data_format(cb_part);
    // Cores start at different places, so that they do not all send to one owner at a time.
    constexpr uint32_t blocks = M_t * N_t / wide;
    uint32_t block = get_arg_val<uint32_t>(2) % blocks;
    for (uint32_t count = 0; count < blocks; ++count) {
        const uint32_t m = block * wide / N_t, n = block * wide % N_t;
        cb_reserve_back(cb_part, wide);
        tile_regs_acquire();
        matmul_block_k(cb_xt, cb_g, m * k_count, n, 0, 0, wide, 1, k_count, k_count, N_t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < wide; ++i) {
            pack_tile(i, cb_part);
        }
        tile_regs_release();
        cb_push_back(cb_part, wide);
        block = block + 1 == blocks ? 0 : block + 1;
    }
    cb_pop_front(cb_xt, xt_total);
    cb_pop_front(cb_g, g_total);
}

void kernel_main() {
    const uint32_t k_count = get_arg_val<uint32_t>(1);
    const uint32_t owned = get_arg_val<uint32_t>(3);

    compute_kernel_hw_startup(cb_x, cb_g, cb_xt);
    if (k_count != 0) {
        multiply(k_count);
    }
    if (owned == 0) {
        return;
    }

    cb_wait_front(cb_parts, owned * slots);
    reconfig_data_format(cb_parts, cb_parts);
    binary_tiles_init<true, EltwiseBinaryType::ELWADD>(cb_parts, cb_parts, true);
    pack_reconfig_data_format(cb_out);
    cb_reserve_back(cb_out, owned);
    for (uint32_t tile = 0; tile < owned; ++tile) {
        tile_regs_acquire();
        for (uint32_t slot = 0; slot < slots; slot += 2) {
            add_tiles(cb_parts, cb_parts, tile * slots + slot, tile * slots + slot + 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    cb_push_back(cb_out, owned);
    cb_pop_front(cb_parts, owned * slots);
}
