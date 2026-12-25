// Fused 64-token, 32-dim Multi-Head Attention forward: O = softmax(Q @ K^T * scale) @ V.

#include "attn_64x32.hpp"

void kernel_main() {
    constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_ones = 3;
    constexpr uint32_t cb_s = 4, cb_max = 5, cb_e = 6, cb_esum = 7, cb_invz = 8, cb_p = 9;
    constexpr uint32_t cb_out = 16;

    constexpr uint32_t scale_bits = get_compile_time_arg_val(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    compute_kernel_hw_startup(cb_q, cb_k, cb_out);
    cb_wait_front(cb_ones, 1);

    for (uint32_t unit = 0; unit < count; ++unit) {
        cb_wait_front(cb_q, 2);
        cb_wait_front(cb_k, 2);
        cb_wait_front(cb_v, 2);

        compute_softmax_64x64(cb_q, cb_k, cb_ones, cb_s, cb_max, cb_e, cb_esum, cb_invz, cb_p, scale_bits);

        // O = P @ V (2 tiles)
        cb_wait_front(cb_p, 4);
        cb_reserve_back(cb_out, 2);
        reconfig_data_format(cb_v, cb_p);
        matmul_init(cb_p, cb_v, 0);
        tile_regs_acquire();
        matmul_tiles(cb_p, cb_v, 0, 0, 0);
        matmul_tiles(cb_p, cb_v, 1, 1, 0);
        matmul_tiles(cb_p, cb_v, 2, 0, 1);
        matmul_tiles(cb_p, cb_v, 3, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        pack_tile(1, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 2);

        cb_pop_front(cb_p, 4);
        cb_pop_front(cb_q, 2);
        cb_pop_front(cb_k, 2);
        cb_pop_front(cb_v, 2);
    }
}
