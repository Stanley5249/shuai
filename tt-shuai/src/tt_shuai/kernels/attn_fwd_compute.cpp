// Fused 64-token, 32-dim Multi-Head Attention forward: O = softmax(Q @ K^T * scale) @ V.

#include "attn_64x32.hpp"

void kernel_main() {
    constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_ones = 3;
    constexpr uint32_t cb_e = 4, cb_invz = 5, cb_sum = 6;
    constexpr uint32_t cb_out = 16;

    constexpr uint32_t exp_bits = get_compile_time_arg_val(0);
    constexpr uint32_t batch = get_compile_time_arg_val(1);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    compute_kernel_hw_startup(cb_q, cb_k, cb_out);
    cb_wait_front(cb_ones, 1);

    for (uint32_t done = 0; done < count; done += batch) {
        const uint32_t units = count - done < batch ? count - done : batch;
        cb_wait_front(cb_q, 2 * units);
        cb_wait_front(cb_k, 2 * units);
        cb_wait_front(cb_v, 2 * units);

        compute_shares(units, cb_q, cb_k, cb_ones, cb_e, cb_invz, exp_bits);

        // Dividing the output instead of the weights takes half of the tiles.
        mix(units, cb_e, cb_v, cb_sum);
        cb_wait_front(cb_sum, 2 * units);
        cb_reserve_back(cb_out, 2 * units);
        reconfig_data_format(cb_sum, cb_invz);
        pack_reconfig_data_format(cb_out);
        exact_mul_init<BroadcastType::COL>(cb_sum, cb_invz, false);
        for (uint32_t u = 0; u < units; ++u) {
            tile_regs_acquire();
            exact_mul<BroadcastType::COL>(cb_sum, cb_invz, 2 * u, 2 * u, 0);
            exact_mul<BroadcastType::COL>(cb_sum, cb_invz, 2 * u + 1, 2 * u + 1, 1);
            pack_tiles<2>(cb_out);
        }
        cb_push_back(cb_out, 2 * units);

        cb_pop_front(cb_sum, 2 * units);
        cb_pop_front(cb_e, 4 * units);
        cb_pop_front(cb_invz, 2 * units);
        cb_pop_front(cb_q, 2 * units);
        cb_pop_front(cb_k, 2 * units);
        cb_pop_front(cb_v, 2 * units);
    }
}
