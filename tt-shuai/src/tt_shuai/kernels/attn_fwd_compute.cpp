// Fused 64-token, 32-dim Multi-Head Attention forward: O = softmax(Q @ K^T * scale) @ V.

#include "attn_64x32.hpp"

void kernel_main() {
    constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_ones = 3;
    constexpr uint32_t cb_s = 4, cb_max = 5, cb_e = 6, cb_invz = 8, cb_p = 9;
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

        compute_softmax_64x64<false>(
            units, cb_q, cb_k, cb_ones, cb_s, cb_max, cb_e, cb_invz, cb_p, exp_bits);
        cb_wait_front(cb_p, 4 * units);
        mix(units, cb_p, cb_v, cb_out);

        cb_pop_front(cb_p, 4 * units);
        cb_pop_front(cb_q, 2 * units);
        cb_pop_front(cb_k, 2 * units);
        cb_pop_front(cb_v, 2 * units);
    }
}
