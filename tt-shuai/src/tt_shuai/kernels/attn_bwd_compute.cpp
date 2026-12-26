// Fused 64-token, 32-dim Multi-Head Attention backward: recomputes P in L1 and outputs (dV, dQ, dK).

#include "attn_64x32.hpp"

// Transposes a 64x64 matrix per unit: [00, 01, 10, 11] -> [00^T, 10^T, 01^T, 11^T].
inline void turn(uint32_t units, uint32_t cb_in, uint32_t cb_out) {
    cb_reserve_back(cb_out, 4 * units);
    reconfig_data_format_srca(cb_in);
    pack_reconfig_data_format(cb_out);
    transpose_init(cb_in);
    for (uint32_t u = 0; u < units; ++u) {
        tile_regs_acquire();
        transpose_tile(cb_in, 4 * u, 0);
        transpose_tile(cb_in, 4 * u + 2, 1);
        transpose_tile(cb_in, 4 * u + 1, 2);
        transpose_tile(cb_in, 4 * u + 3, 3);
        pack_tiles<4>(cb_out);
    }
    cb_push_back(cb_out, 4 * units);
}

void kernel_main() {
    constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_do = 3, cb_ones = 4;
    constexpr uint32_t cb_s = 5, cb_max = 6, cb_e = 7, cb_ps = 8, cb_invz = 9, cb_p = 10;
    constexpr uint32_t cb_trans = 11, cb_dp = 12, cb_tmp = 13, cb_u = 14, cb_ds = 15;
    constexpr uint32_t cb_dv_out = 16, cb_dq_out = 17, cb_dk_out = 18, cb_diff = 19;

    constexpr uint32_t exp_bits = get_compile_time_arg_val(0);
    constexpr uint32_t batch = get_compile_time_arg_val(1);
    constexpr uint32_t scale_bits = get_compile_time_arg_val(2);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    compute_kernel_hw_startup(cb_q, cb_k, cb_dv_out);
    cb_wait_front(cb_ones, 1);

    for (uint32_t done = 0; done < count; done += batch) {
        const uint32_t units = count - done < batch ? count - done : batch;
        cb_wait_front(cb_q, 2 * units);
        cb_wait_front(cb_k, 2 * units);
        cb_wait_front(cb_v, 2 * units);
        cb_wait_front(cb_do, 2 * units);

        // 1. P and P * scale
        compute_softmax_64x64<true>(
            units, cb_q, cb_k, cb_ones, cb_s, cb_max, cb_e, cb_invz, cb_p, exp_bits, cb_ps, scale_bits);
        cb_wait_front(cb_p, 4 * units);
        cb_wait_front(cb_ps, 4 * units);

        // 2. dV = P^T @ dO
        turn(units, cb_p, cb_trans);
        cb_wait_front(cb_trans, 4 * units);
        mix(units, cb_trans, cb_do, cb_dv_out);
        cb_pop_front(cb_trans, 4 * units);

        // 3. dP = dO @ V^T
        cb_reserve_back(cb_dp, 4 * units);
        reconfig_data_format(cb_v, cb_do);
        pack_reconfig_data_format(cb_dp);
        matmul_init(cb_do, cb_v, 1);
        for (uint32_t u = 0; u < units; ++u) {
            tile_regs_acquire();
            matmul_tiles(cb_do, cb_v, 2 * u, 2 * u, 0);
            matmul_tiles(cb_do, cb_v, 2 * u, 2 * u + 1, 1);
            matmul_tiles(cb_do, cb_v, 2 * u + 1, 2 * u, 2);
            matmul_tiles(cb_do, cb_v, 2 * u + 1, 2 * u + 1, 3);
            pack_tiles<4>(cb_dp);
        }
        cb_push_back(cb_dp, 4 * units);
        cb_wait_front(cb_dp, 4 * units);

        // 4. dS = (dP - row_sum(dP * P)) * P * scale
        cb_reserve_back(cb_tmp, 2 * units);
        reconfig_data_format(cb_dp, cb_p);
        pack_reconfig_data_format(cb_tmp);
        exact_mul_init<BroadcastType::NONE>(cb_dp, cb_p, true);
        for (uint32_t u = 0; u < units; ++u) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                exact_mul<BroadcastType::NONE>(cb_dp, cb_p, 4 * u + i, 4 * u + i, i / 2);
            }
            pack_tiles<2>(cb_tmp);
        }
        cb_push_back(cb_tmp, 2 * units);
        cb_wait_front(cb_tmp, 2 * units);

        cb_reserve_back(cb_u, 2 * units);
        reconfig_data_format(cb_ones, cb_tmp);
        pack_reconfig_data_format(cb_u);
        matmul_init(cb_tmp, cb_ones, 0);
        for (uint32_t u = 0; u < units; ++u) {
            tile_regs_acquire();
            matmul_tiles(cb_tmp, cb_ones, 2 * u, 0, 0);
            matmul_tiles(cb_tmp, cb_ones, 2 * u + 1, 0, 1);
            pack_tiles<2>(cb_u);
        }
        cb_push_back(cb_u, 2 * units);
        cb_pop_front(cb_tmp, 2 * units);
        cb_wait_front(cb_u, 2 * units);

        cb_reserve_back(cb_diff, 4 * units);
        reconfig_data_format(cb_dp, cb_u);
        pack_reconfig_data_format(cb_diff);
        binary_tiles_init<true, EltwiseBinaryType::ELWSUB>(cb_dp, cb_u, false);
        for (uint32_t u = 0; u < units; ++u) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                sub_tiles(cb_dp, cb_u, 4 * u + i, 2 * u + i / 2, i);
            }
            pack_tiles<4>(cb_diff);
        }
        cb_push_back(cb_diff, 4 * units);
        cb_pop_front(cb_u, 2 * units);
        cb_pop_front(cb_dp, 4 * units);
        cb_pop_front(cb_p, 4 * units);
        cb_wait_front(cb_diff, 4 * units);

        cb_reserve_back(cb_ds, 4 * units);
        reconfig_data_format(cb_diff, cb_ps);
        pack_reconfig_data_format(cb_ds);
        exact_mul_init<BroadcastType::NONE>(cb_diff, cb_ps, false);
        for (uint32_t u = 0; u < units; ++u) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                exact_mul<BroadcastType::NONE>(cb_diff, cb_ps, 4 * u + i, 4 * u + i, i);
            }
            pack_tiles<4>(cb_ds);
        }
        cb_push_back(cb_ds, 4 * units);
        cb_pop_front(cb_diff, 4 * units);
        cb_pop_front(cb_ps, 4 * units);
        cb_wait_front(cb_ds, 4 * units);

        // 5. dQ = dS @ K and dK = dS^T @ Q
        mix(units, cb_ds, cb_k, cb_dq_out);
        turn(units, cb_ds, cb_trans);
        cb_pop_front(cb_ds, 4 * units);
        cb_wait_front(cb_trans, 4 * units);
        mix(units, cb_trans, cb_q, cb_dk_out);
        cb_pop_front(cb_trans, 4 * units);

        cb_pop_front(cb_q, 2 * units);
        cb_pop_front(cb_k, 2 * units);
        cb_pop_front(cb_v, 2 * units);
        cb_pop_front(cb_do, 2 * units);
    }
}
