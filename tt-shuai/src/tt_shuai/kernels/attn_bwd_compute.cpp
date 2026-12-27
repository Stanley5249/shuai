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
    constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_do = 3, cb_const = 4;
    constexpr uint32_t cb_e = 5, cb_invz = 6, cb_p = 7, cb_trans = 8, cb_scaled = 9;
    constexpr uint32_t cb_dp = 10, cb_tmp = 11, cb_u = 12, cb_ds = 13;
    constexpr uint32_t cb_dv_out = 16, cb_dq_out = 17, cb_dk_out = 18;
    // Tiles of `cb_const`, each with one number.
    constexpr uint32_t ONE = 0, MINUS_ONE = 1, SCALE = 2;

    constexpr uint32_t exp_bits = get_compile_time_arg_val(0);
    constexpr uint32_t batch = get_compile_time_arg_val(1);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    compute_kernel_hw_startup(cb_q, cb_k, cb_dv_out);
    cb_wait_front(cb_const, 3);

    for (uint32_t done = 0; done < count; done += batch) {
        const uint32_t units = count - done < batch ? count - done : batch;
        cb_wait_front(cb_q, 2 * units);
        cb_wait_front(cb_k, 2 * units);
        cb_wait_front(cb_v, 2 * units);
        cb_wait_front(cb_do, 2 * units);

        // 1. P = E / Z
        static_assert(ONE == 0);
        compute_shares(units, cb_q, cb_k, cb_const, cb_e, cb_invz, exp_bits);
        cb_reserve_back(cb_p, 4 * units);
        reconfig_data_format(cb_e, cb_invz);
        pack_reconfig_data_format(cb_p);
        exact_mul_init<BroadcastType::COL>(cb_e, cb_invz, false);
        for (uint32_t u = 0; u < units; ++u) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                exact_mul<BroadcastType::COL>(cb_e, cb_invz, 4 * u + i, 2 * u + i / 2, i);
            }
            pack_tiles<4>(cb_p);
        }
        cb_push_back(cb_p, 4 * units);
        cb_pop_front(cb_e, 4 * units);
        cb_pop_front(cb_invz, 2 * units);
        cb_wait_front(cb_p, 4 * units);

        // 2. dV = P^T @ dO
        turn(units, cb_p, cb_trans);
        cb_wait_front(cb_trans, 4 * units);
        mix(units, cb_trans, cb_do, cb_dv_out);
        cb_pop_front(cb_trans, 4 * units);

        // 3. dP = scale * dO @ V^T, with the scale of dS already here because dO has fewer tiles
        cb_reserve_back(cb_scaled, 2 * units);
        reconfig_data_format(cb_do, cb_const);
        pack_reconfig_data_format(cb_scaled);
        exact_mul_init<BroadcastType::NONE>(cb_do, cb_const, false);
        for (uint32_t u = 0; u < units; ++u) {
            tile_regs_acquire();
            exact_mul<BroadcastType::NONE>(cb_do, cb_const, 2 * u, SCALE, 0);
            exact_mul<BroadcastType::NONE>(cb_do, cb_const, 2 * u + 1, SCALE, 1);
            pack_tiles<2>(cb_scaled);
        }
        cb_push_back(cb_scaled, 2 * units);
        cb_wait_front(cb_scaled, 2 * units);

        cb_reserve_back(cb_dp, 4 * units);
        reconfig_data_format(cb_v, cb_scaled);
        pack_reconfig_data_format(cb_dp);
        matmul_block_init(cb_scaled, cb_v, 1, 2, 2, 1);
        for (uint32_t u = 0; u < units; ++u) {
            tile_regs_acquire();
            matmul_block(cb_scaled, cb_v, 2 * u, 2 * u, 0, 1, 2, 2, 1);
            pack_tiles<4>(cb_dp);
        }
        cb_push_back(cb_dp, 4 * units);
        cb_pop_front(cb_scaled, 2 * units);
        cb_wait_front(cb_dp, 4 * units);

        // 4. dS = dP * P + u * P, where u = -row_sum(dP * P)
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
        reconfig_data_format(cb_const, cb_tmp);
        pack_reconfig_data_format(cb_u);
        matmul_block_init(cb_tmp, cb_const, 0, 1, 2, 1);
        for (uint32_t u = 0; u < units; ++u) {
            tile_regs_acquire();
            matmul_block(cb_tmp, cb_const, 2 * u, MINUS_ONE, 0, 0, 1, 2, 1);
            pack_tiles<2>(cb_u);
        }
        cb_push_back(cb_u, 2 * units);
        cb_pop_front(cb_tmp, 2 * units);
        cb_wait_front(cb_u, 2 * units);

        cb_reserve_back(cb_ds, 4 * units);
        reconfig_data_format(cb_dp, cb_p);
        pack_reconfig_data_format(cb_ds);
        exact_mul_init<BroadcastType::NONE>(cb_dp, cb_p, true);
        for (uint32_t u = 0; u < units; ++u) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                exact_mul<BroadcastType::NONE>(cb_dp, cb_p, 4 * u + i, 4 * u + i, i);
                exact_mul<BroadcastType::NONE>(cb_u, cb_p, 2 * u + i / 2, 4 * u + i, i);
            }
            pack_tiles<4>(cb_ds);
        }
        cb_push_back(cb_ds, 4 * units);
        cb_pop_front(cb_u, 2 * units);
        cb_pop_front(cb_dp, 4 * units);
        cb_pop_front(cb_p, 4 * units);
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
