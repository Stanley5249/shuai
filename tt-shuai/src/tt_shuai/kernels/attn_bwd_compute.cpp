// Fused 64-token, 32-dim Multi-Head Attention backward: recomputes P in L1 and outputs (dV, dQ, dK).

#include "attn_64x32.hpp"

void kernel_main() {
    constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_do = 3, cb_ones = 4;
    constexpr uint32_t cb_s = 5, cb_max = 6, cb_e = 7, cb_esum = 8, cb_invz = 9, cb_p = 10;
    constexpr uint32_t cb_trans = 11, cb_dp = 12, cb_tmp = 13, cb_u = 14, cb_ds = 15;
    constexpr uint32_t cb_dv_out = 16, cb_dq_out = 17, cb_dk_out = 18;

    constexpr uint32_t scale_bits = get_compile_time_arg_val(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    compute_kernel_hw_startup(cb_q, cb_k, cb_dv_out);
    cb_wait_front(cb_ones, 1);

    for (uint32_t unit = 0; unit < count; ++unit) {
        cb_wait_front(cb_q, 2);
        cb_wait_front(cb_k, 2);
        cb_wait_front(cb_v, 2);
        cb_wait_front(cb_do, 2);

        // 1. Recompute P [P_00, P_01, P_10, P_11] in L1
        compute_softmax_64x64(cb_q, cb_k, cb_ones, cb_s, cb_max, cb_e, cb_esum, cb_invz, cb_p, scale_bits);
        cb_wait_front(cb_p, 4);

        // 2. P^T in tile-transposed layout: [P_00^T, P_10^T, P_01^T, P_11^T]
        cb_reserve_back(cb_trans, 4);
        reconfig_data_format_srca(cb_p);
        transpose_init(cb_p);
        tile_regs_acquire();
        transpose_tile(cb_p, 0, 0);
        transpose_tile(cb_p, 2, 1);
        transpose_tile(cb_p, 1, 2);
        transpose_tile(cb_p, 3, 3);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_trans);
        for (uint32_t i = 0; i < 4; ++i) {
            pack_tile(i, cb_trans);
        }
        tile_regs_release();
        cb_push_back(cb_trans, 4);

        // 3. dV = P^T @ dO (2 tiles)
        cb_wait_front(cb_trans, 4);
        cb_reserve_back(cb_dv_out, 2);
        reconfig_data_format(cb_do, cb_trans);
        matmul_init(cb_trans, cb_do, 0);
        tile_regs_acquire();
        matmul_tiles(cb_trans, cb_do, 0, 0, 0);
        matmul_tiles(cb_trans, cb_do, 1, 1, 0);
        matmul_tiles(cb_trans, cb_do, 2, 0, 1);
        matmul_tiles(cb_trans, cb_do, 3, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_dv_out);
        pack_tile(0, cb_dv_out);
        pack_tile(1, cb_dv_out);
        tile_regs_release();
        cb_push_back(cb_dv_out, 2);
        cb_pop_front(cb_trans, 4);

        // 4. dP = dO @ V^T (4 tiles)
        cb_reserve_back(cb_dp, 4);
        reconfig_data_format(cb_v, cb_do);
        matmul_init(cb_do, cb_v, 1);
        tile_regs_acquire();
        matmul_tiles(cb_do, cb_v, 0, 0, 0);
        matmul_tiles(cb_do, cb_v, 0, 1, 1);
        matmul_tiles(cb_do, cb_v, 1, 0, 2);
        matmul_tiles(cb_do, cb_v, 1, 1, 3);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_dp);
        for (uint32_t i = 0; i < 4; ++i) {
            pack_tile(i, cb_dp);
        }
        tile_regs_release();
        cb_push_back(cb_dp, 4);
        cb_wait_front(cb_dp, 4);

        // 5. dS = (dP - row_sum(dP * P)) * P * scale (batched over r = 0, 1)
        // 5a. tmp_0, tmp_1 = dP_r0 * P_r0 + dP_r1 * P_r1
        cb_reserve_back(cb_tmp, 2);
        reconfig_data_format(cb_dp, cb_p);
        binary_tiles_init<true, EltwiseBinaryType::ELWMUL>(cb_dp, cb_p, true);
        tile_regs_acquire();
        mul_tiles(cb_dp, cb_p, 0, 0, 0);
        mul_tiles(cb_dp, cb_p, 1, 1, 0);
        mul_tiles(cb_dp, cb_p, 2, 2, 1);
        mul_tiles(cb_dp, cb_p, 3, 3, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_tmp);
        pack_tile(0, cb_tmp);
        pack_tile(1, cb_tmp);
        tile_regs_release();
        cb_push_back(cb_tmp, 2);

        // 5b. u_0, u_1 = tmp @ ones (broadcast row sums)
        cb_wait_front(cb_tmp, 2);
        cb_reserve_back(cb_u, 2);
        reconfig_data_format(cb_ones, cb_tmp);
        matmul_init(cb_tmp, cb_ones, 0);
        tile_regs_acquire();
        matmul_tiles(cb_tmp, cb_ones, 0, 0, 0);
        matmul_tiles(cb_tmp, cb_ones, 1, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_u);
        pack_tile(0, cb_u);
        pack_tile(1, cb_u);
        tile_regs_release();
        cb_push_back(cb_u, 2);
        cb_pop_front(cb_tmp, 2);

        // 5c. dS_rc = (dP_rc - u_r) * P_rc * scale
        cb_wait_front(cb_u, 2);
        cb_reserve_back(cb_ds, 4);
        pack_reconfig_data_format(cb_ds);
        for (uint32_t r = 0; r < 2; ++r) {
            reconfig_data_format(cb_dp, cb_u);
            binary_tiles_init<true, EltwiseBinaryType::ELWSUB>(cb_dp, cb_u, false);
            tile_regs_acquire();
            sub_tiles(cb_dp, cb_u, 2 * r + 0, r, 0);
            sub_tiles(cb_dp, cb_u, 2 * r + 1, r, 1);
            reconfig_data_format_srca(cb_p);
            copy_init(cb_p);
            copy_tile(cb_p, 2 * r + 0, 2);
            copy_tile(cb_p, 2 * r + 1, 3);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 3, 1);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, scale_bits);
            mul_unary_tile(1, scale_bits);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_ds);
            pack_tile(1, cb_ds);
            tile_regs_release();
        }
        cb_push_back(cb_ds, 4);
        cb_pop_front(cb_u, 2);
        cb_pop_front(cb_dp, 4);
        cb_pop_front(cb_p, 4);
        cb_wait_front(cb_ds, 4);

        // 6. dQ = dS @ K (2 tiles)
        cb_reserve_back(cb_dq_out, 2);
        reconfig_data_format(cb_k, cb_ds);
        matmul_init(cb_ds, cb_k, 0);
        tile_regs_acquire();
        matmul_tiles(cb_ds, cb_k, 0, 0, 0);
        matmul_tiles(cb_ds, cb_k, 1, 1, 0);
        matmul_tiles(cb_ds, cb_k, 2, 0, 1);
        matmul_tiles(cb_ds, cb_k, 3, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_dq_out);
        pack_tile(0, cb_dq_out);
        pack_tile(1, cb_dq_out);
        tile_regs_release();
        cb_push_back(cb_dq_out, 2);

        // 7. dS^T = [dS_00^T, dS_10^T, dS_01^T, dS_11^T]
        cb_reserve_back(cb_trans, 4);
        reconfig_data_format_srca(cb_ds);
        transpose_init(cb_ds);
        tile_regs_acquire();
        transpose_tile(cb_ds, 0, 0);
        transpose_tile(cb_ds, 2, 1);
        transpose_tile(cb_ds, 1, 2);
        transpose_tile(cb_ds, 3, 3);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_trans);
        for (uint32_t i = 0; i < 4; ++i) {
            pack_tile(i, cb_trans);
        }
        tile_regs_release();
        cb_push_back(cb_trans, 4);
        cb_pop_front(cb_ds, 4);

        // 8. dK = dS^T @ Q (2 tiles)
        cb_wait_front(cb_trans, 4);
        cb_reserve_back(cb_dk_out, 2);
        reconfig_data_format(cb_q, cb_trans);
        matmul_init(cb_trans, cb_q, 0);
        tile_regs_acquire();
        matmul_tiles(cb_trans, cb_q, 0, 0, 0);
        matmul_tiles(cb_trans, cb_q, 1, 1, 0);
        matmul_tiles(cb_trans, cb_q, 2, 0, 1);
        matmul_tiles(cb_trans, cb_q, 3, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_dk_out);
        pack_tile(0, cb_dk_out);
        pack_tile(1, cb_dk_out);
        tile_regs_release();
        cb_push_back(cb_dk_out, 2);
        cb_pop_front(cb_trans, 4);

        cb_pop_front(cb_q, 2);
        cb_pop_front(cb_k, 2);
        cb_pop_front(cb_v, 2);
        cb_pop_front(cb_do, 2);
    }
}
