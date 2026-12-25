// Fused RMSNorm backward + optional residual gradient add:
//   out = grad * inv_rms + normal * (-mean_row(normal * grad) * inv_rms) [+ residual]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

inline void mul_acc_init(uint32_t cb_a, uint32_t cb_b) {
    reconfig_data_format(cb_a, cb_b);
    binary_tiles_init<true, EltwiseBinaryType::ELWMUL>(cb_a, cb_b, true);
}

void kernel_main() {
    constexpr uint32_t cb_normal = 0, cb_grad = 1, cb_inv_rms = 2, cb_res = 3, cb_ones = 4;
    constexpr uint32_t cb_dot = 5, cb_neg_coeff = 6, cb_out = 16;

    constexpr uint32_t width = get_compile_time_arg_val(0);
    constexpr uint32_t block = get_compile_time_arg_val(1);
    constexpr uint32_t neg_mean_bits = get_compile_time_arg_val(2);
    constexpr bool has_residual = get_compile_time_arg_val(3);
    static_assert(width % block == 0);

    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    compute_kernel_hw_startup(cb_normal, cb_grad, cb_out);
    cb_wait_front(cb_ones, 1);

    for (uint32_t row = 0; row < count; ++row) {
        cb_wait_front(cb_normal, width);
        cb_wait_front(cb_grad, width);
        cb_wait_front(cb_inv_rms, 1);

        // 1. dot = sum_j (normal_j * grad_j)
        cb_reserve_back(cb_dot, 1);
        mul_acc_init(cb_normal, cb_grad);
        tile_regs_acquire();
        for (uint32_t j = 0; j < width; ++j) {
            mul_tiles(cb_normal, cb_grad, j, j, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_dot);
        pack_tile(0, cb_dot);
        tile_regs_release();
        cb_push_back(cb_dot, 1);

        // 2. neg_coeff = -mean_row(normal * grad) * inv_rms
        cb_wait_front(cb_dot, 1);
        cb_reserve_back(cb_neg_coeff, 1);
        reconfig_data_format(cb_ones, cb_dot);
        matmul_init(cb_dot, cb_ones, 0);
        tile_regs_acquire();
        matmul_tiles(cb_dot, cb_ones, 0, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, neg_mean_bits);
        reconfig_data_format_srca(cb_inv_rms);
        copy_init(cb_inv_rms);
        copy_tile(cb_inv_rms, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_neg_coeff);
        pack_tile(0, cb_neg_coeff);
        tile_regs_release();
        cb_push_back(cb_neg_coeff, 1);
        cb_pop_front(cb_dot, 1);

        // 3. out = grad * inv_rms + normal * neg_coeff [+ residual]
        cb_wait_front(cb_neg_coeff, 1);
        pack_reconfig_data_format(cb_out);
        for (uint32_t j = 0; j < width; j += block) {
            cb_reserve_back(cb_out, block);
            tile_regs_acquire();
            mul_acc_init(cb_grad, cb_inv_rms);
            for (uint32_t i = 0; i < block; ++i) {
                mul_tiles(cb_grad, cb_inv_rms, j + i, 0, i);
            }
            mul_acc_init(cb_normal, cb_neg_coeff);
            for (uint32_t i = 0; i < block; ++i) {
                mul_tiles(cb_normal, cb_neg_coeff, j + i, 0, i);
            }
            if constexpr (has_residual) {
                cb_wait_front(cb_res, block);
                mul_acc_init(cb_res, cb_ones);
                for (uint32_t i = 0; i < block; ++i) {
                    mul_tiles(cb_res, cb_ones, i, 0, i);
                }
                cb_pop_front(cb_res, block);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < block; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, block);
        }

        cb_pop_front(cb_neg_coeff, 1);
        cb_pop_front(cb_inv_rms, 1);
        cb_pop_front(cb_grad, width);
        cb_pop_front(cb_normal, width);
    }
}
