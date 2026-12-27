// Fused RMSNorm backward + optional residual gradient add:
//   out = grad * inv_rms + normal * (-mean_row(normal * grad) * inv_rms) [+ residual]

#include "rms_norm.hpp"

constexpr uint32_t cb_normal = 0, cb_grad = 1, cb_inv_rms = 2, cb_res = 3, cb_ones = 4;
constexpr uint32_t cb_dot = 5, cb_neg_coeff = 6, cb_out = 16;

constexpr uint32_t width = get_compile_time_arg_val(0);
constexpr uint32_t block = get_compile_time_arg_val(1);
constexpr uint32_t neg_mean_bits = get_compile_time_arg_val(2);
constexpr bool has_residual = get_compile_time_arg_val(3);
constexpr uint32_t batch = get_compile_time_arg_val(4);

#ifdef TRISC_MATH
// Multiplies a sum by the inverse root in the tile two places later and by the mean.
inline void coefficient() {
    const sfpi::vFloat mean = ckernel::sfpu::Converter::as_float(neg_mean_bits);
    ckernel::sfpu::on_first_column([&](int at) {
        const sfpi::vFloat sum = sfpi::dst_reg[at] * mean;
        sfpi::dst_reg[at] = sum * sfpi::dst_reg[at + 64];
    });
}
#endif

inline void scaled_init(uint32_t cb_a, uint32_t cb_b) {
    reconfig_data_format(cb_a, cb_b);
    mul_bcast_cols_init(cb_a, cb_b, true);
}

void kernel_main() {
    static_assert(width % block == 0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    compute_kernel_hw_startup(cb_normal, cb_grad, cb_out);
    cb_wait_front(cb_ones, 1);

    for (uint32_t done = 0; done < count; done += batch) {
        const uint32_t rows = least(batch, count - done);
        const uint32_t tiles = rows * width;
        cb_wait_front(cb_normal, tiles);
        cb_wait_front(cb_grad, tiles);
        cb_wait_front(cb_inv_rms, rows);

        dot_rows(cb_normal, cb_grad, cb_dot, rows, width);

        // neg_coeff = -mean_row(normal * grad) * inv_rms
        cb_reserve_back(cb_neg_coeff, rows);
        pack_reconfig_data_format(cb_neg_coeff);
        exp_tile_init();
        for (uint32_t row = 0; row < rows; row += 2) {
            const uint32_t some = least(2, rows - row);
            reconfig_data_format(cb_ones, cb_dot);
            matmul_init(cb_dot, cb_ones, 0);
            tile_regs_acquire();
            for (uint32_t i = 0; i < some; ++i) {
                matmul_tiles(cb_dot, cb_ones, row + i, 0, i);
            }
            reconfig_data_format_srca(cb_inv_rms);
            copy_init(cb_inv_rms);
            for (uint32_t i = 0; i < some; ++i) {
                copy_tile(cb_inv_rms, row + i, 2 + i);
            }
            for (uint32_t i = 0; i < some; ++i) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(coefficient, i, VectorMode::None)));
            }
            pack_tiles(cb_neg_coeff, some);
        }
        cb_push_back(cb_neg_coeff, rows);
        cb_pop_front(cb_dot, rows);
        cb_wait_front(cb_neg_coeff, rows);

        pack_reconfig_data_format(cb_out);
        if constexpr (has_residual) {
            cb_wait_front(cb_res, tiles);
        }
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t j = row * width; j < (row + 1) * width; j += block) {
                cb_reserve_back(cb_out, block);
                tile_regs_acquire();
                scaled_init(cb_grad, cb_inv_rms);
                for (uint32_t i = 0; i < block; ++i) {
                    mul_tiles_bcast_cols(cb_grad, cb_inv_rms, j + i, row, i);
                }
                scaled_init(cb_normal, cb_neg_coeff);
                for (uint32_t i = 0; i < block; ++i) {
                    mul_tiles_bcast_cols(cb_normal, cb_neg_coeff, j + i, row, i);
                }
                if constexpr (has_residual) {
                    scale_init(cb_res, cb_ones, true);
                    for (uint32_t i = 0; i < block; ++i) {
                        mul_tiles(cb_res, cb_ones, j + i, 0, i);
                    }
                }
                pack_tiles(cb_out, block);
                cb_push_back(cb_out, block);
            }
        }
        if constexpr (has_residual) {
            cb_pop_front(cb_res, tiles);
        }
        cb_pop_front(cb_neg_coeff, rows);
        cb_pop_front(cb_inv_rms, rows);
        cb_pop_front(cb_grad, tiles);
        cb_pop_front(cb_normal, tiles);
    }
}
