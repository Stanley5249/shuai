// Fused [optional residual add] + RMSNorm forward -> normal (BFP8/BF16), optional x_out (BF16), optional inv_rms (BF16).

#include "rms_norm.hpp"

constexpr uint32_t cb_x = 0, cb_dx = 1, cb_ones = 2, cb_xbuf = 3, cb_sq = 4, cb_stat = 5;
constexpr uint32_t cb_norm_out = 16, cb_x_out = 17, cb_scale_out = 18;

constexpr uint32_t width = get_compile_time_arg_val(0);
constexpr uint32_t block = get_compile_time_arg_val(1);
constexpr uint32_t eps_bits = get_compile_time_arg_val(2);
constexpr uint32_t mean_bits = get_compile_time_arg_val(3);
constexpr bool has_residual = get_compile_time_arg_val(4);
constexpr bool emit_scale = get_compile_time_arg_val(5);
constexpr uint32_t batch = get_compile_time_arg_val(6);
// Without a writer, the later steps can read the outputs of the earlier ones.
constexpr bool in_l1 = get_compile_time_arg_val(7);

constexpr uint32_t cb_src = has_residual ? (in_l1 ? cb_x_out : cb_xbuf) : cb_x;
constexpr uint32_t cb_scale = emit_scale && in_l1 ? cb_scale_out : cb_stat;

#ifdef TRISC_MATH
inline void inverse_root_mean() {
    const sfpi::vFloat mean = ckernel::sfpu::Converter::as_float(mean_bits);
    ckernel::sfpu::on_first_column([&](int at) {
        const sfpi::vFloat square = sfpi::dst_reg[at] * mean + ckernel::sfpu::Converter::as_float(eps_bits);
        sfpi::dst_reg[at] = ckernel::sfpu::_calculate_sqrt_body_<false, true, true>(square);
    });
}
#endif

inline void add_residual(uint32_t tiles) {
    cb_wait_front(cb_x, tiles);
    cb_wait_front(cb_dx, tiles);
    cb_reserve_back(cb_src, tiles);
    if constexpr (cb_src != cb_x_out) {
        cb_reserve_back(cb_x_out, tiles);
    }
    reconfig_data_format(cb_x, cb_dx);
    binary_tiles_init<true, EltwiseBinaryType::ELWADD>(cb_x, cb_dx, false);
    pack_reconfig_data_format(cb_src);
    for (uint32_t j = 0; j < tiles; j += block) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < block; ++i) {
            add_tiles(cb_x, cb_dx, j + i, j + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < block; ++i) {
            pack_tile(i, cb_src);
            if constexpr (cb_src != cb_x_out) {
                pack_tile(i, cb_x_out);
            }
        }
        tile_regs_release();
    }
    cb_push_back(cb_src, tiles);
    if constexpr (cb_src != cb_x_out) {
        cb_push_back(cb_x_out, tiles);
    }
    cb_pop_front(cb_x, tiles);
    cb_pop_front(cb_dx, tiles);
}

void kernel_main() {
    static_assert(width % block == 0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    compute_kernel_hw_startup(cb_x, cb_x, cb_norm_out);
    cb_wait_front(cb_ones, 1);

    for (uint32_t done = 0; done < count; done += batch) {
        const uint32_t rows = least(batch, count - done);
        const uint32_t tiles = rows * width;
        if constexpr (has_residual) {
            add_residual(tiles);
        }
        cb_wait_front(cb_src, tiles);
        dot_rows(cb_src, cb_src, cb_sq, rows, width);

        cb_reserve_back(cb_scale, rows);
        if constexpr (emit_scale && cb_scale != cb_scale_out) {
            cb_reserve_back(cb_scale_out, rows);
        }
        reconfig_data_format(cb_ones, cb_sq);
        pack_reconfig_data_format(cb_scale);
        rsqrt_tile_init();
        for (uint32_t row = 0; row < rows; row += DST_TILES) {
            const uint32_t some = least(DST_TILES, rows - row);
            // The root replaces the replay buffer of the matmul.
            matmul_init(cb_sq, cb_ones, 0);
            tile_regs_acquire();
            for (uint32_t i = 0; i < some; ++i) {
                matmul_tiles(cb_sq, cb_ones, row + i, 0, i);
            }
            for (uint32_t i = 0; i < some; ++i) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(inverse_root_mean, i, VectorMode::None)));
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < some; ++i) {
                pack_tile(i, cb_scale);
                if constexpr (emit_scale && cb_scale != cb_scale_out) {
                    pack_tile(i, cb_scale_out);
                }
            }
            tile_regs_release();
        }
        cb_push_back(cb_scale, rows);
        if constexpr (emit_scale && cb_scale != cb_scale_out) {
            cb_push_back(cb_scale_out, rows);
        }
        cb_pop_front(cb_sq, rows);

        cb_wait_front(cb_scale, rows);
        reconfig_data_format(cb_src, cb_scale);
        mul_bcast_cols_init(cb_src, cb_scale);
        pack_reconfig_data_format(cb_norm_out);
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t j = 0; j < width; j += block) {
                cb_reserve_back(cb_norm_out, block);
                tile_regs_acquire();
                for (uint32_t i = 0; i < block; ++i) {
                    mul_tiles_bcast_cols(cb_src, cb_scale, row * width + j + i, row, i);
                }
                pack_tiles(cb_norm_out, block);
                cb_push_back(cb_norm_out, block);
            }
        }
        cb_pop_front(cb_scale, rows);
        cb_pop_front(cb_src, tiles);
    }
}
