// Reads flat FP32 state tiles (p, m, v, avg) and width-grouped gradient tiles for fused AdamW + EMA.

#include "adamw_ema_dataflow.hpp"

// The factor that brings a norm down to `most`, from the bits of the squared norm.
inline float clip_factor(uint32_t norm_sq_bits, float most) {
    const float norm_sq = __builtin_bit_cast(float, norm_sq_bits);
    if (norm_sq <= most * most) {
        return 1.0f;
    }
    // Halving the exponent leaves less than 4 percent of error, and each step squares it.
    float norm = __builtin_bit_cast(float, (norm_sq_bits >> 1) + 0x1fbd1df5);
    for (int i = 0; i < 3; ++i) {
        norm = 0.5f * (norm + norm_sq / norm);
    }
    return most / norm;
}

// Hands the numbers of the step to the other kernels. Returns false if the norm is not finite.
template <typename SettingsArgs, typename NormArgs>
bool share_step(SettingsArgs settings_args, NormArgs norm_args) {
    constexpr uint32_t cb_step = 5, cb_apply = 6, numbers = 12;
    const auto settings = TensorAccessor(settings_args, get_common_arg_val<uint32_t>(4), 64);
    const auto norm = TensorAccessor(norm_args, get_common_arg_val<uint32_t>(5), get_tile_size(cb_apply));
    cb_reserve_back(cb_step, 1);
    cb_reserve_back(cb_apply, 1);
    auto step = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_step));
    auto apply = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_apply));
    noc_async_read_page(0, settings, get_write_ptr(cb_step));
    noc_async_read_page(0, norm, get_write_ptr(cb_apply));
    noc_async_read_barrier();
    const uint32_t norm_sq = apply[0];
    const bool is_finite = (norm_sq & 0x7f800000) != 0x7f800000;
    step[0] = __builtin_bit_cast(uint32_t, clip_factor(norm_sq, __builtin_bit_cast(float, uint32_t(step[0]))));
    step[numbers] = is_finite;
    apply[0] = is_finite;
    cb_push_back(cb_step, 1);
    cb_push_back(cb_apply, 1);
    return is_finite;
}

void kernel_main() {
    constexpr uint32_t cb_p = 0, cb_g = 1, cb_m = 2, cb_v = 3, cb_avg = 4;
    constexpr auto state_args = TensorAccessorArgs<0>();
    constexpr auto grad_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    constexpr auto settings_args = TensorAccessorArgs<grad_args.next_compile_time_args_offset()>();
    constexpr auto norm_args = TensorAccessorArgs<settings_args.next_compile_time_args_offset()>();

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    const uint32_t p_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t m_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t avg_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t state_tile_bytes = get_tile_size(cb_p);
    const uint32_t grad_tile_bytes = get_tile_size(cb_g);
    const auto p_acc = TensorAccessor(state_args, p_addr, state_tile_bytes);
    const auto m_acc = TensorAccessor(state_args, m_addr, state_tile_bytes);
    const auto v_acc = TensorAccessor(state_args, v_addr, state_tile_bytes);
    const auto avg_acc = TensorAccessor(state_args, avg_addr, state_tile_bytes);

    if (!share_step(settings_args, norm_args)) {
        return;
    }

    // Common args starting at index 6 hold (end_tile, g_addr) for each stacked gradient group.
    TileSpanList<1> grads(start, 6);

    for (uint32_t tile = start; tile < start + count; ++tile) {
        grads.seek(tile);
        const auto g_acc = TensorAccessor(grad_args, grads.address(0), grad_tile_bytes);
        const uint32_t g_page = grads.page(tile);

        cb_reserve_back(cb_p, 1);
        cb_reserve_back(cb_g, 1);
        cb_reserve_back(cb_m, 1);
        cb_reserve_back(cb_v, 1);
        cb_reserve_back(cb_avg, 1);

        noc_async_read_page(tile, p_acc, get_write_ptr(cb_p));
        noc_async_read_page(g_page, g_acc, get_write_ptr(cb_g));
        noc_async_read_page(tile, m_acc, get_write_ptr(cb_m));
        noc_async_read_page(tile, v_acc, get_write_ptr(cb_v));
        noc_async_read_page(tile, avg_acc, get_write_ptr(cb_avg));
        noc_async_read_barrier();

        cb_push_back(cb_p, 1);
        cb_push_back(cb_g, 1);
        cb_push_back(cb_m, 1);
        cb_push_back(cb_v, 1);
        cb_push_back(cb_avg, 1);
    }
}
