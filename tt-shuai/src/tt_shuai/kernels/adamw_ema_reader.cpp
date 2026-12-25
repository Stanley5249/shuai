// Reads flat FP32 state tiles (p, m, v, avg) and width-grouped gradient tiles for fused AdamW + EMA.

#include "adamw_ema_dataflow.hpp"

void kernel_main() {
    constexpr uint32_t cb_p = 0, cb_g = 1, cb_m = 2, cb_v = 3, cb_avg = 4;
    constexpr auto state_args = TensorAccessorArgs<0>();
    constexpr auto grad_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();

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

    // Common args starting at index 4 hold (end_tile, g_addr) for each stacked gradient group.
    TileSpanList<1> grads(start, 4);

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
