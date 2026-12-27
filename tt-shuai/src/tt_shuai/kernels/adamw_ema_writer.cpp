// Writes updated FP32 (p, m, v, avg) in place and scatters BF16 working weights into the 27 model tensors.

#include "adamw_ema_dataflow.hpp"

void kernel_main() {
    constexpr uint32_t cb_out_p = 16, cb_out_m = 17, cb_out_v = 18, cb_out_avg = 19, cb_out_w = 20;
    constexpr auto state_args = TensorAccessorArgs<0>();
    constexpr auto bf16_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    constexpr uint32_t cb_apply = 6;
    cb_wait_front(cb_apply, 1);
    if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_apply)) == 0) {
        return;
    }

    const uint32_t p_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t m_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t avg_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t state_tile_bytes = get_tile_size(cb_out_p);
    const uint32_t bf16_tile_bytes = get_tile_size(cb_out_w);
    const auto p_acc = TensorAccessor(state_args, p_addr, state_tile_bytes);
    const auto m_acc = TensorAccessor(state_args, m_addr, state_tile_bytes);
    const auto v_acc = TensorAccessor(state_args, v_addr, state_tile_bytes);
    const auto avg_acc = TensorAccessor(state_args, avg_addr, state_tile_bytes);

    // Common args starting at index 4 hold (end_tile, w_bf16_addr) for each model weight matrix.
    TileSpanList<1> weights(start, 4);

    for (uint32_t tile = start; tile < start + count; ++tile) {
        weights.seek(tile);
        const auto w_acc = TensorAccessor(bf16_args, weights.address(0), bf16_tile_bytes);
        const uint32_t w_page = weights.page(tile);

        cb_wait_front(cb_out_p, 1);
        cb_wait_front(cb_out_m, 1);
        cb_wait_front(cb_out_v, 1);
        cb_wait_front(cb_out_avg, 1);
        cb_wait_front(cb_out_w, 1);

        noc_async_write_page(tile, p_acc, get_read_ptr(cb_out_p));
        noc_async_write_page(tile, m_acc, get_read_ptr(cb_out_m));
        noc_async_write_page(tile, v_acc, get_read_ptr(cb_out_v));
        noc_async_write_page(tile, avg_acc, get_read_ptr(cb_out_avg));
        noc_async_write_page(w_page, w_acc, get_read_ptr(cb_out_w));
        noc_async_writes_flushed();

        cb_pop_front(cb_out_p, 1);
        cb_pop_front(cb_out_m, 1);
        cb_pop_front(cb_out_v, 1);
        cb_pop_front(cb_out_avg, 1);
        cb_pop_front(cb_out_w, 1);
    }
    noc_async_write_barrier();
}
