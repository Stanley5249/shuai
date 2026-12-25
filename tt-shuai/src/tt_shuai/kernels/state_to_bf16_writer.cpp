// Scatters BF16 tiles from a flat state conversion into the 27 model weight tensors.

#include "adamw_ema_dataflow.hpp"

void kernel_main() {
    constexpr uint32_t cb_out = 16;
    constexpr auto bf16_args = TensorAccessorArgs<0>();

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    const uint32_t tile_bytes = get_tile_size(cb_out);
    TileSpanList<1> weights(start, 0);

    for (uint32_t tile = start; tile < start + count; ++tile) {
        weights.seek(tile);
        const auto w_acc = TensorAccessor(bf16_args, weights.address(0), tile_bytes);
        cb_wait_front(cb_out, 1);
        noc_async_write_page(weights.page(tile), w_acc, get_read_ptr(cb_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
