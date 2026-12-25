// Writes per-(board, head) attention output (2 tiles) directly to `out [rows, W]`.

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t heads = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    const uint32_t tile_bytes = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), tile_bytes);

    for (uint32_t unit = start; unit < start + count; ++unit) {
        const uint32_t board = unit / heads;
        const uint32_t head = unit % heads;
        const uint32_t r0 = (2 * board) * heads + head;
        const uint32_t r1 = r0 + heads;

        cb_wait_front(cb_out, 2);
        const uint32_t ptr = get_read_ptr(cb_out);
        noc_async_write_page(r0, out_acc, ptr);
        noc_async_write_page(r1, out_acc, ptr + tile_bytes);
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 2);
    }
    noc_async_write_barrier();
}
