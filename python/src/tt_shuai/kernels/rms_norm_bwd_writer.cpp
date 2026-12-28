// Writes contiguous tile rows from CB 16 in chunks of `block` tiles.

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t width = get_compile_time_arg_val(0);
    constexpr uint32_t block = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    const uint32_t bytes = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), bytes);

    const uint32_t begin_page = start * width;
    const uint32_t end_page = (start + count) * width;
    for (uint32_t page = begin_page; page < end_page; page += block) {
        cb_wait_front(cb_out, block);
        const uint32_t ptr = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < block; ++i) {
            noc_async_write_page(page + i, out_acc, ptr + i * bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, block);
    }
    noc_async_write_barrier();
}
