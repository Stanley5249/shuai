// Reads a flat FP32 state tensor (`p` or `avg`) to refresh all 27 BF16 weight tensors on device.

#include "dataflow.hpp"

void kernel_main() {
    constexpr uint32_t cb_in = 0;
    constexpr auto state_args = TensorAccessorArgs<0>();

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const auto src_acc = TensorAccessor(state_args, src_addr, get_tile_size(cb_in));

    for (uint32_t tile = start; tile < start + count; ++tile) {
        cb_reserve_back(cb_in, 1);
        noc_async_read_page(tile, src_acc, get_write_ptr(cb_in));
        noc_async_read_barrier();
        cb_push_back(cb_in, 1);
    }
}
