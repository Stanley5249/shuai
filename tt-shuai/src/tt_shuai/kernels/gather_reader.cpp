// Reads the row-major inputs of the boards that an index names, in the order for tilizing.

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_rows = 0, cb_index = 1;
    constexpr uint32_t tokens = get_compile_time_arg_val(0);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t width = get_compile_time_arg_val(2);
    constexpr uint32_t index_bytes = get_compile_time_arg_val(3);
    constexpr auto slot_args = TensorAccessorArgs<4>();
    constexpr auto index_args = TensorAccessorArgs<slot_args.next_compile_time_args_offset()>();

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    const auto index_acc = TensorAccessor(index_args, get_common_arg_val<uint32_t>(0), index_bytes);
    const uint32_t index_ptr = get_write_ptr(cb_index);
    noc_async_read_page(0, index_acc, index_ptr);
    noc_async_read_barrier();
    // Each board has the address of its slot and its place there.
    const volatile tt_l1_ptr uint32_t* index = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(index_ptr);

    for (uint32_t board = start; board < start + count; ++board) {
        const auto slot = TensorAccessor(slot_args, index[2 * board], row_bytes);
        const uint32_t first = index[2 * board + 1] * tokens;
        for (uint32_t row = 0; row < tokens; row += 32) {
            cb_reserve_back(cb_rows, width);
            uint32_t to = get_write_ptr(cb_rows);
            for (uint32_t i = 0; i < 32; ++i) {
                noc_async_read_page(first + row + i, slot, to);
                to += row_bytes;
            }
            noc_async_read_barrier();
            cb_push_back(cb_rows, width);
        }
    }
}
