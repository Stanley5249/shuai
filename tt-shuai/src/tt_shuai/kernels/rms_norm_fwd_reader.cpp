// Reads tile rows of `x` (and optional residual `dx`) for fused RMSNorm forward.

#include "dataflow.hpp"

void kernel_main() {
    constexpr uint32_t cb_x = 0, cb_dx = 1, cb_ones = 2;
    constexpr uint32_t width = get_compile_time_arg_val(0);
    constexpr bool has_residual = get_compile_time_arg_val(1);
    constexpr uint32_t residual_rows = get_compile_time_arg_val(2);
    constexpr bool x_in_l1 = get_compile_time_arg_val(3);
    constexpr bool dx_in_l1 = get_compile_time_arg_val(4);
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto dx_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), get_tile_size(cb_x));
    const auto dx_acc = TensorAccessor(dx_args, get_common_arg_val<uint32_t>(1), get_tile_size(cb_dx));

    push_ones(cb_ones);

    if constexpr (x_in_l1) {
        lend(cb_x, count * width);
    }
    if constexpr (has_residual && dx_in_l1) {
        lend(cb_dx, count * width);
    }
    for (uint32_t row = start; row < start + count; ++row) {
        if constexpr (!x_in_l1) {
            cb_reserve_back(cb_x, width);
            read_tiles(x_acc, cb_x, row * width, width);
        }
        if constexpr (has_residual && !dx_in_l1) {
            cb_reserve_back(cb_dx, width);
            read_tiles(dx_acc, cb_dx, row % residual_rows * width, width);
        }
        noc_async_read_barrier();
        if constexpr (!x_in_l1) {
            cb_push_back(cb_x, width);
        }
        if constexpr (has_residual && !dx_in_l1) {
            cb_push_back(cb_dx, width);
        }
    }
}
