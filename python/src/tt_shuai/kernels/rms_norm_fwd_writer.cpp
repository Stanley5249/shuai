// Writes normal output, optional residual sum `x_out`, and optional `inv_rms` scale tile per row.

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_norm_out = 16, cb_x_out = 17, cb_scale_out = 18;
    constexpr uint32_t width = get_compile_time_arg_val(0);
    constexpr uint32_t block = get_compile_time_arg_val(1);
    constexpr bool has_residual = get_compile_time_arg_val(2);
    constexpr bool emit_scale = get_compile_time_arg_val(3);
    constexpr auto norm_args = TensorAccessorArgs<4>();
    constexpr auto x_args = TensorAccessorArgs<norm_args.next_compile_time_args_offset()>();
    constexpr auto scale_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    const uint32_t norm_bytes = get_tile_size(cb_norm_out);
    const uint32_t x_bytes = get_tile_size(cb_x_out);
    const uint32_t scale_bytes = get_tile_size(cb_scale_out);
    const auto norm_acc = TensorAccessor(norm_args, get_common_arg_val<uint32_t>(0), norm_bytes);
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(1), x_bytes);
    const auto scale_acc = TensorAccessor(scale_args, get_common_arg_val<uint32_t>(2), scale_bytes);

    for (uint32_t row = start; row < start + count; ++row) {
        const uint32_t base = row * width;
        if constexpr (has_residual) {
            for (uint32_t j = 0; j < width; j += block) {
                cb_wait_front(cb_x_out, block);
                const uint32_t ptr = get_read_ptr(cb_x_out);
                for (uint32_t i = 0; i < block; ++i) {
                    noc_async_write_page(base + j + i, x_acc, ptr + i * x_bytes);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_x_out, block);
            }
        }
        if constexpr (emit_scale) {
            cb_wait_front(cb_scale_out, 1);
            noc_async_write_page(row, scale_acc, get_read_ptr(cb_scale_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_scale_out, 1);
        }
        for (uint32_t j = 0; j < width; j += block) {
            cb_wait_front(cb_norm_out, block);
            const uint32_t ptr = get_read_ptr(cb_norm_out);
            for (uint32_t i = 0; i < block; ++i) {
                noc_async_write_page(base + j + i, norm_acc, ptr + i * norm_bytes);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_norm_out, block);
        }
    }
    noc_async_write_barrier();
}
