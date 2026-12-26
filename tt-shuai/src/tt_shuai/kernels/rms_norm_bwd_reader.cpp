// Reads `normal`, `grad`, `inv_rms`, and optional `residual` gradient for fused RMSNorm backward.

#include "dataflow.hpp"

void kernel_main() {
    constexpr uint32_t cb_normal = 0, cb_grad = 1, cb_inv_rms = 2, cb_res = 3, cb_ones = 4;
    constexpr uint32_t width = get_compile_time_arg_val(0);
    constexpr uint32_t block = get_compile_time_arg_val(1);
    constexpr bool has_residual = get_compile_time_arg_val(2);
    constexpr bool in_l1 = get_compile_time_arg_val(3);
    constexpr auto normal_args = TensorAccessorArgs<4>();
    constexpr auto grad_args = TensorAccessorArgs<normal_args.next_compile_time_args_offset()>();
    constexpr auto scale_args = TensorAccessorArgs<grad_args.next_compile_time_args_offset()>();
    constexpr auto res_args = TensorAccessorArgs<scale_args.next_compile_time_args_offset()>();

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    const auto normal_acc = TensorAccessor(normal_args, get_common_arg_val<uint32_t>(0), get_tile_size(cb_normal));
    const auto grad_acc = TensorAccessor(grad_args, get_common_arg_val<uint32_t>(1), get_tile_size(cb_grad));
    const auto scale_acc = TensorAccessor(scale_args, get_common_arg_val<uint32_t>(2), get_tile_size(cb_inv_rms));
    const auto res_acc = TensorAccessor(res_args, get_common_arg_val<uint32_t>(3), get_tile_size(cb_res));

    push_ones(cb_ones);
    if constexpr (in_l1) {
        lend(cb_normal, count * width);
        lend(cb_grad, count * width);
        lend(cb_inv_rms, count);
        if constexpr (has_residual) {
            lend(cb_res, count * width);
        }
        return;
    }

    for (uint32_t row = start; row < start + count; ++row) {
        const uint32_t base = row * width;
        cb_reserve_back(cb_normal, width);
        cb_reserve_back(cb_grad, width);
        cb_reserve_back(cb_inv_rms, 1);
        read_tiles(normal_acc, cb_normal, base, width);
        read_tiles(grad_acc, cb_grad, base, width);
        read_tiles(scale_acc, cb_inv_rms, row, 1);
        noc_async_read_barrier();
        cb_push_back(cb_normal, width);
        cb_push_back(cb_grad, width);
        cb_push_back(cb_inv_rms, 1);

        if constexpr (has_residual) {
            for (uint32_t j = 0; j < width; j += block) {
                cb_reserve_back(cb_res, block);
                read_tiles(res_acc, cb_res, base + j, block);
                noc_async_read_barrier();
                cb_push_back(cb_res, block);
            }
        }
    }
}
