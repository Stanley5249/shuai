// Reads per-(board, head) Q, K, V from `qkv [rows, 3*W]` and dO from `d_out [rows, W]`.

#include "dataflow.hpp"

void kernel_main() {
    constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_do = 3, cb_const = 4;
    constexpr uint32_t heads = get_compile_time_arg_val(0);
    constexpr auto qkv_args = TensorAccessorArgs<2>();
    constexpr auto do_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    const uint32_t qkv_bytes = get_tile_size(cb_q);
    const uint32_t do_bytes = get_tile_size(cb_do);
    const auto qkv_acc = TensorAccessor(qkv_args, get_common_arg_val<uint32_t>(0), qkv_bytes);
    const auto do_acc = TensorAccessor(do_args, get_common_arg_val<uint32_t>(1), do_bytes);
    const uint32_t stride = 3 * heads;

    push_ones(cb_const);
    push_number(cb_const, 0xBF800000);
    push_number(cb_const, get_compile_time_arg_val(1));

    for (uint32_t unit = start; unit < start + count; ++unit) {
        const uint32_t board = unit / heads;
        const uint32_t head = unit % heads;
        const uint32_t q0 = (2 * board) * stride;
        const uint32_t q1 = q0 + stride;
        const uint32_t o0 = (2 * board) * heads + head;
        const uint32_t o1 = o0 + heads;

        cb_reserve_back(cb_q, 2);
        cb_reserve_back(cb_k, 2);
        cb_reserve_back(cb_v, 2);
        cb_reserve_back(cb_do, 2);

        const uint32_t q_ptr = get_write_ptr(cb_q);
        const uint32_t k_ptr = get_write_ptr(cb_k);
        const uint32_t v_ptr = get_write_ptr(cb_v);
        const uint32_t do_ptr = get_write_ptr(cb_do);

        noc_async_read_page(q0 + head, qkv_acc, q_ptr);
        noc_async_read_page(q1 + head, qkv_acc, q_ptr + qkv_bytes);
        noc_async_read_page(q0 + heads + head, qkv_acc, k_ptr);
        noc_async_read_page(q1 + heads + head, qkv_acc, k_ptr + qkv_bytes);
        noc_async_read_page(q0 + 2 * heads + head, qkv_acc, v_ptr);
        noc_async_read_page(q1 + 2 * heads + head, qkv_acc, v_ptr + qkv_bytes);
        noc_async_read_page(o0, do_acc, do_ptr);
        noc_async_read_page(o1, do_acc, do_ptr + do_bytes);
        noc_async_read_barrier();

        cb_push_back(cb_q, 2);
        cb_push_back(cb_k, 2);
        cb_push_back(cb_v, 2);
        cb_push_back(cb_do, 2);
    }
}
