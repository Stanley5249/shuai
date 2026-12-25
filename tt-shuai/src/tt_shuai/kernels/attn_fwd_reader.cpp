// Reads per-(board, head) Q, K, V tiles (2 tiles each) directly from packed `qkv [rows, 3*W]`.

#include "dataflow.hpp"

void kernel_main() {
    constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_ones = 3;
    constexpr uint32_t heads = get_compile_time_arg_val(0);
    constexpr auto qkv_args = TensorAccessorArgs<1>();

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    const uint32_t tile_bytes = get_tile_size(cb_q);
    const auto qkv_acc = TensorAccessor(qkv_args, get_common_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t stride = 3 * heads;

    push_ones(cb_ones);

    for (uint32_t unit = start; unit < start + count; ++unit) {
        const uint32_t board = unit / heads;
        const uint32_t head = unit % heads;
        const uint32_t r0 = (2 * board) * stride;
        const uint32_t r1 = r0 + stride;

        cb_reserve_back(cb_q, 2);
        cb_reserve_back(cb_k, 2);
        cb_reserve_back(cb_v, 2);

        const uint32_t q_ptr = get_write_ptr(cb_q);
        const uint32_t k_ptr = get_write_ptr(cb_k);
        const uint32_t v_ptr = get_write_ptr(cb_v);

        noc_async_read_page(r0 + head, qkv_acc, q_ptr);
        noc_async_read_page(r1 + head, qkv_acc, q_ptr + tile_bytes);
        noc_async_read_page(r0 + heads + head, qkv_acc, k_ptr);
        noc_async_read_page(r1 + heads + head, qkv_acc, k_ptr + tile_bytes);
        noc_async_read_page(r0 + 2 * heads + head, qkv_acc, v_ptr);
        noc_async_read_page(r1 + 2 * heads + head, qkv_acc, v_ptr + tile_bytes);
        noc_async_read_barrier();

        cb_push_back(cb_q, 2);
        cb_push_back(cb_k, 2);
        cb_push_back(cb_v, 2);
    }
}
