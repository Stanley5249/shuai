// Writes per-(board, head) dV, dQ, dK directly into packed `d_qkv [rows, 3*W]`.

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_dv_out = 16, cb_dq_out = 17, cb_dk_out = 18;
    constexpr uint32_t heads = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    const uint32_t tile_bytes = get_tile_size(cb_dv_out);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t stride = 3 * heads;

    for (uint32_t unit = start; unit < start + count; ++unit) {
        const uint32_t board = unit / heads;
        const uint32_t head = unit % heads;
        const uint32_t r0 = (2 * board) * stride;
        const uint32_t r1 = r0 + stride;

        // Match exact production order in compute: dV -> dQ -> dK.
        cb_wait_front(cb_dv_out, 2);
        const uint32_t dv_ptr = get_read_ptr(cb_dv_out);
        noc_async_write_page(r0 + 2 * heads + head, out_acc, dv_ptr);
        noc_async_write_page(r1 + 2 * heads + head, out_acc, dv_ptr + tile_bytes);
        noc_async_writes_flushed();
        cb_pop_front(cb_dv_out, 2);

        cb_wait_front(cb_dq_out, 2);
        const uint32_t dq_ptr = get_read_ptr(cb_dq_out);
        noc_async_write_page(r0 + head, out_acc, dq_ptr);
        noc_async_write_page(r1 + head, out_acc, dq_ptr + tile_bytes);
        noc_async_writes_flushed();
        cb_pop_front(cb_dq_out, 2);

        cb_wait_front(cb_dk_out, 2);
        const uint32_t dk_ptr = get_read_ptr(cb_dk_out);
        noc_async_write_page(r0 + heads + head, out_acc, dk_ptr);
        noc_async_write_page(r1 + heads + head, out_acc, dk_ptr + tile_bytes);
        noc_async_writes_flushed();
        cb_pop_front(cb_dk_out, 2);
    }
    noc_async_write_barrier();
}
