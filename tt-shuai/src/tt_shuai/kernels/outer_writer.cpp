// Sends each partial tile to the core that owns its sum, and writes the sums of this core.

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_parts = 3, cb_part = 16, cb_out = 17;
    constexpr uint32_t tiles = get_compile_time_arg_val(0);
    constexpr uint32_t wide = get_compile_time_arg_val(1);
    constexpr uint32_t slots = get_compile_time_arg_val(2);
    constexpr uint32_t cores = get_compile_time_arg_val(3);
    constexpr auto out_args = TensorAccessorArgs<4>();

    const uint32_t k_count = get_arg_val<uint32_t>(1);
    const uint32_t me = get_arg_val<uint32_t>(2);
    const uint32_t owned = get_arg_val<uint32_t>(3);
    const uint32_t arrived = get_semaphore(0);
    const uint32_t bytes = get_tile_size(cb_part);
    // The buffer has the same address on every core.
    const uint32_t parts = get_write_ptr(cb_parts);
    const auto owner = [](uint32_t tile) { return get_common_arg_val<uint32_t>(1 + tile % cores); };

    if (k_count != 0) {
        uint32_t first = me * wide % tiles;
        for (uint32_t sent = 0; sent < tiles; sent += wide) {
            cb_wait_front(cb_part, wide);
            const uint32_t from = get_read_ptr(cb_part);
            for (uint32_t i = 0; i < wide; ++i) {
                const uint32_t tile = first + i;
                const uint32_t xy = owner(tile);
                const uint32_t to = parts + (tile / cores * slots + me) * bytes;
                noc_async_write(from + i * bytes, get_noc_addr(xy >> 16, xy & 0xFFFF, to), bytes);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_part, wide);
            first = first + wide == tiles ? 0 : first + wide;
        }
        // An owner must not see the signal before the tiles.
        noc_async_write_barrier();
        for (uint32_t core = 0; core < cores && core < tiles; ++core) {
            const uint32_t xy = owner(core);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, arrived), 1);
        }
        noc_async_atomic_barrier();
    }

    if (owned != 0) {
        const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), bytes);
        cb_wait_front(cb_out, owned);
        const uint32_t from = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < owned; ++i) {
            noc_async_write_page(me + i * cores, out, from + i * bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, owned);
    }
}
