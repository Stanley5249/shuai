// Tilizes the gathered rows straight into this core's shard.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"

void kernel_main() {
    constexpr uint32_t cb_rows = 0, cb_out = 16;
    constexpr uint32_t width = get_compile_time_arg_val(0);
    const uint32_t tile_rows = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_rows, cb_out);
    tilize_init(cb_rows, width, cb_out);
    for (uint32_t row = 0; row < tile_rows; ++row) {
        cb_wait_front(cb_rows, width);
        cb_reserve_back(cb_out, width);
        tilize_block(cb_rows, width, cb_out);
        cb_push_back(cb_out, width);
        cb_pop_front(cb_rows, width);
    }
}
