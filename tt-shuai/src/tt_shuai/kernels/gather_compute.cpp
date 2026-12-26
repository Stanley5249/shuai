// Stores a share of each board and then tilizes it straight into this core's shard.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"

#include "gather.hpp"

void kernel_main() {
    constexpr uint32_t cb_rows = 0, cb_progress = 3, cb_out = 16;
    constexpr uint32_t width = get_compile_time_arg_val(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_rows, cb_out);
    tilize_init(cb_rows, width, cb_out);
    cb_wait_front(cb_progress, 1);
    auto* progress = reinterpret_cast<volatile tt_l1_ptr Progress*>(get_tile_address(cb_progress, 0));
    for (uint32_t board = 0; board < count; ++board) {
        fill_share<2 + COMPILE_FOR_TRISC>(progress, board);
        for (uint32_t row = 0; row < 2; ++row) {
            cb_wait_front(cb_rows, width);
            cb_reserve_back(cb_out, width);
            tilize_block(cb_rows, width, cb_out);
            cb_push_back(cb_out, width);
            cb_pop_front(cb_rows, width);
        }
    }
}
