// Stores a share of each board that the reader prepares.

#include "api/dataflow/dataflow_api.h"

#include "gather.hpp"

void kernel_main() {
    constexpr uint32_t cb_progress = 3;
    const uint32_t count = get_arg_val<uint32_t>(1);

    cb_wait_front(cb_progress, 1);
    auto* progress = reinterpret_cast<volatile tt_l1_ptr Progress*>(get_read_ptr(cb_progress));
    for (uint32_t board = 0; board < count; ++board) {
        fill_share<1>(progress, board);
    }
}
