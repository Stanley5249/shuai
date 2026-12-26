// Reads `k_per_core` consecutive tile-rows of `x` (streamed row-by-row for transpose) and `grad` (kept in L1),
// and then waits for the partial tiles that other cores send here.

#include "dataflow.hpp"

inline void read_slices() {
    constexpr uint32_t cb_x = 0, cb_g = 1;
    constexpr uint32_t M_t = get_compile_time_arg_val(0);
    constexpr uint32_t N_t = get_compile_time_arg_val(1);
    constexpr bool in_l1 = get_compile_time_arg_val(2);
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t k_start = get_arg_val<uint32_t>(0);
    const uint32_t k_count = get_arg_val<uint32_t>(1);
    if (k_count == 0) {
        return;
    }

    if constexpr (in_l1) {
        cb_reserve_back(cb_x, k_count * M_t);
        cb_push_back(cb_x, k_count * M_t);
        cb_reserve_back(cb_g, k_count * N_t);
        cb_push_back(cb_g, k_count * N_t);
        return;
    }

    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), get_tile_size(cb_x));
    const auto g_acc = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1), get_tile_size(cb_g));

    // Stream x row-by-row while simultaneously filling L1 with all k_count rows of grad.
    // Interleave x and grad reads so compute transposes x while grad finishes loading from DRAM.
    const uint32_t g_total = k_count * N_t;
    cb_reserve_back(cb_g, g_total);
    for (uint32_t k = 0; k < k_count; ++k) {
        const uint32_t row = k_start + k;
        cb_reserve_back(cb_x, M_t);
        read_tiles(x_acc, cb_x, row * M_t, M_t);
        read_tiles(g_acc, cb_g, row * N_t, N_t, k * N_t);
        noc_async_read_barrier();
        cb_push_back(cb_x, M_t);
    }
    cb_push_back(cb_g, g_total);
}

void kernel_main() {
    constexpr uint32_t cb_parts = 3;
    constexpr uint32_t parts = get_compile_time_arg_val(3);
    constexpr uint32_t slots = get_compile_time_arg_val(4);
    const uint32_t owned = get_arg_val<uint32_t>(3);
    // An odd number of parts leaves a slot that the sum reads.
    if constexpr (slots != parts) {
        const uint32_t bytes = get_tile_size(cb_parts);
        for (uint32_t i = 0; i < owned; ++i) {
            volatile tt_l1_ptr uint32_t* spare = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                get_write_ptr(cb_parts) + (i * slots + parts) * bytes);
            for (uint32_t word = 0; word < bytes / 4; ++word) {
                spare[word] = 0;
            }
        }
    }
    read_slices();
    if (owned != 0) {
        cb_reserve_back(cb_parts, owned * slots);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), parts);
        cb_push_back(cb_parts, owned * slots);
    }
}
