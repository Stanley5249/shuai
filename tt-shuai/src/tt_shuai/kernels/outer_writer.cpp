// Writes each core's partial [M_t, N_t] outer product into slice `core_idx` of `partials [P, 1, M, N]`.

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t M_t = get_compile_time_arg_val(0);
    constexpr uint32_t N_t = get_compile_time_arg_val(1);
    constexpr uint32_t sub_m = get_compile_time_arg_val(2);
    constexpr uint32_t sub_n = get_compile_time_arg_val(3);
    constexpr uint32_t sub_tiles = sub_m * sub_n;
    constexpr auto out_args = TensorAccessorArgs<4>();

    const uint32_t k_count = get_arg_val<uint32_t>(1);
    const uint32_t core_idx = get_arg_val<uint32_t>(2);
    if (k_count == 0) {
        return;
    }

    const uint32_t bytes = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), bytes);
    const uint32_t slice_base = core_idx * (M_t * N_t);

    for (uint32_t m0 = 0; m0 < M_t; m0 += sub_m) {
        for (uint32_t n0 = 0; n0 < N_t; n0 += sub_n) {
            cb_wait_front(cb_out, sub_tiles);
            const uint32_t ptr = get_read_ptr(cb_out);
            uint32_t idx = 0;
            for (uint32_t dm = 0; dm < sub_m; ++dm) {
                for (uint32_t dn = 0; dn < sub_n; ++dn) {
                    const uint32_t page = slice_base + (m0 + dm) * N_t + (n0 + dn);
                    noc_async_write_page(page, out_acc, ptr + idx * bytes);
                    ++idx;
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, sub_tiles);
        }
    }
    noc_async_write_barrier();
}
