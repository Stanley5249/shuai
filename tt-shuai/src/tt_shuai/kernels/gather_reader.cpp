// Prepares the rows and the list of each board that the index names, and stores a share of it.

#include "api/dataflow/dataflow_api.h"

#include "gather.hpp"

void kernel_main() {
    constexpr uint32_t cb_rows = 0, cb_list = 1, cb_index = 2, cb_progress = 3,
                       cb_zeros = 4;
    constexpr uint32_t tokens = get_compile_time_arg_val(0);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t tiles = get_compile_time_arg_val(2);
    constexpr uint32_t index_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t header = get_compile_time_arg_val(4);
    constexpr uint32_t shared = get_compile_time_arg_val(5);
    constexpr uint32_t list_bytes = get_compile_time_arg_val(6);
    constexpr auto chunk_args = TensorAccessorArgs<7>();
    constexpr auto index_args = TensorAccessorArgs<chunk_args.next_compile_time_args_offset()>();
    constexpr uint32_t page_bytes = 4096;

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    auto* progress = reinterpret_cast<volatile tt_l1_ptr Progress*>(get_write_ptr(cb_progress));
    progress->ready = 0;
    for (uint32_t i = 0; i < PROCESSORS; ++i) {
        progress->done[i] = 0;
    }
    cb_reserve_back(cb_progress, 1);
    cb_push_back(cb_progress, 1);

    const auto index_acc = TensorAccessor(index_args, get_common_arg_val<uint32_t>(0), index_bytes);
    const uint32_t index_ptr = get_write_ptr(cb_index);
    noc_async_read_page(0, index_acc, index_ptr);
    noc_async_read_barrier();
    const volatile tt_l1_ptr uint32_t* fields =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(index_ptr) + 3 * start;

    // The largest piece that one NoC request copies.
    constexpr uint32_t zero_bytes = 8192;
    const uint32_t zeros = get_write_ptr(cb_zeros);
    for (uint32_t at = 0; at < zero_bytes; at += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), zeros + at, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();

    const uint32_t rows_ptr = get_write_ptr(cb_rows);
    // Starts to clear the rows of a board and to read its list.
    const auto fetch = [&](uint32_t board) {
        const uint32_t slot = board % 2;
        const uint32_t base = rows_ptr + slot * tokens * row_bytes, list = get_write_ptr(cb_list) + slot * list_bytes;
        const auto chunk = TensorAccessor(chunk_args, fields[3 * board], page_bytes);
        const uint32_t words = fields[3 * board + 2];
        uint32_t from = 4 * fields[3 * board + 1];
        const uint32_t to = from + 4 * (header + words);
        for (uint32_t ptr = list; from < to;) {
            const uint32_t offset = from % page_bytes;
            const uint32_t left = page_bytes - offset;
            const uint32_t bytes = to - from < left ? to - from : left;
            noc_async_read(chunk.get_noc_addr(from / page_bytes, offset), ptr, bytes);
            from += bytes;
            ptr += bytes;
        }
        for (uint32_t at = 0; at < tokens * row_bytes; at += zero_bytes) {
            noc_async_read(get_noc_addr(zeros), base + at, zero_bytes);
        }
        progress->rows[slot] = base;
        progress->list[slot] = list + 4 * header;
        progress->words[slot] = words;
    };

    cb_reserve_back(cb_rows, tiles);
    fetch(0);
    for (uint32_t board = 0; board < count; ++board) {
        noc_async_read_barrier();
        // The end of a row is 8 bytes off the alignment of a copy, and so is this source.
        constexpr uint32_t tail = row_bytes - 4 * shared;
        static_assert(tail % 16 == 8);
        const uint32_t base = progress->rows[board % 2];
        const uint32_t* from = reinterpret_cast<const uint32_t*>(progress->list[board % 2]) - header;
        volatile tt_l1_ptr uint32_t* same = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + tail);
        for (uint32_t i = 0; i < shared; ++i) {
            same[i] = from[i];
        }
        static_cast<void>(same[shared - 1]);
        const uint64_t copy = get_noc_addr(base + tail);
        for (uint32_t row = 1; row < tokens; ++row) {
            noc_async_read(copy, base + row * row_bytes + tail, 4 * shared);
        }
        noc_async_read_barrier();
        progress->ready = board + 1;

        // The next board arrives while the processors fill in this one.
        if (board + 1 < count) {
            cb_reserve_back(cb_rows, 2 * tiles);
            fetch(board + 1);
        }
        fill_share<0>(progress, board);
        for (uint32_t i = 1; i < PROCESSORS; ++i) {
            while (progress->done[i] <= board) {
            }
        }
        cb_push_back(cb_rows, tiles);
    }
}
