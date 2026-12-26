#pragma once

#include "api/dataflow/dataflow_api.h"

// Pushes a BF16 tile with one number, given as the bits of a float.
inline void push_number(uint32_t cb, uint32_t bits) {
    cb_reserve_back(cb, 1);
    volatile tt_l1_ptr uint32_t* pairs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
    const uint32_t pair = (bits & 0xFFFF0000) | (bits >> 16);
    for (uint32_t i = 0; i < 512; ++i) {
        pairs[i] = pair;
    }
    cb_push_back(cb, 1);
}

inline void push_ones(uint32_t cb) { push_number(cb, 0x3F800000); }

template <typename Accessor>
inline void read_tiles(const Accessor& source, uint32_t cb, uint32_t page, uint32_t count, uint32_t offset = 0) {
    const uint32_t bytes = get_tile_size(cb);
    uint32_t to = get_write_ptr(cb) + offset * bytes;
    for (uint32_t i = 0; i < count; ++i) {
        noc_async_read_page(page + i, source, to);
        to += bytes;
    }
}

// Hands a buffer that already lies in this core's L1 to the compute kernel.
inline void lend(uint32_t cb, uint32_t tiles) {
    cb_reserve_back(cb, tiles);
    cb_push_back(cb, tiles);
}
