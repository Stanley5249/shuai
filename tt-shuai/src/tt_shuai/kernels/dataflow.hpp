#pragma once

#include "api/dataflow/dataflow_api.h"

inline void push_ones(uint32_t cb) {
    cb_reserve_back(cb, 1);
    volatile tt_l1_ptr uint32_t* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
    for (uint32_t i = 0; i < 512; ++i) {
        ones[i] = 0x3F803F80;
    }
    cb_push_back(cb, 1);
}

template <typename Accessor>
inline void read_tiles(const Accessor& source, uint32_t cb, uint32_t page, uint32_t count, uint32_t offset = 0) {
    const uint32_t bytes = get_tile_size(cb);
    uint32_t to = get_write_ptr(cb) + offset * bytes;
    for (uint32_t i = 0; i < count; ++i) {
        noc_async_read_page(page + i, source, to);
        to += bytes;
    }
}
