#pragma once

#include "dataflow.hpp"

// Maps global tile index across a sequence of contiguous tensors described in common runtime args.
// Each entry occupies (1 + ADDRESSES) uint32 words starting at `base`: [end_tile, addr_0, ...].
template <uint32_t ADDRESSES>
class TileSpanList {
public:
    TileSpanList(uint32_t tile, uint32_t base = 0) : at_(base), first_(0) {
        while (tile >= end()) {
            advance();
        }
    }

    void seek(uint32_t tile) {
        while (tile >= end()) {
            advance();
        }
    }

    uint32_t page(uint32_t tile) const { return tile - first_; }
    uint32_t address(uint32_t which) const { return get_common_arg_val<uint32_t>(at_ + 1 + which); }

private:
    uint32_t end() const { return get_common_arg_val<uint32_t>(at_); }
    void advance() {
        first_ = end();
        at_ += 1 + ADDRESSES;
    }

    uint32_t at_;
    uint32_t first_;
};
