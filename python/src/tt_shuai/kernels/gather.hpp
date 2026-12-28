// Shares the work of filling in a sparse board between the five processors of a core.
//
// Storing one number takes a processor about 13 cycles, so two of them would take longer than
// everything else in the op. The reader prepares a board and raises `ready`. Every processor then
// stores its fifth of the list and raises its own `done`.

#pragma once

#include <cstdint>

constexpr uint32_t PROCESSORS = 5;

struct Progress {
    // Boards that the reader has prepared.
    uint32_t ready;
    uint32_t done[PROCESSORS];
    // For the two boards in memory: where the rows start, and the words of the list.
    uint32_t rows[2];
    uint32_t list[2];
    uint32_t words[2];
};

template <uint32_t processor>
inline void fill_share(volatile tt_l1_ptr Progress* progress, uint32_t board) {
    while (progress->ready <= board) {
    }
    const uint32_t slot = board % 2;
    const uint32_t base = progress->rows[slot], words = progress->words[slot];
    const uint32_t* const all = reinterpret_cast<const uint32_t*>(progress->list[slot]);
    const uint32_t* list = all + words * processor / PROCESSORS;
    const uint32_t* const end = all + words * (processor + 1) / PROCESSORS;
    // The compiler reads back every number of two bytes, which triples the time. One at the end is
    // enough here, because nothing reads these rows before.
    const auto put = [base](uint32_t word) {
        asm volatile("sh %0, 0(%1)" : : "r"(word), "r"(base + (word >> 16)) : "memory");
    };
    const bool any = list < end;
    for (; list + 4 <= end; list += 4) {
        // Loading ahead hides the latency of L1.
        const uint32_t a = list[0], b = list[1], c = list[2], d = list[3];
        put(a);
        put(b);
        put(c);
        put(d);
    }
    for (; list < end; ++list) {
        put(*list);
    }
    if (any) {
        static_cast<void>(*reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(base + (end[-1] >> 16)));
    }
    progress->done[processor] = board + 1;
}
