"""The sparse form in which PPO sends observations, which are mostly zero.

A board is the 44 numbers that its tokens share, then the other numbers that are not zero. Each of
these is a word with the byte offset in the board in the upper half and the BF16 bits in the lower.
`crates/shuai-train/src/sparse.rs` writes the same form.
"""

import numpy as np
import numpy.typing as npt
import torch

from tt_shuai.shape import INPUTS, TOKENS

SHARED = 44
HEADER = 24
# DRAM reads need this alignment, in words.
ALIGN = 8
PAGE = 1024
CHUNK_PAGES = 256
CHUNK = PAGE * CHUNK_PAGES
# Room for 10,240 words per board on average. Boards of full games take about 5,500.
CHUNKS = 10
# Chunk, first word and the number of words after the header.
FIELDS = 3
type Words = npt.NDArray[np.uint32]


def pack(boards: torch.Tensor, chips: int, words: Words) -> tuple[Words, int]:
    """Writes BF16 boards into `[chunks, chips, CHUNK]` words.

    Returns the fields of each board and the number of chunks in use.
    """
    numbers = boards.reshape(-1, TOKENS, INPUTS).view(torch.int16).numpy()
    numbers = numbers.view(np.uint16).astype(np.uint32)
    fields = np.zeros((len(numbers), FIELDS), dtype=np.uint32)
    share = len(numbers) // chips
    used = 0
    for chip in range(chips):
        chunk = at = 0
        for board in range(chip * share, (chip + 1) * share):
            own = numbers[board, :, :-SHARED]
            row, column = own.nonzero()
            offset = (2 * (row * INPUTS + column)).astype(np.uint32)
            words_of = offset << 16 | own[row, column]
            head = np.zeros(HEADER, dtype=np.uint32)
            shared = numbers[board, 0, -SHARED:]
            head[: SHARED // 2] = shared[::2] | shared[1::2] << 16
            line = np.concatenate([head, words_of])
            size = -(-len(line) // ALIGN) * ALIGN
            if at + size > CHUNK:
                chunk, at = chunk + 1, 0
            words[chunk, chip, at : at + len(line)] = line
            fields[board] = chunk, at, len(words_of)
            at += size
        used = max(used, chunk + 1)
    return fields, used
