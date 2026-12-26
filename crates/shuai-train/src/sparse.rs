//! The sparse form in which PPO sends observations, which are mostly zero.
//!
//! A board is the numbers that its tokens share, then a word for each other number that is not
//! zero, with the byte offset in the board above the BF16 bits. Boards lie in chunks that the
//! worker sends whole. `tt-shuai/src/tt_shuai/sparse.py` describes the same form.

use rayon::prelude::*;
use shuai_net::{GLOBALS, Observer};

use crate::bf16::Bf16;
use crate::device::{BOARD_INPUTS, CHIPS, HALF};

/// Words before the list of a board: the shared numbers in pairs, padded.
const HEADER: usize = 24;
/// The card reads boards at multiples of this many words.
const ALIGN: usize = 8;
/// Words that go to one chip at a time.
pub const CHUNK: usize = 1 << 18;
/// Chunks per chip and half, which hold 10,240 words per board. Full games take about 5,500.
pub const CHUNKS: usize = 10;
/// Words of one half: chunks in order, each for every chip.
pub const HALF_WORDS: usize = CHUNKS * CHIPS * CHUNK;

const _: () = assert!(GLOBALS.div_ceil(2) <= HEADER && 2 * BOARD_INPUTS == 1 << 16);

/// Where a board is: its chunk, its first word and the length of its list.
pub type Place = [u32; 3];

/// One observation as it travels.
#[derive(Debug, Default)]
pub struct SparseBoard {
    words: Vec<u32>,
    listed: usize,
}

impl SparseBoard {
    /// Replaces the board with what `observer` sees.
    pub fn encode(&mut self, observer: &Observer) {
        // Every number fits, so that no write has to grow the list.
        self.words.resize(HEADER + BOARD_INPUTS + ALIGN, 0);
        let (header, list) = self.words.split_at_mut(HEADER);
        let mut length = 0;
        let globals = observer.encode_each(observer.frame(), Bf16::from, |index, number| {
            let bits = number.to_bits();
            list[length] = narrow(2 * index) << 16 | u32::from(bits);
            length += usize::from(bits != 0);
        });
        for (pair, word) in globals.chunks(2).zip(header) {
            *word = pair.iter().rev().fold(0, |word, &number| {
                word << 16 | u32::from(Bf16::from(number).to_bits())
            });
        }
        self.listed = length;
    }

    fn words(&self) -> &[u32] {
        &self.words[..(HEADER + self.listed).next_multiple_of(ALIGN)]
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "offsets in boards and chunks fit u32"
)]
const fn narrow(number: usize) -> u32 {
    number as u32
}

/// Copies the boards of a half into its chunks and returns how many chunks they use.
///
/// # Panics
/// Panics if a chip has more words than its chunks hold.
pub fn place(boards: &[&SparseBoard], words: &mut [u32], places: &mut [Place]) -> usize {
    const SHARE: usize = HALF / CHIPS;
    assert!(boards.len() == HALF && places.len() == HALF && words.len() == HALF_WORDS);
    let mut room: Vec<&mut [u32]> = words
        .as_chunks_mut::<CHUNK>()
        .0
        .iter_mut()
        .map(|chunk| &mut chunk[..])
        .collect();
    let mut jobs = Vec::with_capacity(HALF);
    let mut used = 0;
    for (chip, (boards, places)) in (boards.as_chunks::<SHARE>().0.iter())
        .zip(places.as_chunks_mut::<SHARE>().0)
        .enumerate()
    {
        let mut chunk = 0;
        for (&board, place) in boards.iter().zip(places) {
            let source = board.words();
            if room[chunk * CHIPS + chip].len() < source.len() {
                chunk += 1;
                assert!(chunk < CHUNKS, "the observations of a chip need more room");
            }
            let free = std::mem::take(&mut room[chunk * CHIPS + chip]);
            *place = [chunk, CHUNK - free.len(), board.listed].map(narrow);
            let (target, rest) = free.split_at_mut(source.len());
            room[chunk * CHIPS + chip] = rest;
            jobs.push((target, source));
        }
        used = used.max(chunk + 1);
    }
    (jobs.into_par_iter().with_min_len(8)).for_each(|(target, source)| {
        target.copy_from_slice(source);
    });
    used
}

#[cfg(test)]
mod tests {
    use fastrand::Rng;
    use shuai_net::INPUTS;
    use shuai_sim::prelude::*;

    use super::*;
    use crate::seat::{Seat, encode_observer};

    fn seat_after(ticks: usize, seed: u64) -> Seat {
        let mut game = Game::new(&random_map(&[1, 2], seed)).unwrap();
        let mut seat = Seat::new(&game, 0, &mut Rng::with_seed(seed));
        for _ in 0..ticks {
            let first = seat.actions()[0];
            let chosen = seat.observer.frame().attack(first.into());
            if let Some(attack) = chosen {
                game.push_attack(0, attack, 1);
            }
            game.tick();
            seat.observer.moved(chosen);
            seat.update(&game);
        }
        seat
    }

    #[expect(clippy::cast_possible_truncation, reason = "takes the halves of words")]
    fn dense(words: &[u32], [_, first, listed]: Place) -> Vec<Bf16> {
        let words = &words[first as usize..];
        let mut inputs = vec![0; BOARD_INPUTS];
        for token in inputs.as_chunks_mut::<INPUTS>().0 {
            for (index, number) in token[INPUTS - GLOBALS..].iter_mut().enumerate() {
                *number = (words[index / 2] >> (16 * (index % 2))) as u16;
            }
        }
        for word in &words[HEADER..][..listed as usize] {
            inputs[*word as usize >> 17] = *word as u16;
        }
        inputs.into_iter().map(Bf16::from_bits).collect()
    }

    #[test]
    fn placed_boards_hold_the_dense_inputs() {
        let seats: Vec<Seat> = (0..4).map(|i| seat_after(40 * i, 19 + i as u64)).collect();
        let mut boards: Vec<SparseBoard> = (0..HALF).map(|_| SparseBoard::default()).collect();
        // A second use must not see the rest of a longer list.
        for turn in [1, 0] {
            for (index, board) in boards.iter_mut().enumerate() {
                board.encode(&seats[(index + turn) % 4].observer);
            }
        }
        let mut words = vec![u32::MAX; HALF_WORDS];
        let mut places = vec![[0; 3]; HALF];
        let used = place(&boards.iter().collect::<Vec<_>>(), &mut words, &mut places);
        assert!(used > 1 && used < CHUNKS);
        for (index, &at) in places.iter().enumerate() {
            assert!((at[0] as usize) < used && (at[1] as usize).is_multiple_of(ALIGN));
            if index % 97 < 4 {
                let chunk = at[0] as usize * CHIPS + index / (HALF / CHIPS);
                let mut expected = vec![Bf16::default(); BOARD_INPUTS];
                encode_observer(&seats[index % 4].observer, &mut expected);
                assert_eq!(dense(&words[chunk * CHUNK..][..CHUNK], at), expected);
            }
        }
    }
}
