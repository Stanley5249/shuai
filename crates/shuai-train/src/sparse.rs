//! The sparse form in which PPO sends observations, which are mostly zero.
//!
//! A board is the numbers that its tokens share, then a word for each other number that is not
//! zero, with the byte offset in the board above the BF16 bits. Boards lie in chunks that the
//! worker sends whole. `python/src/tt_shuai/sparse.py` describes the same form.

use std::cell::RefCell;
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use shuai_net::{CHANNELS, GLOBALS, Observer};

use crate::bf16::Bf16;
use crate::device::{BOARD_INPUTS, CHIPS, chip_of};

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
struct SparseBoard {
    words: Vec<u32>,
    listed: usize,
}

impl SparseBoard {
    /// Replaces the board with what `observer` sees.
    fn encode(&mut self, observer: &Observer) {
        // Every number fits, so that no write has to grow the list.
        self.words
            .resize(HEADER + BOARD_INPUTS + CHANNELS + ALIGN, 0);
        let (header, list) = self.words.split_at_mut(HEADER);
        let mut length = 0;
        let globals = observer.encode_each(observer.frame(), Bf16::from, |start, cell| {
            let free = &mut list[length..][..CHANNELS];
            let mut listed = 0;
            // Zeros are written too, and the next number replaces them.
            for (number, index) in cell.iter().zip(narrow(start)..) {
                let bits = number.to_bits();
                free[listed] = index << 17 | u32::from(bits);
                listed += usize::from(bits != 0);
            }
            length += listed;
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

/// The chunks of one half while threads fill them.
pub struct Sheet<'a> {
    chips: [Mutex<Room<'a>>; CHIPS],
    /// How many chips have filled each chunk.
    filled: [AtomicUsize; CHUNKS],
    mail: Option<Mail<'a>>,
}

/// Tells the worker which chunks of a tick and half all chips have filled.
#[derive(Clone, Copy)]
pub struct Mail<'a> {
    pub commands: &'a Mutex<dyn Write + Send>,
    pub tick: usize,
    pub half: usize,
}

struct Room<'a> {
    /// What is left of each chunk, from the last chunk to the first.
    chunks: Vec<&'a mut [u32]>,
    /// How many threads still copy a board into each chunk.
    copying: [usize; CHUNKS],
}

impl<'a> Sheet<'a> {
    /// # Panics
    /// Panics if there are not [`HALF_WORDS`] words.
    pub fn new(words: &'a mut [u32]) -> Self {
        assert_eq!(words.len(), HALF_WORDS);
        let mut chips = [const { Vec::new() }; CHIPS];
        for (index, chunk) in words
            .as_chunks_mut::<CHUNK>()
            .0
            .iter_mut()
            .enumerate()
            .rev()
        {
            chips[index % CHIPS].push(&mut chunk[..]);
        }
        Self {
            chips: chips.map(|chunks| {
                Mutex::new(Room {
                    chunks,
                    copying: [0; CHUNKS],
                })
            }),
            filled: [const { AtomicUsize::new(0) }; CHUNKS],
            mail: None,
        }
    }

    /// Sends each chunk that takes no more boards, except the last ones.
    #[must_use]
    pub fn sending(mut self, mail: Mail<'a>) -> Self {
        self.mail = Some(mail);
        self
    }

    fn finish(&self, chunk: Option<usize>) {
        if let (
            Some(chunk),
            Some(Mail {
                commands,
                tick,
                half,
            }),
        ) = (chunk, self.mail)
            && self.filled[chunk].fetch_add(1, Ordering::AcqRel) + 1 == CHIPS
            && let Ok(mut commands) = commands.lock()
        {
            // A worker that is gone fails the next command.
            let _ = commands.write_all(format!("chunk {tick} {half} {chunk}\n").as_bytes());
        }
    }

    /// Writes what `observer` sees where the chip of `board` can read it.
    ///
    /// # Panics
    /// Panics if the chip has no room left.
    pub fn add(&self, board: usize, observer: &Observer) -> Place {
        thread_local! {
            static BOARD: RefCell<SparseBoard> = RefCell::default();
        }
        BOARD.with_borrow_mut(|sparse| {
            sparse.encode(observer);
            let words = sparse.words();
            let chip = &self.chips[chip_of(board)];
            let ((chunk, first, target), filled) = {
                let mut room = chip.lock().expect("copies do not fail");
                room.take(words.len())
            };
            self.finish(filled);
            target.copy_from_slice(words);
            let filled = chip.lock().expect("copies do not fail").copied(chunk);
            self.finish(filled);
            [chunk, first, sparse.listed].map(narrow)
        })
    }
}

impl<'a> Room<'a> {
    /// Returns the chunk, the first word and the place of a board, and the chunk before it if this
    /// board is the first that no longer fits there and nothing is on its way into it.
    fn take(&mut self, size: usize) -> ((usize, usize, &'a mut [u32]), Option<usize>) {
        let mut filled = None;
        if self.chunks.last().is_some_and(|free| free.len() < size) {
            let last = CHUNKS - self.chunks.len();
            self.chunks.pop();
            filled = (self.copying[last] == 0).then_some(last);
        }
        let free = (self.chunks.pop()).expect("the observations of a chip need more room");
        let (chunk, first) = (CHUNKS - 1 - self.chunks.len(), CHUNK - free.len());
        let (target, rest) = free.split_at_mut(size);
        self.chunks.push(rest);
        self.copying[chunk] += 1;
        ((chunk, first, target), filled)
    }

    /// Notes that a board has arrived, and returns its chunk if that was the last one.
    fn copied(&mut self, chunk: usize) -> Option<usize> {
        self.copying[chunk] -= 1;
        let is_open = chunk == CHUNKS - self.chunks.len();
        (!is_open && self.copying[chunk] == 0).then_some(chunk)
    }
}

#[cfg(test)]
mod tests {
    use fastrand::Rng;
    use shuai_net::INPUTS;
    use shuai_sim::prelude::*;

    use super::*;
    use crate::device::HALF;
    use crate::seat::Seat;
    use shuai_search::Team;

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
        let mut words = vec![u32::MAX; HALF_WORDS];
        let sheet = Sheet::new(&mut words);
        let sent = Mutex::new(Vec::new());
        let sheet = sheet.sending(Mail {
            commands: &sent,
            tick: 7,
            half: 1,
        });
        let places = Team::new(3).map(0..HALF, |index| {
            sheet.add(index, &seats[index % 4].observer)
        });
        let used = 1 + places.iter().map(|place| place[0]).max().unwrap() as usize;
        assert!(used > 1 && used < CHUNKS);
        let sent = String::from_utf8(sent.lock().unwrap().clone()).unwrap();
        let mut sent: Vec<&str> = sent.lines().collect();
        sent.sort_unstable();
        let expected: Vec<String> = (0..used - 1)
            .map(|one| format!("chunk 7 1 {one}"))
            .collect();
        assert_eq!(sent, expected);
        for (index, &at) in places.iter().enumerate() {
            assert!((at[0] as usize) < used && (at[1] as usize).is_multiple_of(ALIGN));
            if index % 97 < 4 {
                let chunk = at[0] as usize * CHIPS + index / (HALF / CHIPS);
                let mut expected = vec![0.0; BOARD_INPUTS];
                seats[index % 4].observer.encode(&mut expected);
                let expected: Vec<Bf16> = expected.into_iter().map(Bf16::from).collect();
                assert_eq!(dense(&words[chunk * CHUNK..][..CHUNK], at), expected);
            }
        }
    }
}
