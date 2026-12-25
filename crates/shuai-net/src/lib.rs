//! The Shuai network, from what a player sees to the move it makes.
//!
//! An [`Observer`] remembers one player's game and writes it as [`TOKENS`] rows of
//! numbers. A [`Network`] turns them into an [`Answer`]. Training runs the same network
//! on other hardware, so both sides share the layout that this crate defines.
//!
//! The crate has no I/O, clock or thread, so it also runs as WebAssembly.

mod answer;
mod bot;
mod frame;
mod network;
mod observer;
mod search;
mod strategy;
mod tactics;

pub use answer::{Answer, PASS};
pub use bot::{Shuai, Thoughts};
pub use frame::Frame;
pub use network::{Evaluator, Network, NetworkError, Shape};
pub use observer::Observer;
pub use search::{SEARCH_WEIGHTS, SearchWeights, rank_candidates};
use tactics::{OpeningPlan, OpeningStep, is_safe_move, tactical_move};

/// The rows and columns of the board that the network reads. Maps are at most this large.
pub const SIDE: usize = 24;
/// The rows and columns of the tiles that share a token.
pub const PATCH: usize = 3;
/// The tiles that share a token.
pub const CELLS: usize = PATCH * PATCH;
/// The tokens of a board.
pub const TOKENS: usize = (SIDE / PATCH) * (SIDE / PATCH);
/// The numbers that describe a tile.
pub const CHANNELS: usize = 32;
/// The numbers that describe the whole game. Every token gets them.
pub const GLOBALS: usize = 32;
/// The numbers of a token before the first layer.
pub const INPUTS: usize = CELLS * CHANNELS + GLOBALS;
/// The numbers of a token after the last layer. [`Answer`] names them.
pub const OUTPUTS: usize = 96;
