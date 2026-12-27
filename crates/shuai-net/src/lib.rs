//! The Shuai network, from what a player sees to the move it makes.
//!
//! An [`Observer`] remembers one player's game and writes it as [`TOKENS`] rows of
//! numbers. A [`Network`] turns them into an [`Answer`]. Training runs the same network
//! on other hardware, so both sides share the layout that this crate defines.
//!
//! The crate has no I/O or clock. Only a [`ForkPool`] starts threads.

mod answer;
mod belief;
mod bot;
mod cpu;
mod foresight;
mod frame;
mod mcts;
mod network;
mod observer;
mod plan;
mod search;
mod strategy;
mod tactics;

pub use answer::{Answer, PASS};
pub use belief::Belief;
pub use bot::{Shuai, Thoughts};
pub use cpu::{CpuEvaluator, ForkPool};
pub use foresight::{Foresight, HORIZONS, Moves, RESOURCES, resources};
pub use frame::Frame;
pub use mcts::{Finding, Findings, LatentConfig, Replies, search as search_latent, search_views};
pub use network::{Evaluator, Network, NetworkError, Shape};
pub use observer::Observer;
pub use plan::{Plan, plans};
pub use search::{
    SEARCH_WEIGHTS, SearchConfig, SearchWeights, SelfPlayCandidate, propose_selfplay_candidates,
    rank_candidates, static_board_eval,
};
pub use strategy::{Strategy, Style};
use tactics::is_safe_move;
pub use tactics::{OpeningPlan, OpeningStep, tactical_move};

/// The default fast-path board side in tiles (24x24 -> 8x8 = 64 tokens).
/// Larger maps scale dynamically by `PATCH` without fixed padding.
pub const SIDE: usize = 24;
/// The rows and columns of the tiles that share a token.
pub const PATCH: usize = 3;
/// The tiles that share a token.
pub const CELLS: usize = PATCH * PATCH;
/// The tokens of the fast-path 24x24 board (8x8).
pub const TOKENS: usize = (SIDE / PATCH) * (SIDE / PATCH);
/// The numbers that describe a tile (including directional edges and action outcomes).
pub const CHANNELS: usize = 52;
/// The numbers that describe the whole game. Every token gets them.
pub const GLOBALS: usize = 44;
/// The numbers of a token before the first layer (`9 * 52 + 44 = 512`, 16 TT tiles).
pub const INPUTS: usize = CELLS * CHANNELS + GLOBALS;
/// The numbers of a token after the last layer. [`Answer`] names them.
pub const OUTPUTS: usize = 96;
/// The numbers of a token that only learning and imagination read. [`Foresight`] names them.
pub const FORESIGHT: usize = 128;
