//! Improves a policy's moves by playing them forward.
//!
//! For each decision, every candidate starts many short games in which the policy plays both
//! sides. They start from positions that agree with all that the player knows. The mean win
//! estimate at their ends corrects the policy's own choice, so better weights also give a
//! better search.
//!
//! A [`Searcher`] decides for games that share one [`Backend`], which runs the network.

#![expect(clippy::cast_precision_loss, reason = "the counts are small")]

mod backend;
mod branch;
mod client;
mod local;
mod odds;
mod purchase;
mod searcher;
mod seat;
mod settings;
mod side;
mod style;
mod team;

use shuai_net::{INPUTS, OUTPUTS, TOKENS};

pub use backend::Backend;
pub use branch::{Branch, World, lead, push, tick_with_moves};
pub use client::{Client, Request, Rollout, requests};
pub use local::Local;
pub use odds::{mean_output, move_chances, sigmoid, softmax, softmax_in_place};
pub use purchase::purchase;
pub use searcher::Searcher;
pub use seat::Seat;
pub use settings::Settings;
pub use side::{Choice, Insight, Report, Side, Turn, Weighed};
pub use style::Style;
pub use team::{Cores, Team, run_when_idle};

/// What PPO multiplies the logits by, so that the short games play like the policy it trained.
pub const SHARPNESS: f32 = 4.0;

/// The numbers that describe a board to the network.
const BOARD_INPUTS: usize = TOKENS * INPUTS;
/// The numbers of the network's answer for a board.
const BOARD_OUTPUTS: usize = TOKENS * OUTPUTS;
