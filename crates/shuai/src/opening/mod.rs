//! The concrete Opening bot: plan once, execute, surrender, and await `game_over`.
//!
//! [`play_opening`] is a plain async function that Session calls for one match. It
//! owns a fresh [`GameState`](crate::game::GameState) and one plan. The
//! execution rules and their evidence are in `docs/protocol/attack-queue.md`.

mod execution;
mod plan;
mod play;

pub(crate) use plan::check_supported;
pub use play::{OpeningConfig, play_opening, play_opening_with};

#[cfg(test)]
mod delay_tests;
#[cfg(test)]
mod tests;
