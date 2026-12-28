//! The generals.io rules without a server: a game, what each player sees of it, and
//! the updates a server would send.
//!
//! The crate has no I/O, clock or thread, so it also runs as WebAssembly. It follows
//! the live server's current rules for mountains, cities, neutral armies and teams.
//! It leaves out swamps, deserts, tunnels, lookouts, observatories, strongholds and
//! modifiers, which the ladder games do not use.
#![cfg_attr(
    verus_only,
    feature(allocator_ext, proc_macro_hygiene, sized_hierarchy)
)]

/// Proof steps inside functions, which an ordinary build skips.
#[cfg(not(verus_only))]
macro_rules! proof {
    ($($tokens:tt)*) => {};
}
#[cfg(not(verus_only))]
macro_rules! proof_decl {
    ($($tokens:tt)*) => {};
}

pub mod arena;
pub mod bot;
mod game;
mod generate;
mod grid;
pub mod opening;
mod order;
pub mod replay;
pub mod sandbox;
mod setup;
#[cfg(test)]
mod tests;
mod turn;
pub mod update;
mod view;

/// Convenience exports for running and observing a game.
pub mod prelude {
    pub use crate::arena::play;
    pub use crate::bot::{Bot, Roster};
    pub use crate::game::{Attack, Defeat, Game, Move, Position};
    pub use crate::generate::{connected_mountains, random_map};
    pub use crate::grid::Grid;
    pub use crate::replay::{Playback, Replay, ReplayError};
    pub use crate::sandbox::{Sandbox, SandboxError};
    pub use crate::setup::{City, Setup, SetupError, check_teams};
    pub use crate::update::{GameUpdate, Updates};
    pub use crate::view::{Score, Terrain, View};
}
