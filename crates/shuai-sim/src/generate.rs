//! Generates playable maps and connected terrain for navigation tests.

mod connected;
mod ladder;

pub use connected::{connected_mountains, spanning_tree_map};
pub use ladder::random_map;
