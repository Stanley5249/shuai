//! Generates playable maps and connected terrain for navigation tests.

mod connected;
mod random;

pub use connected::{connected_mountains, spanning_tree_map};
pub use random::random_map;
