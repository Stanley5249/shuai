//! Generates playable maps and connected terrain for navigation tests.

mod connected;
mod ladder;

pub use connected::connected_mountains;
pub use ladder::random_map;
