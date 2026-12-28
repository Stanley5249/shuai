//! Generates playable maps and connected terrain for navigation tests.

mod connected;
mod ladder;

pub use connected::connected_mountains;
#[cfg(test)]
pub(crate) use ladder::index_below;
pub use ladder::random_map;
