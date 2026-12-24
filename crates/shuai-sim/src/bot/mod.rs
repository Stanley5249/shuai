//! Bots that decide one move per turn from what their player sees.

use crate::arena::Bot;

mod expander;

pub use expander::expander;

/// The names that [`create`] knows.
pub const NAMES: [&str; 2] = ["idle", "expander"];

/// Returns a new bot by name, ready for one game.
#[must_use]
pub fn create(name: &str) -> Option<Bot<'static>> {
    match name {
        "idle" => Some(Box::new(|_| None)),
        "expander" => Some(Box::new(expander)),
        _ => None,
    }
}
