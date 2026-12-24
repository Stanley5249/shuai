//! Bots that decide one move per turn from what their player sees.

use crate::arena::Bot;

mod expander;
mod fighter;
mod memory;

#[cfg(test)]
mod tests;

pub use expander::expander;
pub use fighter::Fighter;

/// The names that [`create`] knows.
pub const NAMES: [&str; 3] = ["idle", "expander", "fighter"];

/// Returns a new bot by name, ready for one game.
#[must_use]
pub fn create(name: &str) -> Option<Bot<'static>> {
    match name {
        "idle" => Some(Box::new(|_| None)),
        "expander" => Some(Box::new(expander)),
        "fighter" => {
            let mut fighter = Fighter::default();
            Some(Box::new(move |view| fighter.decide(view)))
        }
        _ => None,
    }
}
