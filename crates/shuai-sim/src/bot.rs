//! Bots that decide one move per turn from what their player sees.

use crate::game::Attack;
use crate::view::View;

/// Plays one player of a simulated game.
///
/// Every function from a view to a move is a bot, and a closure can carry memory.
pub trait Bot: Send {
    /// Decides the next move from what the player sees now.
    fn decide(&mut self, view: &View) -> Option<Attack>;

    /// Observes a turn without needing to make a decision, such as a missed live turn.
    fn watch(&mut self, view: &View, _played: Option<Attack>) {
        self.decide(view);
    }
}

impl<F: FnMut(&View) -> Option<Attack> + Send> Bot for F {
    fn decide(&mut self, view: &View) -> Option<Attack> {
        self(view)
    }
}
