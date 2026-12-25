//! Bots that decide one move per turn from what their player sees.

use crate::game::Attack;
use crate::view::View;

mod roster;

pub use roster::Roster;

/// Plays one player of a simulated game.
///
/// Every function from a view to a move is a bot, and a closure can carry memory.
pub trait Bot: Send {
    /// Decides the next move from what the player sees now.
    fn decide(&mut self, view: &View) -> Option<Attack>;

    /// Remembers a turn that was played before, with the move that the player made.
    ///
    /// A game that goes on from a past turn shows its bots every turn up to there. A bot
    /// whose decisions are slow can skip them here.
    fn watch(&mut self, view: &View, _played: Option<Attack>) {
        self.decide(view);
    }
}

impl<F: FnMut(&View) -> Option<Attack> + Send> Bot for F {
    fn decide(&mut self, view: &View) -> Option<Attack> {
        self(view)
    }
}
