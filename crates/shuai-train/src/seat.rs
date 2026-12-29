//! What learning reads from a seat, besides what its player sees.

use std::sync::Arc;

use shuai_net::{CELLS, Foresight, TOKENS};
pub use shuai_search::Seat;
use shuai_sim::prelude::*;

use crate::loss::Truth;

/// Labels of a [`Seat`].
pub trait Labels {
    /// Reads what the fog hides. `home` is the opponent's general.
    fn truth(&self, game: &Game, home: usize) -> Truth;

    /// Returns the slot and scaled army of each owned tile.
    fn board(&self, game: &Game) -> Vec<(u16, f32)>;
}

impl Labels for Seat {
    fn truth(&self, game: &Game, home: usize) -> Truth {
        let enemy = 1 - self.player;
        let mut land = Vec::new();
        let mut patch_army = [0.0_f32; TOKENS];
        for (tile, &slot) in self.valid_slots().iter().enumerate() {
            if game.owner(tile) == Some(enemy) {
                land.push(slot);
                let token = usize::from(slot) / CELLS;
                if token < TOKENS {
                    patch_army[token] += game.army(tile).max(0) as f32;
                }
            }
        }
        for total in &mut patch_army {
            if *total > 0.0 {
                *total = total.ln_1p() / 8.0;
            }
        }
        Truth {
            general: usize::from(self.valid_slots()[home]),
            is_known: self.observer.enemy_home().is_some(),
            valid_slots: Arc::clone(self.valid_slots()),
            land,
            enemy_army_patch: patch_army,
        }
    }

    fn board(&self, game: &Game) -> Vec<(u16, f32)> {
        (self.valid_slots().iter().enumerate())
            .filter_map(|(tile, &slot)| {
                let is_mine = game.owner(tile)? == self.player;
                // An owned tile without an army still has an owner.
                let army = Foresight::scale_army(game.army(tile), is_mine);
                Some((
                    slot,
                    if is_mine {
                        army.max(0.01)
                    } else {
                        army.min(-0.01)
                    },
                ))
            })
            .collect()
    }
}
