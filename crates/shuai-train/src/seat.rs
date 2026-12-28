//! What learning reads from a seat, besides what its player sees.

use std::sync::Arc;

use shuai_net::{CELLS, Foresight, Observer, TOKENS};
pub use shuai_search::Seat;
use shuai_sim::prelude::*;

use crate::bf16::Bf16;
use crate::loss::Truth;

/// Labels and encodings of a [`Seat`] for the card.
pub trait Labels {
    fn encode(&self, inputs: &mut [Bf16]);

    /// Reads what the fog hides. `home` is the opponent's general.
    fn truth(&self, game: &Game, home: usize) -> Truth;

    /// Returns the slot and scaled army of each owned tile.
    fn board(&self, game: &Game) -> Vec<(u16, f32)>;
}

impl Labels for Seat {
    fn encode(&self, inputs: &mut [Bf16]) {
        encode_observer(&self.observer, inputs);
    }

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

/// Encodes any `24x24` fast-path [`Observer`] directly into BF16 device input slots.
pub fn encode_observer(observer: &Observer, inputs: &mut [Bf16]) {
    observer.encode_mapped(observer.frame(), inputs, Bf16::default(), Bf16::from);
}

#[cfg(test)]
mod tests {
    use fastrand::Rng;

    use super::*;
    use crate::device::BOARD_INPUTS;

    #[test]
    fn direct_bf16_encoding_matches_f32_path_bit_for_bit() {
        let setup = random_map(&[1, 2], 19);
        let mut game = Game::new(&setup).unwrap();
        let mut rng = Rng::with_seed(19);
        let mut seat = Seat::new(&game, 0, &mut rng);
        for _ in 0..80 {
            let actions = seat.actions();
            let chosen = actions
                .first()
                .and_then(|&a| seat.observer.frame().attack(a.into()));
            if let Some(attack) = chosen {
                game.push_attack(0, attack, 1);
            }
            game.tick();
            seat.observer.moved(chosen);
            seat.update(&game);
        }
        let mut f32_buf = vec![0.0_f32; BOARD_INPUTS];
        seat.observer.encode(&mut f32_buf);
        let expected: Vec<Bf16> = f32_buf.into_iter().map(Bf16::from).collect();
        let mut actual = vec![Bf16::default(); BOARD_INPUTS];
        seat.encode(&mut actual);
        assert_eq!(actual, expected);
    }
}
