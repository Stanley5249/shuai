use std::cell::RefCell;
use std::sync::Arc;

use fastrand::Rng;
use shuai_net::{CELLS, Frame, Observer, PASS, TOKENS};
use shuai_sim::prelude::*;

use crate::bf16::Bf16;
use crate::loss::Truth;

/// One player of a running game, as the network sees it.
pub struct Seat {
    pub player: usize,
    valid_slots: Arc<[u16]>,
    pub observer: Observer,
    pub first_contact: Option<u32>,
    pub first_sighting: Option<u32>,
}

impl Seat {
    /// Takes a seat in a game for two, on a board that is turned at random.
    pub fn new(game: &Game, player: usize, rng: &mut Rng) -> Self {
        let view = game.view(player, false);
        let frame = Frame::random(view.grid, rng);
        let observer = Observer::new(&view, frame).expect("a player sees the own general");
        let valid_slots = (0..view.grid.size())
            .map(|tile| u16::try_from(observer.frame().slot(tile)).expect("slots are few"))
            .collect();
        let mut seat = Self {
            valid_slots,
            player,
            observer,
            first_contact: None,
            first_sighting: None,
        };
        seat.observe(&view);
        seat
    }

    pub fn update(&mut self, game: &Game) {
        thread_local! {
            static VIEW: RefCell<View> = const {
                RefCell::new(View {
                    player: 0,
                    grid: Grid { width: 0, height: 0 },
                    turn: 0,
                    armies: Vec::new(),
                    terrain: Vec::new(),
                    cities: Vec::new(),
                    generals: Vec::new(),
                    scores: Vec::new(),
                    attack_index: 0,
                })
            };
        }
        VIEW.with_borrow_mut(|view| {
            game.view_into(self.player, false, view);
            self.observer.update(view);
            self.observe(view);
        });
    }

    fn observe(&mut self, view: &View) {
        if self.first_contact.is_none()
            && view
                .terrain
                .contains(&Terrain::Player(u8::from(self.player == 0)))
        {
            self.first_contact = Some(view.turn);
        }
        if self.first_sighting.is_none() && self.observer.enemy_home().is_some() {
            self.first_sighting = Some(view.turn);
        }
    }

    pub fn encode(&self, inputs: &mut [Bf16]) {
        encode_observer(&self.observer, inputs);
    }

    /// Returns the actions that the rules allow, with the pass at the end.
    pub fn actions(&self) -> Vec<u16> {
        (self.observer.actions().chain([PASS]))
            .map(|action| u16::try_from(action).expect("actions are few"))
            .collect()
    }

    /// Reads what the fog hides. `home` is the opponent's general.
    pub fn truth(&self, game: &Game, home: usize) -> Truth {
        let enemy = 1 - self.player;
        let mut land = Vec::new();
        let mut patch_army = [0.0_f32; TOKENS];
        for (tile, &slot) in self.valid_slots.iter().enumerate() {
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
            general: usize::from(self.valid_slots[home]),
            is_known: self.observer.enemy_home().is_some(),
            valid_slots: Arc::clone(&self.valid_slots),
            land,
            enemy_army_patch: patch_army,
        }
    }
}

/// Encodes any `24x24` fast-path [`Observer`] directly into BF16 device input slots.
pub fn encode_observer(observer: &Observer, inputs: &mut [Bf16]) {
    observer.encode_mapped(observer.frame(), inputs, Bf16::default(), Bf16::from);
}

#[cfg(test)]
mod tests {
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
