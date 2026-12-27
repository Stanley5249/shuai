use std::cell::RefCell;
use std::sync::Arc;

use fastrand::Rng;
use shuai_net::{CELLS, Foresight, Frame, Observer, PASS, TOKENS};
use shuai_sim::prelude::*;

use crate::bf16::Bf16;
use crate::loss::Truth;

/// One player of a running game, as the network sees it.
#[derive(Clone)]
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
        Self::from_view(&game.view(player, false), rng).expect("a player sees the own general")
    }

    /// Takes a seat from its first view.
    ///
    /// Returns `None` if the game is not for two on a board that the card can take.
    pub fn from_view(view: &View, rng: &mut Rng) -> Option<Self> {
        let frame = Frame::new(view.grid)?;
        if !frame.is_fast_board() {
            return None;
        }
        let frame = Frame::random(frame.grid(), rng);
        let observer = Observer::new(view, frame)?;
        let valid_slots = (0..view.grid.size())
            .map(|tile| u16::try_from(observer.frame().slot(tile)).expect("slots are few"))
            .collect();
        let mut seat = Self {
            valid_slots,
            player: view.player,
            observer,
            first_contact: None,
            first_sighting: None,
        };
        seat.observe(view);
        Some(seat)
    }

    /// Takes the other seat with a guess of what its player knows.
    pub fn opposite(&self, observer: Observer) -> Self {
        Self {
            player: 1 - self.player,
            valid_slots: Arc::clone(&self.valid_slots),
            observer,
            first_contact: None,
            first_sighting: None,
        }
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
            self.watch(view);
        });
    }

    /// Takes in the view of a later turn.
    pub fn watch(&mut self, view: &View) {
        self.observer.update(view);
        self.observe(view);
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

impl Seat {
    /// Returns the slot and scaled army of each owned tile.
    pub fn board(&self, game: &Game) -> Vec<(u16, f32)> {
        (self.valid_slots.iter().enumerate())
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
