use std::cell::RefCell;

use fastrand::Rng;
use shuai_net::{Frame, Observer, PASS};
use shuai_sim::prelude::*;

use crate::bf16::Bf16;
use crate::device::BOARD_INPUTS;
use crate::loss::Truth;

/// One player of a running game, as the network sees it.
pub struct Seat {
    pub player: usize,
    pub observer: Observer,
}

impl Seat {
    /// Takes a seat in a game for two, on a board that is turned at random.
    pub fn new(game: &Game, player: usize, rng: &mut Rng) -> Self {
        let view = game.view(player, false);
        let frame = Frame::random(view.grid, rng);
        let observer = Observer::new(&view, frame).expect("a player sees the own general");
        Self { player, observer }
    }

    pub fn update(&mut self, game: &Game) {
        self.observer.update(&game.view(self.player, false));
    }

    pub fn encode(&self, inputs: &mut [Bf16]) {
        thread_local! {
            static NUMBERS: RefCell<Vec<f32>> = RefCell::new(vec![0.0; BOARD_INPUTS]);
        }
        NUMBERS.with_borrow_mut(|numbers| {
            self.observer.encode(numbers);
            for (input, &number) in inputs.iter_mut().zip(numbers.iter()) {
                *input = number.into();
            }
        });
    }

    /// Returns the actions that the rules allow, with the pass at the end.
    pub fn actions(&self) -> Vec<u16> {
        (self.observer.actions().chain([PASS]))
            .map(|action| u16::try_from(action).expect("actions are few"))
            .collect()
    }

    /// Reads what the fog hides. `home` is the opponent's general.
    pub fn truth(&self, game: &Game, home: usize) -> Truth {
        let frame = self.observer.frame();
        let enemy = 1 - self.player;
        Truth {
            general: frame.slot(home),
            land: (0..game.grid().size())
                .filter(|&tile| game.owner(tile) == Some(enemy))
                .map(|tile| u16::try_from(frame.slot(tile)).expect("slots are few"))
                .collect(),
        }
    }
}
