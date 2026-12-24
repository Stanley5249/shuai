use std::collections::HashMap;

use super::{Opening, ROUND, plan_opening};
use crate::prelude::*;

/// Plays an opening by the rules of the game and returns the tiles it captured.
fn play(setup: &Setup, opening: &Opening) -> usize {
    let mut game = Game::new(setup).unwrap();
    let mut moves = opening.moves.iter().peekable();
    for turn in 0..ROUND {
        if let Some(&next) = moves.next_if(|next| next.turn == turn) {
            let attack = Attack {
                start: next.start,
                end: next.end,
                half: false,
            };
            game.push_attack(0, attack, 0);
        }
        game.tick();
    }
    let score = game.scores().into_iter().find(|score| score.player == 0);
    score.unwrap().land as usize - 1
}

#[test]
fn openings_capture_what_they_promise_on_generated_maps() {
    let mut full = 0;
    for seed in 0..40 {
        let setup = random_map(&[1, 2], seed);
        let game = Game::new(&setup).unwrap();
        let opening = Opening::for_view(&game.view(0, false)).unwrap();
        assert_eq!(play(&setup, &opening), opening.captures, "map {seed}");
        full += usize::from(opening.captures == 24);
    }
    assert!(full >= 30, "only {full} of 40 maps have a full opening");
}

/// Finds the most captures on corridors that meet at the general, by trying every
/// departure into each of them.
struct Star {
    arms: [usize; 4],
    known: HashMap<([usize; 4], usize, usize), usize>,
}

impl Star {
    fn captures(&mut self, owned: [usize; 4], turn: usize, taken: usize) -> usize {
        if turn >= ROUND {
            return 0;
        }
        if let Some(&known) = self.known.get(&(owned, turn, taken)) {
            return known;
        }
        let mut most = self.captures(owned, turn + 1, taken);
        for arm in 0..4 {
            for captures in 1..=(turn / 2 - taken).min(self.arms[arm] - owned[arm]) {
                let end = turn + owned[arm] + captures;
                if end <= ROUND {
                    let mut owned = owned;
                    owned[arm] += captures;
                    most = most.max(captures + self.captures(owned, end, turn / 2));
                }
            }
        }
        self.known.insert((owned, turn, taken), most);
        most
    }
}

#[test]
fn openings_are_optimal_on_stars() {
    for arms in [
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [24, 0, 0, 0],
        [13, 13, 0, 0],
        [2, 24, 0, 0],
        [1, 2, 3, 24],
        [6, 6, 6, 6],
        [1, 1, 11, 11],
        [3, 5, 7, 9],
    ] {
        let grid = Grid {
            width: 49,
            height: 49,
        };
        let general = grid.size() / 2;
        let mut passable = vec![false; grid.size()];
        for (length, step) in arms.into_iter().zip([-1, 1, -49, 49]) {
            let mut tile = general;
            for _ in 0..length {
                tile = tile.strict_add_signed(step);
                passable[tile] = true;
            }
        }
        let mut star = Star {
            arms,
            known: HashMap::new(),
        };
        let opening = plan_opening(grid, general, &passable);
        assert!(opening.is_optimal, "{arms:?}");
        assert_eq!(opening.captures, star.captures([0; 4], 0, 0), "{arms:?}");
    }
}
