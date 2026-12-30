//! Habits that make the policy play in another way, for opponents that no network has learned.

use std::error::Error;

use serde::{Deserialize, Serialize};
use shuai_net::PASS;
use shuai_sim::prelude::*;

use crate::purchase::purchase;
use crate::seat::Seat;

/// How a player departs from the policy, such as `enemy=1.5` or `buys=4`.
///
/// A style reads only what its player saw.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Style {
    /// Added to the log chance of a move into known enemy land.
    pub enemy: f32,
    /// Added to the log chance of a move into neutral land.
    pub neutral: f32,
    /// Added to the log chance of a pass.
    pub pass: f32,
    /// Buys the nearest affordable city if known enemy land is at least this far from the stack.
    /// 0 never buys.
    pub buys: usize,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            enemy: 0.0,
            neutral: 0.0,
            pass: 0.0,
            buys: 0,
        }
    }
}

impl Style {
    /// Reads `key=number` pairs. An empty text is the policy itself.
    ///
    /// # Errors
    /// Returns an error for an unknown key or a number that is not finite.
    pub fn parse(text: &str) -> Result<Self, Box<dyn Error>> {
        let mut style = serde_json::to_value(Self::default())?;
        for item in text.split(',').filter(|item| !item.is_empty()) {
            let (key, number) = item.split_once('=').ok_or("a style needs key=number")?;
            *(style.get_mut(key)).ok_or_else(|| format!("unknown style setting {key}"))? =
                serde_json::from_str(number)?;
        }
        Ok(serde_json::from_value(style)?)
    }

    /// Changes the chances of `actions`, which end with the pass.
    pub fn bend(self, seat: &Seat, actions: &[u16], chances: &mut [f32]) {
        if self == Self::default() {
            return;
        }
        if let Some(attack) = self.purchase(seat)
            && let Some(code) = seat.observer.frame().action(attack)
            && let Some(place) = actions.iter().position(|&one| usize::from(one) == code)
        {
            chances.fill(0.0);
            chances[place] = 1.0;
            return;
        }
        let mut sum = 0.0;
        for (&action, chance) in actions.iter().zip(chances.iter_mut()) {
            let bias = if usize::from(action) == PASS {
                self.pass
            } else {
                let end = (seat.observer.frame().attack(action.into())).map(|attack| attack.end);
                match end.map(|tile| seat.observer.remembered_terrain(tile)) {
                    Some(Terrain::Player(owner)) if usize::from(owner) != seat.player => self.enemy,
                    Some(Terrain::Empty) => self.neutral,
                    _ => 0.0,
                }
            };
            *chance *= bias.exp();
            sum += *chance;
        }
        for chance in chances {
            *chance /= sum;
        }
    }

    fn purchase(self, seat: &Seat) -> Option<Attack> {
        if self.buys == 0 {
            return None;
        }
        let &[start, end, ..] = purchase(seat)?.as_slice() else {
            return None;
        };
        let grid = seat.observer.frame().grid();
        let is_enemy = |tile| {
            matches!(seat.observer.remembered_terrain(tile),
                Terrain::Player(owner) if usize::from(owner) != seat.player)
        };
        let is_near =
            (0..grid.size()).any(|tile| grid.distance(start, tile) < self.buys && is_enemy(tile));
        (!is_near).then_some(Attack {
            start,
            end,
            half: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use fastrand::Rng;

    use super::*;

    #[test]
    fn a_style_moves_chances_but_keeps_their_sum() {
        let mut game = Game::new(&random_map(&[1, 2], 5)).unwrap();
        let mut seat = Seat::new(&game, 0, &mut Rng::with_seed(1));
        for _ in 0..6 {
            game.tick();
            seat.update(&game);
        }
        let actions = seat.actions();
        let even = vec![1.0 / actions.len() as f32; actions.len()];
        let bent = |text: &str| {
            let mut chances = even.clone();
            Style::parse(text)
                .unwrap()
                .bend(&seat, &actions, &mut chances);
            chances
        };
        assert_eq!(bent(""), even);
        let settler = bent("neutral=2");
        assert!((settler.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(settler[0] > even[0] && settler[actions.len() - 1] < even[0]);
        Style::parse("speed=1").unwrap_err();
    }
}
