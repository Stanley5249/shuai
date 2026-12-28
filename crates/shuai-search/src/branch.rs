//! A short game that continues from a decision.

use fastrand::Rng;
use shuai_net::{Answer, Plan, Strategy, Thoughts, tactical_move};
use shuai_sim::prelude::*;

use crate::BOARD_OUTPUTS;
use crate::odds::{mean_output, move_chances, sigmoid};
use crate::seat::Seat;

/// A complete position, and what each player knows in it.
#[derive(Clone)]
pub struct World {
    pub game: Game,
    pub seats: [Seat; 2],
}

/// Queues a move that takes effect at the next tick.
pub fn push(game: &mut Game, player: usize, attack: Option<Attack>) {
    if let Some(attack) = attack {
        let index = i64::from(game.turn());
        game.push_attack(player, attack, index);
    }
}

/// Pushes both players' moves, ticks the simulator, and returns each player's actually executed
/// attack (filtering out simultaneous-capture drops so `Observer::moved` stays faithful).
pub fn tick_with_moves(game: &mut Game, chosen: [Option<Attack>; 2]) -> [Option<Attack>; 2] {
    let before = game.moves().len();
    for (player, attack) in chosen.into_iter().enumerate() {
        push(game, player, attack);
    }
    game.tick();
    let mut executed = [None; 2];
    for step in &game.moves()[before..] {
        if step.player < 2 {
            executed[step.player] = Some(Attack {
                start: step.start,
                end: step.end,
                half: step.half,
            });
        }
    }
    executed
}

/// How a side goes on after the first move of a short game.
#[derive(Debug, Clone)]
pub enum Guide {
    Policy,
    Strategy(Strategy),
    /// The policy goes on once the plan is over.
    Plan(Plan),
}

/// Returns how far player 0 leads in land, army and cities, as in the reward of PPO.
#[must_use]
pub fn lead(game: &Game) -> f32 {
    let [mut land, mut army, mut cities] = [[1.0_f32; 2]; 3];
    for score in game.scores() {
        land[score.player] += score.land as f32;
        army[score.player] += score.army as f32;
    }
    for owner in game.city_owners().flatten() {
        cities[owner] += 1.0;
    }
    let ratio = |[mine, theirs]: [f32; 2]| (mine / theirs).log10().clamp(-1.0, 1.0);
    0.3 * ratio(land) + 0.3 * ratio(army) + 0.4 * ratio(cities)
}

/// A game that continues from a decision.
pub struct Branch {
    pub game: Game,
    pub seats: [Seat; 2],
    /// The side that searches, and the move it tries first.
    pub forced: Option<(usize, Option<Attack>)>,
    /// How the side that searches goes on.
    pub guide: (usize, Guide),
    /// Each player has separate luck, so that games with the same seed differ by their moves only.
    pub luck: [Rng; 2],
    /// The weight of growth, and the lead of player 0 at the start.
    pub growth: (f32, f32),
    /// The win estimate of player 0, from -1 to 1, plus growth.
    pub value: f32,
    /// Earlier values, for a study of the depth.
    pub trail: Vec<f32>,
    /// Optional 1-tick post-move world snapshot captured for cross-turn belief reuse.
    pub tick1: Option<World>,
}

impl Branch {
    /// Plays one tick with moves that the policy samples.
    pub fn advance<N: Copy + Into<f32>>(&mut self, outputs: &[N], sharpness: f32) {
        if self.game.winning_team().is_some() {
            return;
        }
        let forced = self.forced.take();
        let moves = [0, 1].map(|player| match forced {
            Some((side, attack)) if side == player => {
                // The draw keeps the luck of candidates aligned.
                self.luck[player].f32();
                attack
            }
            _ => {
                let seat = &self.seats[player];
                if self.guide.0 == player {
                    match &mut self.guide.1 {
                        Guide::Policy => {}
                        Guide::Strategy(strategy) => {
                            let view = self.game.view(player, false);
                            let numbers = floats(board(outputs, player));
                            let thoughts = Thoughts::read(&seat.observer, &numbers);
                            return tactical_move(&view)
                                .or_else(|| strategy.choose(&view, &seat.observer, &thoughts));
                        }
                        Guide::Plan(plan) => {
                            if let Some(attack) = plan.step(&seat.observer) {
                                return Some(attack);
                            }
                            self.guide.1 = Guide::Policy;
                        }
                    }
                }
                let actions = seat.actions();
                let chances = move_chances(board(outputs, player), &actions, sharpness);
                let mut rest = self.luck[player].f32();
                let choice = chances.iter().position(|&chance| {
                    rest -= chance;
                    rest < 0.0
                });
                seat.observer
                    .frame()
                    .attack(actions[choice.unwrap_or(actions.len() - 1)].into())
            }
        });
        let executed = tick_with_moves(&mut self.game, moves);
        for (seat, attack) in self.seats.iter_mut().zip(executed) {
            seat.observer.moved(attack);
            seat.update(&self.game);
        }
    }

    /// Reads the value of the final position.
    pub fn finish<N: Copy + Into<f32>>(&mut self, outputs: &[N]) {
        let win = |player| {
            2.0 * sigmoid(mean_output(board(outputs, player), Answer::win_outputs())) - 1.0
        };
        self.value = match self.game.winning_team() {
            Some(1) => 1.0,
            Some(_) => -1.0,
            None => {
                let (weight, before) = self.growth;
                f32::midpoint(win(0), -win(1)) + weight * (lead(&self.game) - before)
            }
        };
    }
}

pub(crate) fn floats(outputs: &[impl Copy + Into<f32>]) -> Vec<f32> {
    outputs.iter().map(|&number| number.into()).collect()
}

fn board<N>(outputs: &[N], player: usize) -> &[N] {
    &outputs[player * BOARD_OUTPUTS..][..BOARD_OUTPUTS]
}
