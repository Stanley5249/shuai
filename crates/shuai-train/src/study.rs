//! Plays some decisions of a round forward, to teach the policy what a search would prefer.
//!
//! Each candidate starts short games from the true position, in which the current policy plays
//! both sides with what each player knows. The policy alone follows up on a candidate, because a
//! forced plan would give its own value to the first step. Their mean is the value of the move without a bias
//! from guessing the hidden board. Only training may do this.

use std::error::Error;

use fastrand::Rng;
use shuai_net::PASS;
use shuai_search::{Branch, SHARPNESS, Seat, Team, World};
use shuai_sim::prelude::*;

use crate::bf16::Bf16;
use crate::device::{BOARD_OUTPUTS, HALF, HALVES, Stream};
use crate::sparse::Place;

const HALF_TABLES: usize = HALF / 2;
/// Ticks that each short game plays, as in the search.
const DEPTH: usize = 16;
/// Games of each candidate. Half of them judge what the other half picks.
const GAMES: usize = 8;
/// Policy moves to compare at most, and the share of the favorite that they need.
const CANDIDATES: usize = 4;
const LEAST: f32 = 0.03;
/// How much value outweighs one nat of the policy.
const TEMPERATURE: f32 = 0.05;

/// A move to compare.
struct Candidate {
    /// The place among the actions of the decision.
    place: usize,
    attack: Option<Attack>,
    prior: f32,
}

/// A decision to play forward.
pub struct Study {
    /// The number of the decision in its round.
    pub decision: usize,
    player: usize,
    world: World,
    candidates: Vec<Candidate>,
    /// The chances of all actions when the policy played.
    chances: Vec<f32>,
}

/// What a [`Study`] found.
pub struct Finding {
    pub decision: usize,
    /// Where to move the chances of the actions. This is a direction, so it can leave 0 to 1.
    pub wanted: Vec<f32>,
    /// How much value the best move adds to the policy, on games that did not pick it.
    pub room: f32,
}

impl Study {
    /// Takes a decision with a real choice, or returns `None`.
    pub fn new(
        decision: usize,
        player: usize,
        game: &Game,
        seats: &[Seat; 2],
        actions: &[u16],
        chances: &[f32],
    ) -> Option<Self> {
        let seat = &seats[player];
        let most = chances.iter().copied().fold(0.0, f32::max);
        let mut places: Vec<usize> = (0..actions.len())
            .filter(|&place| chances[place] >= LEAST * most)
            .collect();
        places.sort_by(|&a, &b| chances[b].total_cmp(&chances[a]));
        places.truncate(CANDIDATES);
        let frame = seat.observer.frame();
        let candidates: Vec<Candidate> = (places.into_iter())
            .map(|place| Candidate {
                place,
                attack: frame.attack(actions[place].into()),
                prior: chances[place],
            })
            .collect();
        (candidates.len() > 1).then(|| Self {
            decision,
            player,
            world: World {
                game: game.clone(),
                seats: seats.clone(),
            },
            candidates,
            chances: chances.to_vec(),
        })
    }

    fn branches(&self, rng: &mut Rng) -> Vec<Branch> {
        // Every candidate meets the same luck, so that it cancels out.
        let luck: [[u64; 2]; GAMES] = std::array::from_fn(|_| [rng.u64(..), rng.u64(..)]);
        (self.candidates.iter())
            .flat_map(|candidate| {
                luck.map(|seeds| Branch {
                    game: self.world.game.clone(),
                    seats: self.world.seats.clone(),
                    forced: Some((self.player, candidate.attack)),
                    route: Vec::new(),
                    luck: seeds.map(Rng::with_seed),
                    growth: (0.0, 0.0),
                    value: 0.0,
                    trail: Vec::new(),
                })
            })
            .collect()
    }

    /// Reads `values`, which hold [`GAMES`] games of each candidate for player 0.
    fn learn(self, values: &[f32]) -> Finding {
        let sign = if self.player == 0 { 1.0 } else { -1.0 };
        let mean = |games: &[f32]| sign * games.iter().sum::<f32>() / games.len() as f32;
        let games: Vec<&[f32]> = values.chunks(GAMES).collect();
        let prior: Vec<f32> = self.candidates.iter().map(|one| one.prior).collect();
        let sum: f32 = prior.iter().sum();
        // The value of the policy's own mixture.
        let mixed = |worth: &[f32]| -> f32 {
            (prior.iter().zip(worth)).map(|(a, b)| a * b).sum::<f32>() / sum
        };
        let tilted = |worth: &[f32]| -> Vec<f32> {
            let base = mixed(worth);
            (prior.iter().zip(worth))
                .map(|(prior, worth)| prior * ((worth - base) / TEMPERATURE).exp())
                .collect()
        };
        let halves = [0, 1].map(|half| -> Vec<f32> {
            (games.iter())
                .map(|games| mean(&games[half * GAMES / 2..][..GAMES / 2]))
                .collect()
        });
        let room = [0, 1].map(|half| {
            let picks = tilted(&halves[half]);
            let best = (0..picks.len()).max_by(|&a, &b| picks[a].total_cmp(&picks[b]));
            let judged = &halves[1 - half];
            best.map_or(0.0, |best| judged[best] - mixed(judged))
        });
        let worth: Vec<f32> = games.iter().map(|games| mean(games)).collect();
        // A step in proportion to the value does not turn luck into a preference, unlike a tilt,
        // which would flatten the policy on average.
        let base = mixed(&worth);
        let before = &self.chances;
        let mut wanted = before.clone();
        for (candidate, worth) in self.candidates.iter().zip(&worth) {
            wanted[candidate.place] += candidate.prior * (worth - base) / TEMPERATURE;
        }
        Finding {
            decision: self.decision,
            wanted,
            room: f32::midpoint(room[0], room[1]),
        }
    }
}

/// Sums up a round: how many there were, and their mean room.
pub fn summary(findings: &[Finding]) -> serde_json::Value {
    let mean = |values: Vec<f32>| values.iter().sum::<f32>() / values.len().max(1) as f32;
    serde_json::json!({
        "count": findings.len(),
        "room": mean(findings.iter().map(|one| one.room).collect()),
    })
}

/// Plays all studies forward. The boards overwrite the observations of `tick` on the card.
pub fn conduct(
    stream: &mut Stream,
    team: &mut Team,
    tick: usize,
    studies: Vec<Study>,
    rng: &mut Rng,
) -> Result<Vec<Finding>, Box<dyn Error>> {
    let seeds: Vec<Rng> = studies.iter().map(|_| rng.fork()).collect();
    let started = team.map(studies.iter().zip(seeds), |(study, mut rng)| {
        study.branches(&mut rng)
    });
    let mut branches: Vec<Branch> = started.into_iter().flatten().collect();
    for branches in branches.chunks_mut(HALVES * HALF_TABLES) {
        let mut halves: Vec<&mut [Branch]> = branches.chunks_mut(HALF_TABLES).collect();
        for (half, branches) in halves.iter_mut().enumerate() {
            show(stream, team, tick, half, branches, |_, _| ())?;
        }
        for step in 0..=DEPTH {
            for (half, branches) in halves.iter_mut().enumerate() {
                stream.wait()?;
                if step < DEPTH {
                    show(stream, team, tick, half, branches, |branch, outputs| {
                        branch.advance(outputs, SHARPNESS);
                    })?;
                } else {
                    let outputs = stream.turn(half).0.as_chunks::<{ 2 * BOARD_OUTPUTS }>().0;
                    team.map(branches.iter_mut().zip(outputs), |(branch, outputs)| {
                        branch.finish(outputs);
                    });
                }
            }
        }
    }
    let mut values = branches.iter().map(|branch| branch.value);
    Ok((studies.into_iter())
        .map(|study| {
            let games = study.candidates.len() * GAMES;
            let own: Vec<f32> = values.by_ref().take(games).collect();
            study.learn(&own)
        })
        .collect())
}

/// Moves the branches of a half and starts to answer their new positions.
fn show(
    stream: &mut Stream,
    team: &mut Team,
    tick: usize,
    half: usize,
    branches: &mut [Branch],
    step: impl Fn(&mut Branch, &[Bf16]) + Sync,
) -> Result<(), Box<dyn Error>> {
    let (outputs, sheet) = stream.turn(half);
    let boards = outputs.as_chunks::<{ 2 * BOARD_OUTPUTS }>().0;
    let mut places: Vec<[Place; 2]> = team.map(
        branches.iter_mut().zip(boards).enumerate(),
        |(table, (branch, outputs))| {
            step(branch, outputs);
            [0, 1].map(|player| sheet.add(2 * table + player, &branch.seats[player].observer))
        },
    );
    // Boards without a branch still need a valid place on their chip.
    for table in branches.len()..HALF_TABLES {
        places.push(
            [0, 1].map(|player| sheet.add(2 * table + player, &branches[0].seats[player].observer)),
        );
    }
    stream.play(tick, half, places.as_flattened())
}

const _: () = assert!(PASS <= u16::MAX as usize && GAMES.is_multiple_of(2));

#[cfg(test)]
mod tests {
    use super::*;

    fn study(values: [f32; 2]) -> (Finding, Vec<f32>) {
        let mut game = Game::new(&random_map(&[1, 2], 5)).unwrap();
        let mut seats = [0, 1].map(|player| Seat::new(&game, player, &mut Rng::with_seed(1)));
        for _ in 0..6 {
            game.tick();
            for seat in &mut seats {
                seat.update(&game);
            }
        }
        let world = World { game, seats };
        let actions = world.seats[1].actions();
        let mut chances = vec![0.0; actions.len()];
        (chances[0], chances[1]) = (0.75, 0.25);
        let study = Study::new(7, 1, &world.game, &world.seats, &actions, &chances).unwrap();
        // Values belong to player 0, so the second player wants the smaller one.
        let games: Vec<f32> = values.iter().flat_map(|&one| [one; GAMES]).collect();
        (study.learn(&games), chances)
    }

    #[test]
    fn equal_moves_keep_the_policy_and_a_better_one_gains() {
        let (even, chances) = study([0.3, 0.3]);
        assert_eq!(even.decision, 7);
        for (wanted, chance) in even.wanted.iter().zip(&chances) {
            assert!((wanted - chance).abs() < 1e-6);
        }
        assert!(even.room.abs() < 1e-6);
        let (better, chances) = study([0.1, -0.1]);
        assert!(better.wanted[1] > chances[1] && better.room > 0.1);
        assert!((better.wanted.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}
