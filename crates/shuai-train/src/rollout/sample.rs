//! Positions to judge, drawn from games of the policy against itself.

use std::error::Error;

use fastrand::Rng;
use serde::Serialize;
use serde_json::json;
use shuai_net::ObservationSchema;
use shuai_search::{
    Backend, Branch, Choice, SHARPNESS, Settings, Side, World, lead, tick_with_moves,
};

use super::Card;
use crate::bf16::Bf16;
use crate::starts::Start;

/// Ticks that the judge plays between two looks for games that are over.
const STRETCH: usize = 40;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Sizes {
    /// Positions of each player and game.
    pub positions: usize,
    pub worlds: usize,
    /// Ticks that the games of the search play.
    pub depth: usize,
    /// Games of the judge for each candidate.
    pub judged: usize,
    /// Ticks after which the critic decides a game of the judge.
    pub patience: usize,
    pub candidates: usize,
    pub least: f32,
    /// Only positions where the second move has this share of the favorite count.
    pub second: f32,
}

/// A decision to study.
pub struct Sample {
    pub game: usize,
    pub truth: World,
    pub side: Side,
    pub outputs: Vec<Bf16>,
    pub choices: Vec<Choice>,
}

impl Sample {
    /// Turns values of player 0 into those of the player who decides.
    pub fn sign(&self) -> f32 {
        if self.side.seat.player == 0 {
            1.0
        } else {
            -1.0
        }
    }
}

/// Plays the policy against itself and draws decisions evenly among those with a real choice.
pub fn collect(
    card: &mut Card,
    schema: ObservationSchema,
    seed: u64,
    games: usize,
    limits: Sizes,
) -> Result<Vec<Sample>, Box<dyn Error>> {
    let quiet = Settings::parse(&format!(
        "games=0,phases=1,candidates={},least={},shares_luck=true",
        limits.candidates, limits.least
    ))?;
    let mut rng = Rng::with_seed(seed ^ 0x5eed);
    let mut running: Vec<_> = (0..games)
        .map(|game| {
            let start = Start::new(seed + game as u64, 1.0, 0.0, schema);
            let sides =
                [0, 1].map(|side| Side::new(start.seats[side].clone(), quiet, None, rng.fork()));
            let truth = World {
                game: start.game,
                seats: start.seats,
            };
            (game, truth, sides, start.limit)
        })
        .collect();
    // Every decision of a player has the same chance to stay.
    let mut kept: Vec<[(usize, Vec<Sample>); 2]> = (0..games).map(|_| Default::default()).collect();
    while !running.is_empty() {
        let seats: Vec<_> = (running.iter().flat_map(|(_, _, sides, _)| sides))
            .map(|side| &side.seat)
            .collect();
        let answers = card.answer(&seats)?;
        for ((game, truth, sides, _), answers) in running.iter_mut().zip(answers.chunks(2)) {
            let mut moves = [None; 2];
            for ((player, side), outputs) in sides.iter_mut().enumerate().zip(answers) {
                let view = truth.game.view(player, false);
                if let Some(choice) = side.quick_choice(&view) {
                    moves[player] = choice.attack;
                    continue;
                }
                let choices = side.choices(outputs);
                moves[player] = choices[0].attack;
                if choices.len() < 2 || choices[1].chance < limits.second * choices[0].chance {
                    continue;
                }
                let (count, samples) = &mut kept[*game][player];
                *count += 1;
                let slot = if samples.len() < limits.positions {
                    samples.len()
                } else {
                    rng.usize(..*count)
                };
                if slot >= limits.positions {
                    continue;
                }
                samples.truncate(limits.positions);
                let sample = Sample {
                    game: *game,
                    truth: World {
                        game: truth.game.clone(),
                        seats: truth.seats.clone(),
                    },
                    side: Side::new(side.seat.clone(), quiet, None, rng.fork()),
                    outputs: outputs.clone(),
                    choices,
                };
                if slot == samples.len() {
                    samples.push(sample);
                } else {
                    samples[slot] = sample;
                }
            }
            let executed = tick_with_moves(&mut truth.game, moves);
            for (player, side) in sides.iter_mut().enumerate() {
                side.seat.observer.moved(executed[player]);
                side.seat.update(&truth.game);
                truth.seats[player] = side.seat.clone();
            }
        }
        running.retain(|(_, truth, _, limit)| {
            truth.game.winning_team().is_none() && truth.game.turn() < *limit
        });
    }
    Ok((kept.into_iter().flatten())
        .flat_map(|(_, samples)| samples)
        .collect())
}

impl Card {
    /// Plays games until they end or `patience` runs out, and leaves their values.
    pub fn finish(
        &mut self,
        branches: Vec<Branch>,
        patience: usize,
    ) -> Result<Vec<f32>, Box<dyn Error>> {
        let mut values = vec![0.0; branches.len()];
        let mut alive: Vec<(usize, Branch)> = branches.into_iter().enumerate().collect();
        let mut played = 0;
        while !alive.is_empty() && played < patience {
            let depth = STRETCH.min(patience - played);
            let (places, mut branches): (Vec<usize>, Vec<Branch>) = alive.into_iter().unzip();
            self.play(&mut branches, depth, None, |branch, outputs, tick| {
                if tick == depth {
                    branch.finish(outputs);
                } else {
                    branch.advance(outputs, SHARPNESS);
                }
            })?;
            played += depth;
            alive = places.into_iter().zip(branches).collect();
            alive.retain(|(place, branch)| {
                values[*place] = branch.value;
                branch.game.winning_team().is_none()
            });
        }
        Ok(values)
    }
}

pub fn describe(sample: &Sample) -> serde_json::Value {
    let player = sample.side.seat.player;
    let game = &sample.truth.game;
    let sees_enemy = sample.side.seat.first_contact.is_some();
    let choices: Vec<_> = (sample.choices.iter())
        .map(|choice| {
            json!({"attack": choice.attack, "chance": choice.chance,
                "army": choice.attack.map(|attack| game.army(attack.start)),
                "target": choice.attack.map(|attack| (game.owner(attack.end), game.army(attack.end)))})
        })
        .collect();
    let sign = if player == 0 { 1.0 } else { -1.0 };
    json!({"game": sample.game, "player": player, "turn": game.turn(), "lead": sign * lead(game),
        "met": sees_enemy, "sees_general": sample.side.seat.observer.enemy_home().is_some(),
        "choices": choices})
}
