//! Judges the moves of many positions, to compare ways to search without playing matches.
//!
//! Every candidate plays forward from guessed worlds, as in a search, and the value of each game is
//! kept at several depths. Any smaller search is a part of these games. The judge plays the same
//! candidates from the true position to the end of the game with other luck.

use std::error::Error;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use fastrand::Rng;
use serde::{Deserialize, Serialize};
use serde_json::json;
use shuai_net::{Network, ObservationSchema};
use shuai_search::{
    Backend, Branch, Choice, SHARPNESS, Settings, Side, World, lead, tick_with_moves,
};

use super::Card;
use crate::bf16::Bf16;
use crate::ppo::Start;

/// Ticks after which the critic looks at each game.
const DEPTHS: [usize; 9] = [4, 8, 16, 24, 32, 48, 64, 96, 128];
/// Ticks that the judge plays between two looks for games that are over.
const STRETCH: usize = 40;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Sizes {
    /// Positions of each player and game.
    pub positions: usize,
    pub worlds: usize,
    /// Ticks that the games of the search play, one of [`DEPTHS`].
    pub depth: usize,
    /// Games of the judge for each candidate.
    pub judged: usize,
    /// Ticks after which the critic decides a game of the judge.
    pub patience: usize,
    pub candidates: usize,
    pub least: f32,
    /// Only positions where the second move has this share of the favorite count.
    pub second: f32,
    pub shares_luck: bool,
    /// Whether the search may start from the true position.
    pub knows_all: bool,
}

impl Default for Sizes {
    fn default() -> Self {
        Self {
            positions: 2,
            worlds: 768,
            depth: 32,
            judged: 128,
            patience: 240,
            candidates: 6,
            least: 0.01,
            second: 0.03,
            shares_luck: false,
            knows_all: false,
        }
    }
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
        "games=0,takes_advice=false,follows_advice=false,plans=0,phases=1,candidates={},least={},shares_luck={},knows_all={}",
        limits.candidates, limits.least, limits.shares_luck, limits.knows_all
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
                let choices = side.choices(&view, outputs);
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

/// Writes `positions.jsonl`, `search.f32` with `[candidate, world, depth]` for each position and
/// `judge.f32` with `[candidate, game]`. All values are for the player who decides, from -1 to 1.
pub fn fill(
    python: &str,
    network: &Network,
    seed: u64,
    games: usize,
    folder: &Path,
    settings: &str,
) -> Result<(), Box<dyn Error>> {
    let mut limits = serde_json::to_value(Sizes::default())?;
    for item in settings.split(',').filter(|item| !item.is_empty()) {
        let (key, value) = item.split_once('=').ok_or("settings need key=value")?;
        *(limits.get_mut(key)).ok_or_else(|| format!("unknown setting {key}"))? =
            serde_json::from_str(value)?;
    }
    let limits: Sizes = serde_json::from_value(limits)?;
    let depth = limits.depth;
    if !DEPTHS.contains(&depth) {
        return Err(format!("the depth must be one of {DEPTHS:?}").into());
    }
    if limits.positions == 0 || limits.worlds == 0 || limits.judged == 0 {
        return Err("positions, worlds, and judged must be at least 1".into());
    }
    fs::create_dir_all(folder)?;
    let open = |name| File::create_new(folder.join(name)).map(BufWriter::new);
    let (mut lines, mut search, mut judge) = (
        open("positions.jsonl")?,
        open("search.f32")?,
        open("judge.f32")?,
    );
    let mut card = Card::start(python, network)?;
    let samples = collect(&mut card, network.schema(), seed, games, limits)?;
    let depths: Vec<usize> = DEPTHS.into_iter().filter(|&one| one <= depth).collect();
    // Few positions at a time keep the games in memory.
    let mut samples = samples.into_iter();
    loop {
        let mut group: Vec<Sample> = samples.by_ref().take(16).collect();
        if group.is_empty() {
            break;
        }
        let started = card.team.map(group.iter_mut(), |sample| {
            let Sample {
                truth,
                side,
                outputs,
                choices,
                ..
            } = sample;
            let worlds = side.worlds(outputs, limits.worlds, Some(truth));
            let guessed = side.branches(&worlds, choices);
            let truths: Vec<World> = (0..limits.judged)
                .map(|_| World {
                    game: truth.game.clone(),
                    seats: truth.seats.clone(),
                })
                .collect();
            (guessed, side.branches(&truths, choices))
        });
        let (mut guessed, mut judged) = (Vec::new(), Vec::new());
        for (one, other) in started {
            guessed.extend(one);
            judged.extend(other);
        }
        card.play(&mut guessed, depth, None, |branch, outputs, tick| {
            if DEPTHS.contains(&tick) {
                branch.finish(outputs);
                branch.trail.push(branch.value);
            }
            if tick < depth {
                branch.advance(outputs, SHARPNESS);
            }
        })?;
        let verdicts = card.finish(judged, limits.patience)?;
        let (mut guessed, mut verdicts) = (guessed.iter(), verdicts.iter());
        for sample in &group {
            let sign = sample.sign();
            let count = sample.choices.len();
            for branch in guessed.by_ref().take(count * limits.worlds) {
                for value in &branch.trail {
                    search.write_all(&(sign * value).to_le_bytes())?;
                }
            }
            for value in verdicts.by_ref().take(count * limits.judged) {
                judge.write_all(&(sign * value).to_le_bytes())?;
            }
            serde_json::to_writer(&mut lines, &describe(sample))?;
            writeln!(lines)?;
        }
    }
    fs::write(
        folder.join("bank.json"),
        json!({"seed": seed, "games": games, "sizes": limits, "depths": depths}).to_string(),
    )?;
    Ok(())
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
