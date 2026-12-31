//! Compares fixed ways to search on new positions, and judges only the moves they disagree on.

use std::error::Error;
use std::io::Write;

use fastrand::Rng;
use serde::Serialize;
use serde_json::json;
use shuai_net::Network;
use shuai_search::{Backend, Branch, SHARPNESS, World};

use super::Card;
use super::sample::{Sample, Sizes, collect, describe};

/// One way to choose a move.
#[derive(Debug, Clone, Copy, Serialize)]
struct Selector {
    name: &'static str,
    /// Games over all candidates, and then over the two best ones.
    games: usize,
    finals: usize,
    candidates: usize,
    least: f32,
    /// One of [`DEPTHS`].
    depth: usize,
    temperature: f32,
}

/// Compares up to four moves above 3% of the favorite, with all games in one phase.
const fn plain(name: &'static str, games: usize, depth: usize, temperature: f32) -> Selector {
    Selector {
        name,
        games,
        finals: 0,
        candidates: 4,
        least: 0.03,
        depth,
        temperature,
    }
}

/// Compares up to eight moves above 0.3% of the favorite.
const fn wide(name: &'static str, games: usize, finals: usize) -> Selector {
    Selector {
        finals,
        candidates: 8,
        least: 0.003,
        ..plain(name, games, 16, 0.03)
    }
}

/// Ticks after which the critic looks at each game.
const DEPTHS: [usize; 3] = [16, 24, 32];

/// Whether a longer list of moves needs more games.
const WIDTH: [Selector; 6] = [
    plain("live", 512, 16, 0.03),
    plain("live3", 1536, 16, 0.03),
    wide("wide", 512, 0),
    wide("wide3", 1536, 0),
    wide("halving3", 512, 1024),
    plain("tiny", 64, 16, 0.03),
];
/// Whether longer games need more of them.
const DEPTH: [Selector; 7] = [
    plain("live", 512, 16, 0.03),
    plain("deep3", 1024, 24, 0.02),
    plain("deep1", 341, 24, 0.02),
    plain("deep2", 768, 32, 0.02),
    plain("cool", 512, 16, 0.02),
    plain("cool3", 1024, 16, 0.02),
    plain("small", 64, 24, 0.02),
];
/// Whether more games help when their mean counts for more.
const GAMES: [Selector; 5] = [
    plain("live", 512, 16, 0.03),
    plain("g64", 64, 16, 0.02),
    plain("g512", 512, 16, 0.02),
    plain("g1024", 1024, 16, 0.02),
    plain("g1536", 1536, 16, 0.02),
];

/// Times that each selector chooses, from other games.
const DRAWS: usize = 8;

impl Selector {
    /// Counts the choices over [`DRAWS`], from the values at each of [`DEPTHS`].
    fn tally(self, chances: &[f32], values: &[Vec<Vec<f32>>], rng: &mut Rng) -> Vec<usize> {
        let look = (DEPTHS.iter().position(|&depth| depth == self.depth))
            .expect("every selector has a listed depth");
        let mut counts = vec![0; chances.len()];
        for _ in 0..DRAWS {
            counts[self.choose(chances, &values[look], rng)] += 1;
        }
        counts
    }

    /// Chooses once from `values[candidate][world]`.
    fn choose(self, chances: &[f32], values: &[Vec<f32>], rng: &mut Rng) -> usize {
        let mut open: Vec<usize> = (0..chances.len().min(self.candidates))
            .filter(|&index| chances[index] >= self.least * chances[0])
            .collect();
        let mut worlds: Vec<usize> = (0..values[0].len()).collect();
        rng.shuffle(&mut worlds);
        let worth = |index: usize, worlds: &[usize]| {
            let sum: f32 = worlds.iter().map(|&world| values[index][world]).sum();
            chances[index].max(1e-9).ln() + sum / worlds.len() as f32 / self.temperature
        };
        let first = (self.games / open.len()).clamp(1, worlds.len());
        let mut used = first;
        if self.finals > 0 && open.len() > 2 {
            open.sort_by(|&a, &b| {
                worth(b, &worlds[..first]).total_cmp(&worth(a, &worlds[..first]))
            });
            open.truncate(2);
        }
        if self.finals > 0 {
            used = (first + self.finals / open.len()).min(worlds.len());
        }
        (open.into_iter())
            .max_by(|&a, &b| worth(a, &worlds[..used]).total_cmp(&worth(b, &worlds[..used])))
            .expect("the favorite always stays")
    }
}

/// What a trial compares.
#[derive(Debug, Clone, Copy)]
pub enum Question {
    Width,
    Depth,
    Games,
}

impl Question {
    /// Returns the selectors, and the worlds that each move needs.
    fn settle(self) -> (&'static [Selector], usize) {
        match self {
            Self::Width => (&WIDTH, 768),
            Self::Depth => (&DEPTH, 512),
            Self::Games => (&GAMES, 768),
        }
    }
}

/// Prints for each position how often each selector takes each move, and what the moves are worth.
///
/// Moves that all selectors agree on are not judged, because no difference can come from them.
pub fn run(
    python: &str,
    network: &Network,
    seed: u64,
    games: usize,
    positions: usize,
    question: Question,
) -> Result<(), Box<dyn Error>> {
    let (selectors, worlds) = question.settle();
    let most = |value: fn(&Selector) -> usize| selectors.iter().map(value).max().unwrap_or(0);
    let least = (selectors.iter().map(|one| one.least)).fold(1.0, f32::min);
    let limits = Sizes {
        positions,
        worlds,
        judged: 256,
        patience: 240,
        depth: most(|one| one.depth),
        candidates: most(|one| one.candidates),
        least,
        second: least,
    };
    let mut card = Card::start(python, network)?;
    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "{}",
        json!({"selectors": selectors, "limits": limits, "seed": seed, "games": games})
    )?;
    let mut samples = collect(&mut card, network.schema(), seed, games, limits)?.into_iter();
    loop {
        let mut group: Vec<Sample> = samples.by_ref().take(16).collect();
        if group.is_empty() {
            return Ok(());
        }
        let started = card.team.map(group.iter_mut(), |sample| {
            let worlds = sample.side.worlds(&sample.outputs, limits.worlds, None);
            sample.side.branches(&worlds, &sample.choices)
        });
        let mut branches: Vec<Branch> = started.into_iter().flatten().collect();
        card.play(
            &mut branches,
            limits.depth,
            None,
            |branch, outputs, tick| {
                if DEPTHS.contains(&tick) {
                    branch.finish(outputs);
                    branch.trail.push(branch.value);
                }
                if tick < limits.depth {
                    branch.advance(outputs, SHARPNESS);
                }
            },
        )?;
        let mut rest = branches.as_slice();
        let mut picks = Vec::with_capacity(group.len());
        let mut judged = Vec::new();
        for sample in &mut group {
            let sign = sample.sign();
            let (own, others) = rest.split_at(sample.choices.len() * limits.worlds);
            rest = others;
            let values: Vec<Vec<Vec<f32>>> = (0..own[0].trail.len())
                .map(|look| {
                    (own.chunks(limits.worlds))
                        .map(|games| games.iter().map(|game| sign * game.trail[look]).collect())
                        .collect()
                })
                .collect();
            let chances: Vec<f32> = sample.choices.iter().map(|one| one.chance).collect();
            let mut rng = Rng::with_seed(seed ^ sample.game as u64);
            let taken: Vec<Vec<usize>> = (selectors.iter())
                .map(|selector| selector.tally(&chances, &values, &mut rng))
                .collect();
            // The favorite is the move without a search.
            let mut wanted: Vec<usize> = (0..chances.len())
                .filter(|&index| index == 0 || taken.iter().any(|counts| counts[index] > 0))
                .collect();
            if wanted.len() < 2 {
                wanted.clear();
            }
            let truths: Vec<World> = (0..limits.judged)
                .map(|_| World {
                    game: sample.truth.game.clone(),
                    seats: sample.truth.seats.clone(),
                })
                .collect();
            let choices: Vec<_> = wanted.iter().map(|&i| sample.choices[i].clone()).collect();
            judged.extend(sample.side.branches(&truths, &choices));
            picks.push((taken, wanted));
        }
        let verdicts = card.finish(judged, limits.patience)?;
        let mut verdicts = verdicts.chunks(limits.judged);
        for (sample, (taken, wanted)) in group.iter().zip(picks) {
            let worth: Vec<(usize, f32)> = (wanted.into_iter())
                .map(|index| {
                    let games = verdicts.next().expect("each wanted move has games");
                    let mean = games.iter().sum::<f32>() / games.len() as f32;
                    (index, sample.sign() * mean)
                })
                .collect();
            writeln!(
                out,
                "{}",
                json!({"picks": taken, "judge": worth, "position": describe(sample)})
            )?;
        }
        out.flush()?;
    }
}
