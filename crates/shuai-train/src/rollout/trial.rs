//! Compares fixed ways to search on new positions, and judges only the moves they disagree on.

use std::error::Error;
use std::io::Write;

use fastrand::Rng;
use serde::Serialize;
use serde_json::json;
use shuai_net::Network;

use super::bank::{Sample, Sizes, collect};
use super::{Branch, SHARPNESS, Searcher, World};

/// One way to choose a move.
#[derive(Debug, Clone, Copy, Serialize)]
struct Selector {
    name: &'static str,
    /// Games over all candidates, and then over the two best ones.
    games: usize,
    finals: usize,
    candidates: usize,
    least: f32,
}

const fn selector(
    name: &'static str,
    games: usize,
    finals: usize,
    candidates: usize,
    least: f32,
) -> Selector {
    Selector {
        name,
        games,
        finals,
        candidates,
        least,
    }
}

const SELECTORS: [Selector; 6] = [
    selector("live", 512, 0, 4, 0.03),
    selector("live3", 1536, 0, 4, 0.03),
    selector("wide", 512, 0, 8, 0.003),
    selector("wide3", 1536, 0, 8, 0.003),
    selector("halving3", 512, 1024, 8, 0.003),
    selector("tiny", 64, 0, 4, 0.03),
];
const TEMPERATURE: f32 = 0.03;
/// Times that each selector chooses, from other games.
const DRAWS: usize = 8;

impl Selector {
    /// Chooses once from `values[candidate][world]`.
    fn choose(self, chances: &[f32], values: &[Vec<f32>], rng: &mut Rng) -> usize {
        let mut open: Vec<usize> = (0..chances.len().min(self.candidates))
            .filter(|&index| chances[index] >= self.least * chances[0])
            .collect();
        let mut worlds: Vec<usize> = (0..values[0].len()).collect();
        rng.shuffle(&mut worlds);
        let worth = |index: usize, worlds: &[usize]| {
            let sum: f32 = worlds.iter().map(|&world| values[index][world]).sum();
            chances[index].max(1e-9).ln() + sum / worlds.len() as f32 / TEMPERATURE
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

/// Prints for each position how often each selector takes each move, and what the moves are worth.
///
/// Moves that all selectors agree on are not judged, because no difference can come from them.
pub fn run(
    python: &str,
    network: &Network,
    seed: u64,
    games: usize,
    positions: usize,
) -> Result<(), Box<dyn Error>> {
    let limits = Sizes {
        positions,
        worlds: 768,
        judged: 256,
        depth: 16,
        candidates: 8,
        least: 0.003,
        second: 0.003,
        shares_luck: true,
        ..Sizes::default()
    };
    let mut searcher = Searcher::start(python, network)?;
    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "{}",
        json!({"selectors": SELECTORS, "limits": limits, "seed": seed, "games": games})
    )?;
    let mut samples = collect(&mut searcher, seed, games, limits)?.into_iter();
    loop {
        let mut group: Vec<Sample> = samples.by_ref().take(16).collect();
        if group.is_empty() {
            return Ok(());
        }
        let started = searcher.card.team.map(group.iter_mut(), |sample| {
            let worlds = sample.side.worlds(&sample.outputs, limits.worlds, None);
            sample.side.branches(&worlds, &sample.choices)
        });
        let mut branches: Vec<Branch> = started.into_iter().flatten().collect();
        searcher
            .card
            .play(&mut branches, limits.depth, |branch, outputs, tick| {
                if tick == limits.depth {
                    branch.finish(outputs);
                } else {
                    branch.advance(outputs, SHARPNESS);
                }
            })?;
        let mut rest = branches.as_slice();
        let mut picks = Vec::with_capacity(group.len());
        let mut judged = Vec::new();
        for sample in &mut group {
            let sign = sample.sign();
            let (own, others) = rest.split_at(sample.choices.len() * limits.worlds);
            rest = others;
            let values: Vec<Vec<f32>> = (own.chunks(limits.worlds))
                .map(|games| games.iter().map(|game| sign * game.value).collect())
                .collect();
            let chances: Vec<f32> = sample.choices.iter().map(|one| one.chance).collect();
            let mut rng = Rng::with_seed(seed ^ sample.game as u64);
            let taken = SELECTORS.map(|selector| {
                let mut counts = vec![0_usize; chances.len()];
                for _ in 0..DRAWS {
                    counts[selector.choose(&chances, &values, &mut rng)] += 1;
                }
                counts
            });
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
        let verdicts = searcher.card.finish(judged, limits.patience)?;
        let mut verdicts = verdicts.chunks(limits.judged);
        for (sample, (taken, wanted)) in group.iter().zip(picks) {
            let worth: Vec<(usize, f32)> = (wanted.into_iter())
                .map(|index| {
                    let games = verdicts.next().expect("each wanted move has games");
                    (
                        index,
                        sample.sign() * games.iter().sum::<f32>() / games.len() as f32,
                    )
                })
                .collect();
            writeln!(
                out,
                "{}",
                json!({"picks": taken, "judge": worth, "position": super::bank::describe(sample)})
            )?;
        }
        out.flush()?;
    }
}
