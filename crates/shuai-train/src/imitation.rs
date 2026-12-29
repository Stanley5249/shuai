use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use fastrand::Rng;
use rayon::prelude::*;
use shuai_net::{Network, ObservationSchema};

use crate::device::{BOARD_INPUTS, BOARD_OUTPUTS, BOARDS, Batch, Device};
use crate::library::{self, Example, Reader, Record};
use crate::loss::{Lesson, logits};
use crate::optimizer::Optimizer;
use crate::save;
use crate::seat::Labels;
use shuai_search::softmax;

/// Games that are read at the same time. A batch takes one turn from some of them, so the
/// boards of a batch have little in common.
const READERS: usize = 16 * BOARDS;
/// The most turns between two boards of a game. With every turn, the network learned to
/// recognize the games of the last batches, and with them their winners.
const SKIP: u32 = 24;
/// How much the winner counts, compared with the move. Each game has only one.
const WIN_WEIGHT: f32 = 0.1;
const RATE: f32 = 6e-4;
const WARMUP: f32 = 200.0;
const MOST_GRADIENT: f32 = 1.0;
const AVERAGE_KEEP: f32 = 0.999;
/// How much the moves of a player who lost count.
const LOSER_WEIGHT: f32 = 0.25;
const REPORT: usize = 100;
/// One in so many games only checks the network.
const CHECKED: usize = 50;

/// How well a network predicts a batch.
#[derive(Default, Clone, Copy)]
struct Score {
    boards: f32,
    loss: f32,
    right: f32,
    win_error: f32,
    general: f32,
}

impl Score {
    fn plus(self, other: Self) -> Self {
        Self {
            boards: self.boards + other.boards,
            loss: self.loss + other.loss,
            right: self.right + other.right,
            win_error: self.win_error + other.win_error,
            general: self.general + other.general,
        }
    }

    fn show(self) -> String {
        let share = |sum: f32| sum / self.boards.max(1.0);
        format!(
            "loss {:.3}, right {:.1}%, win error {:.3}, general {:.1}%",
            share(self.loss),
            100.0 * share(self.right),
            share(self.win_error),
            100.0 * share(self.general)
        )
    }
}

/// Teaches a network to play like the players of recorded games.
pub fn imitate(
    python: &str,
    first: &Network,
    folder: &Path,
    output: &Path,
    time: Duration,
    origin: &serde_json::Value,
) -> Result<(), Box<dyn Error>> {
    let shape = first.shape();
    let schema = first.schema();
    let weights = first.weights().to_vec();
    let mut library = library::read(folder)?;
    let checked = validation_count(library.len())?;
    Rng::with_seed(0).shuffle(&mut library);
    let checks = library.split_off(library.len() - checked);
    let mut readers = open(&library, READERS, schema);
    let mut checkers = open(&checks, BOARDS, schema);

    let mut device = Device::start(python, shape, &weights)?;
    let native_opt = device.uses_native_optimizer();
    let mut optimizer = (!native_opt).then(|| Optimizer::new(shape, weights.clone(), AVERAGE_KEEP));
    if native_opt {
        device.init_optimizer(&weights, AVERAGE_KEEP)?;
    }
    let started = Instant::now();
    let mut score = Score::default();
    let mut last_report = Instant::now();
    for step in 1.. {
        let done = started.elapsed().as_secs_f32() / time.as_secs_f32();
        let start = (step * BOARDS) % READERS;
        let batch = &mut readers[start..start + BOARDS];
        let examples = read(&mut device, batch, &library);
        let batch = device.learn()?;
        score = score.plus(grade(&examples, batch));
        let warmup = (step as f32 / WARMUP).min(1.0);
        // Falls to a twentieth along a half cosine.
        let fall = 0.05 + 0.95 * (0.5 + 0.5 * (std::f32::consts::PI * done.min(1.0)).cos());
        let rate = RATE * warmup * fall;
        let norm = if let Some(optimizer) = &mut optimizer {
            let gradient = device.backward()?;
            optimizer.step(gradient, rate, MOST_GRADIENT)
        } else {
            device.step(rate, MOST_GRADIENT, AVERAGE_KEEP)?
        };

        if step % REPORT == 0 || done >= 1.0 {
            if let Some(optimizer) = &optimizer {
                device.load(&optimizer.average)?;
            } else {
                device.use_average()?;
            }
            let mut check = Score::default();
            for _ in 0..4 {
                let examples = read(&mut device, &mut checkers, &checks);
                let batch = device.learn()?;
                check = check.plus(grade(&examples, batch));
            }
            let speed = (REPORT * BOARDS) as f64 / last_report.elapsed().as_secs_f64();
            println!(
                "step {step}, {:.0} s, {speed:.0} boards/s, gradient {norm:.2}: {} | new games: {}",
                started.elapsed().as_secs_f32(),
                score.show(),
                check.show()
            );
            score = Score::default();
            let average = if let Some(optimizer) = &optimizer {
                optimizer.average.clone()
            } else {
                device.export_average()?.to_vec()
            };
            let mut origin = origin.clone();
            origin["step"] = serde_json::json!(step);
            save(output, shape, schema, &average, origin, done >= 1.0)?;
            last_report = Instant::now();
            if native_opt {
                device.use_weights()?;
            }
        }
        if let Some(optimizer) = &optimizer {
            device.load(&optimizer.weights)?;
        }
        if done >= 1.0 {
            break;
        }
    }
    Ok(())
}

fn validation_count(games: usize) -> Result<usize, &'static str> {
    if games < 2 {
        return Err(
            "imitation needs at least two usable games, one for training and one for validation",
        );
    }
    Ok((games / CHECKED).max(1))
}

#[test]
fn training_and_validation_each_need_a_game() {
    validation_count(0).unwrap_err();
    validation_count(1).unwrap_err();
    assert_eq!(validation_count(2), Ok(1));
    assert_eq!(validation_count(10), Ok(1));
    assert_eq!(validation_count(100), Ok(2));
}

fn open(library: &[Arc<Record>], count: usize, schema: ObservationSchema) -> Vec<Reader> {
    (0..count as u64)
        .into_par_iter()
        .map(|seed| Reader::new(library, schema, Rng::with_seed(seed)))
        .collect()
}

/// Writes one turn of each reader into the device's inputs.
fn read(
    device: &mut Device,
    readers: &mut [Reader],
    library: &[Arc<Record>],
) -> Vec<Option<Example>> {
    (readers.par_iter_mut())
        .zip(device.inputs().par_chunks_exact_mut(BOARD_INPUTS))
        .map(|(reader, inputs)| {
            reader.seat().encode(inputs);
            let example = reader.example();
            reader.skip(SKIP, library);
            example
        })
        .collect()
}

fn grade(examples: &[Option<Example>], Batch { outputs, slopes }: Batch<'_>) -> Score {
    let valid = examples.iter().filter(|e| e.is_some()).count().max(1);
    let share = 1.0 / valid as f32;
    (examples.par_iter())
        .zip(outputs.par_chunks_exact(BOARD_OUTPUTS))
        .zip(slopes.par_chunks_exact_mut(BOARD_OUTPUTS))
        .map(|((example, outputs), slopes)| {
            let mut lesson = Lesson::new(outputs);
            let Some(example) = example else {
                lesson.finish(0.0, slopes);
                return Score::default();
            };
            let weight = if example.won { 1.0 } else { LOSER_WEIGHT };
            let chances = softmax(&logits(lesson.answer(), &example.actions));
            for (index, (&action, chance)) in example.actions.iter().zip(&chances).enumerate() {
                let slope = chance - f32::from(u8::from(index == example.choice));
                lesson.push_action(action.into(), weight * slope);
            }
            let win_error = lesson.learn_win(f32::from(u8::from(example.won)), WIN_WEIGHT);
            let general = lesson.learn_truth(&example.truth, 1.0);
            lesson.finish(share, slopes);
            let best = (0..chances.len()).max_by(|&a, &b| chances[a].total_cmp(&chances[b]));
            Score {
                boards: 1.0,
                loss: -chances[example.choice].max(1e-9).ln(),
                right: f32::from(u8::from(best == Some(example.choice))),
                win_error,
                general,
            }
        })
        .reduce(Score::default, Score::plus)
}
