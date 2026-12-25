use std::error::Error;
use std::path::Path;
use std::time::{Duration, Instant};

use fastrand::Rng;
use rayon::prelude::*;
use shuai_net::{Answer, Network};
use shuai_sim::bot::{Bot, Fighter};
use shuai_sim::prelude::*;

use crate::bf16::Bf16;
use crate::compare::{Side, play_all, push};
use crate::device::{BOARD_INPUTS, BOARD_OUTPUTS, BOARDS, Batch, Device};
use crate::loss::{Lesson, Truth, logits, sigmoid, softmax};
use crate::optimizer::Optimizer;
use crate::save;
use crate::seat::Seat;

const TABLES: usize = BOARDS / 2;
/// The turns that all games play between two updates.
const TURNS: usize = 128;
const MOST_TURNS: u32 = 1500;
/// One in so many games is against the fighter, whose early attacks no network makes.
const GUEST_GAMES: u32 = 8;
/// How much of an estimate comes from later turns than the next one.
const TRACE: f32 = 0.9;
/// How far the chance of a move may change in one update.
const CLIP: f32 = 0.2;
/// The most surprising positions teach the most, so only this share is used.
const KEPT: f64 = 0.25;
/// The highest learning rates at the start and at the end.
const RATES: [f32; 2] = [2e-4, 2e-5];
const FIRST_RATE: f32 = 1e-4;
const ENTROPIES: [f32; 2] = [0.01, 0.001];
/// How much the result counts, compared with the move.
const WIN_WEIGHT: f32 = 0.5;
const MOST_GRADIENT: f32 = 0.267;
const AVERAGE_KEEP: f32 = 0.999;
/// An update ends early once the moves differ this much from those that were played.
const MOST_CHANGE: f32 = 0.02;
/// The learning rate grows while an average batch changes the moves less than this.
const CALM_CHANGE: f32 = 0.008;
const EXAM: Duration = Duration::from_mins(20);
/// The rounds between two saved files.
const SAVE: usize = 10;

struct Table {
    game: Game,
    homes: [usize; 2],
    seats: [Seat; 2],
    /// A bot that plays in place of the network, and for which player.
    guest: Option<(usize, Fighter)>,
    rng: Rng,
}

impl Table {
    fn new(mut rng: Rng) -> Self {
        let setup = random_map(&[1, 2], rng.u64(..));
        let game = Game::new(&setup).expect("generated maps are valid");
        let seats = [0, 1].map(|player| Seat::new(&game, player, &mut rng));
        Self {
            game,
            homes: [setup.generals[0], setup.generals[1]],
            seats,
            guest: (rng.u32(..GUEST_GAMES) == 0).then(|| (rng.usize(..2), Fighter::default())),
            rng,
        }
    }
}

/// One decision of a player.
struct Moment {
    actions: Vec<u16>,
    choice: usize,
    /// The logarithm of the chance that the player gave to this move.
    likelihood: f32,
    /// The expected result, from -1 for a loss to 1 for a win.
    value: f32,
    /// The result, if the game ended after this move.
    result: Option<f32>,
    /// Whether a guest made another move instead.
    is_guest: bool,
    truth: Truth,
}

/// A position to learn from.
struct Task {
    turn: usize,
    seat: usize,
    advantage: f32,
    goal: f32,
}

/// Improves a network by playing against itself.
pub fn practice(
    python: &str,
    first: &Network,
    output: &Path,
    time: Duration,
) -> Result<(), Box<dyn Error>> {
    let shape = first.shape();
    let mut device = Device::start(python, shape, first.weights())?;
    let mut optimizer = Optimizer::new(shape, first.weights().to_vec(), AVERAGE_KEEP);
    let mut rng = Rng::new();
    let mut tables: Vec<Table> = (0..TABLES).map(|_| Table::new(rng.fork())).collect();
    let mut inputs = vec![Bf16::default(); TURNS * BOARDS * BOARD_INPUTS];
    let started = Instant::now();
    let mut last_exam = Instant::now();
    let mut rate = FIRST_RATE;
    for round in 1.. {
        let done = (started.elapsed().as_secs_f32() / time.as_secs_f32()).min(1.0);
        let between = |[start, end]: [f32; 2]| start * (end / start).powf(done);
        let round_start = Instant::now();
        let mut moments = Vec::with_capacity(TURNS);
        let mut lengths = Vec::new();
        for inputs in inputs.as_chunks_mut::<{ BOARDS * BOARD_INPUTS }>().0 {
            moments.push(play_turn(&mut device, &mut tables, inputs, &mut lengths)?);
        }
        let values = look(&mut device, &tables)?;
        let played = round_start.elapsed().as_secs_f32();

        let tasks = choose(&moments, &values, &mut rng);
        rate = rate.min(between(RATES));
        let mut is_early = false;
        let mut change = 0.0;
        let mut entropy = 0.0;
        let mut batches = 0.0;
        for batch in tasks.as_chunks::<BOARDS>().0 {
            (batch.par_iter())
                .zip(device.inputs().par_chunks_exact_mut(BOARD_INPUTS))
                .for_each(|(task, target)| {
                    let start = (task.turn * BOARDS + task.seat) * BOARD_INPUTS;
                    target.copy_from_slice(&inputs[start..start + BOARD_INPUTS]);
                });
            let answers = device.learn()?;
            let (moved, spread) = grade(batch, &moments, between(ENTROPIES), answers);
            change += moved;
            entropy += spread;
            batches += 1.0;
            if moved > MOST_CHANGE {
                is_early = true;
                break;
            }
            let gradient = device.backward()?;
            optimizer.step(gradient, rate, MOST_GRADIENT);
            device.load(&optimizer.weights)?;
        }
        println!(
            "round {round}, {:.0} s: played {:.1} s, learned {:.1} s, {batches} batches at {rate:.1e}, change {:.4}, entropy {:.3}, {} games of {:.0} turns",
            started.elapsed().as_secs_f32(),
            played,
            round_start.elapsed().as_secs_f32() - played,
            change / batches,
            entropy / batches,
            lengths.len(),
            f64::from(lengths.iter().sum::<u32>()) / lengths.len().max(1) as f64
        );
        if is_early {
            rate *= 0.8;
        } else if change / batches < CALM_CHANGE {
            rate *= 1.05;
        }
        if round % SAVE == 0 || done >= 1.0 {
            save(output, shape, &optimizer.average)?;
        }
        if last_exam.elapsed() > EXAM || done >= 1.0 {
            for (name, other) in [
                ("the first weights", Side::Weights(first.weights())),
                ("the fighter", Side::Bot("fighter")),
            ] {
                let sides = [&Side::Weights(&optimizer.average), &other];
                let started = Instant::now();
                let tally = play_all(&mut device, sides, 1_000_000)?;
                println!(
                    "exam: {:.1}% against {name}, {} open, {:.0} s",
                    100.0 * tally.share(),
                    tally.open,
                    started.elapsed().as_secs_f32()
                );
            }
            device.load(&optimizer.weights)?;
            last_exam = Instant::now();
        }
        if done >= 1.0 {
            break;
        }
    }
    Ok(())
}

fn value(answer: Answer<'_>) -> f32 {
    2.0 * sigmoid(answer.win()) - 1.0
}

/// Encodes both seats of every table and returns the values of their positions.
fn look(device: &mut Device, tables: &[Table]) -> Result<Vec<f32>, Box<dyn Error>> {
    (tables.par_iter())
        .flat_map_iter(|table| &table.seats)
        .collect::<Vec<_>>()
        .into_par_iter()
        .zip(device.inputs().par_chunks_exact_mut(BOARD_INPUTS))
        .for_each(|(seat, inputs)| seat.encode(inputs));
    let outputs = device.answer()?;
    Ok((outputs.par_chunks_exact(BOARD_OUTPUTS))
        .map(|outputs| value(Lesson::new(outputs).answer()))
        .collect())
}

fn play_turn(
    device: &mut Device,
    tables: &mut [Table],
    inputs: &mut [Bf16],
    lengths: &mut Vec<u32>,
) -> Result<Vec<Moment>, Box<dyn Error>> {
    (tables.par_iter())
        .zip(device.inputs().par_chunks_exact_mut(2 * BOARD_INPUTS))
        .zip(inputs.par_chunks_exact_mut(2 * BOARD_INPUTS))
        .for_each(|((table, target), copy)| {
            for (seat, target) in table
                .seats
                .iter()
                .zip(target.as_chunks_mut::<BOARD_INPUTS>().0)
            {
                seat.encode(target);
            }
            copy.copy_from_slice(target);
        });
    // The faster `answer` rounds differently, which would look like a change of the moves.
    let outputs = device.learn()?.outputs;
    let turns: Vec<([Moment; 2], Option<u32>)> = (tables.par_iter_mut())
        .zip(outputs.par_chunks_exact(2 * BOARD_OUTPUTS))
        .map(|(table, outputs)| {
            let mut moments = [0, 1].map(|player| {
                let outputs = &outputs[player * BOARD_OUTPUTS..][..BOARD_OUTPUTS];
                decide(table, player, Lesson::new(outputs).answer())
            });
            for (player, moment) in moments.iter().enumerate() {
                let observer = &mut table.seats[player].observer;
                let attack = match &mut table.guest {
                    Some((guest, bot)) if *guest == player => {
                        bot.decide(&table.game.view(player, false))
                    }
                    _ => observer
                        .frame()
                        .attack(moment.actions[moment.choice].into()),
                };
                observer.moved(attack);
                push(&mut table.game, player, attack);
            }
            table.game.tick();
            let winner = table.game.winning_team();
            if winner.is_none() && table.game.turn() < MOST_TURNS {
                for seat in &mut table.seats {
                    seat.update(&table.game);
                }
                return (moments, None);
            }
            for (player, moment) in moments.iter_mut().enumerate() {
                moment.result = Some(match winner {
                    Some(team) if usize::from(team - 1) == player => 1.0,
                    Some(_) => -1.0,
                    // The game goes on in principle, so the last estimate stands.
                    None => moment.value,
                });
            }
            let length = table.game.turn();
            *table = Table::new(table.rng.fork());
            (moments, Some(length))
        })
        .collect();
    lengths.extend(turns.iter().filter_map(|(_, length)| *length));
    Ok(turns.into_iter().flat_map(|(moments, _)| moments).collect())
}

fn decide(table: &mut Table, player: usize, answer: Answer<'_>) -> Moment {
    let seat = &table.seats[player];
    let actions = seat.actions();
    let chances = softmax(&logits(answer, &actions));
    let mut rest = table.rng.f32();
    let choice = (chances.iter())
        .position(|chance| {
            rest -= chance;
            rest < 0.0
        })
        .unwrap_or(chances.len() - 1);
    Moment {
        likelihood: chances[choice].max(1e-9).ln(),
        value: value(answer),
        result: None,
        is_guest: matches!(table.guest, Some((guest, _)) if guest == player),
        truth: seat.truth(&table.game, table.homes[1 - player]),
        actions,
        choice,
    }
}

/// Estimates how much better each move was than expected, and picks the surprising ones.
fn choose(moments: &[Vec<Moment>], last_values: &[f32], rng: &mut Rng) -> Vec<Task> {
    let mut tasks: Vec<Task> = Vec::with_capacity(moments.len() * BOARDS);
    for (seat, &last) in last_values.iter().enumerate() {
        let (mut next_value, mut ahead) = (last, 0.0);
        for (turn, moments) in moments.iter().enumerate().rev() {
            let moment = &moments[seat];
            if let Some(result) = moment.result {
                (next_value, ahead) = (result, 0.0);
            }
            let advantage = next_value - moment.value + TRACE * ahead;
            if !moment.is_guest {
                tasks.push(Task {
                    turn,
                    seat,
                    advantage,
                    goal: moment.value + advantage,
                });
            }
            (next_value, ahead) = (moment.value, advantage);
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the tasks are few"
    )]
    let kept = (tasks.len() as f64 * KEPT) as usize;
    tasks.select_nth_unstable_by(kept, |a, b| b.advantage.abs().total_cmp(&a.advantage.abs()));
    tasks.truncate(kept);
    let count = kept as f32;
    let square: f32 = tasks.iter().map(|task| task.advantage.powi(2)).sum();
    let scale = 1.0 / (square / count).sqrt().max(1e-6);
    for task in &mut tasks {
        task.advantage *= scale;
    }
    rng.shuffle(&mut tasks);
    tasks
}

/// Writes the gradients of a batch. Returns how much the moves changed since they were
/// played, and their entropy.
fn grade(
    batch: &[Task],
    moments: &[Vec<Moment>],
    entropy_weight: f32,
    Batch { outputs, slopes }: Batch<'_>,
) -> (f32, f32) {
    let share = 1.0 / BOARDS as f32;
    let (change, entropy) = (batch.par_iter())
        .zip(outputs.par_chunks_exact(BOARD_OUTPUTS))
        .zip(slopes.par_chunks_exact_mut(BOARD_OUTPUTS))
        .map(|((task, outputs), slopes)| {
            let moment = &moments[task.turn][task.seat];
            let mut lesson = Lesson::new(outputs);
            let chances = softmax(&logits(lesson.answer(), &moment.actions));
            let logs: Vec<f32> = chances.iter().map(|chance| chance.max(1e-9).ln()).collect();
            let difference = logs[moment.choice] - moment.likelihood;
            let ratio = difference.exp();
            let is_clipped = if task.advantage > 0.0 {
                ratio > 1.0 + CLIP
            } else {
                ratio < 1.0 - CLIP
            };
            let pull = if is_clipped {
                0.0
            } else {
                task.advantage * ratio
            };
            let entropy = -(chances.iter().zip(&logs))
                .map(|(p, log)| p * log)
                .sum::<f32>();
            for (index, &action) in moment.actions.iter().enumerate() {
                let chosen = f32::from(u8::from(index == moment.choice));
                let slope = pull * (chances[index] - chosen)
                    + entropy_weight * chances[index] * (logs[index] + entropy);
                lesson.push_action(action.into(), slope);
            }
            lesson.learn_win(f32::midpoint(task.goal.clamp(-1.0, 1.0), 1.0), WIN_WEIGHT);
            lesson.learn_truth(&moment.truth);
            lesson.finish(share, slopes);
            (ratio - 1.0 - difference, entropy)
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    (change * share, entropy * share)
}
