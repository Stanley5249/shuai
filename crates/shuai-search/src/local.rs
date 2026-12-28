//! Runs a search with any [`Evaluator`] on this computer.

use std::error::Error;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use shuai_net::Evaluator;

use crate::{BOARD_INPUTS, BOARD_OUTPUTS, Backend, Branch, Seat, Team};

/// While the network answers for one half of the games, the team moves the other.
const HALVES: usize = 2;

/// One [`Evaluator`] or more, and the threads that simulate the games.
pub struct Local {
    evaluator: Arc<dyn Evaluator>,
    team: Team,
    halves: [Half; HALVES],
    waited: Duration,
}

/// Buffers that go to the evaluator and come back with its answers.
struct Half {
    /// Goes to the thread of the evaluator that answers for this half.
    questions: Sender<Question>,
    inputs: Vec<f32>,
    outputs: Vec<f32>,
    answers: Receiver<Question>,
    answered: Sender<Question>,
}

struct Question {
    inputs: Vec<f32>,
    outputs: Vec<f32>,
    boards: usize,
    back: Sender<Self>,
}

/// Starts a thread that answers with `evaluator`.
fn ask(evaluator: Arc<dyn Evaluator>) -> Sender<Question> {
    let (questions, waiting) = channel::<Question>();
    std::thread::spawn(move || {
        while let Ok(mut question) = waiting.recv() {
            let inputs = &question.inputs[..question.boards * BOARD_INPUTS];
            question.outputs = evaluator.forward_batch(inputs, question.boards);
            let back = question.back.clone();
            // Nobody waits any more after a panic of the team.
            let _ = back.send(question);
        }
    });
    questions
}

impl Local {
    /// Starts to simulate on `threads`. Two evaluators of the same network share the short games,
    /// and the first one also answers for the position of the player.
    ///
    /// # Panics
    /// Panics without an evaluator.
    #[must_use]
    pub fn new(evaluators: &[Arc<dyn Evaluator>], threads: usize) -> Self {
        let questions: Vec<_> = (evaluators.iter())
            .map(|one| ask(Arc::clone(one)))
            .collect();
        Self {
            evaluator: Arc::clone(&evaluators[0]),
            team: Team::new(threads.max(1)),
            halves: std::array::from_fn(|half| {
                let (answered, answers) = channel();
                Half {
                    questions: questions[half % questions.len()].clone(),
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    answers,
                    answered,
                }
            }),
            waited: Duration::ZERO,
        }
    }

    /// Moves the branches of a half, unless they just start, and asks for their new positions.
    fn show(
        &mut self,
        half: usize,
        branches: &mut [Branch],
        step: Option<&(impl Fn(&mut Branch, &[f32]) + Sync)>,
    ) -> Result<(), Box<dyn Error>> {
        let half = &mut self.halves[half];
        let boards = 2 * branches.len();
        let mut inputs = std::mem::take(&mut half.inputs);
        inputs.resize(boards * BOARD_INPUTS, 0.0);
        let encode = |branch: &Branch, inputs: &mut [f32]| {
            for (seat, inputs) in branch.seats.iter().zip(inputs.chunks_mut(BOARD_INPUTS)) {
                seat.observer.encode(inputs);
            }
        };
        let tables = branches.iter_mut().zip(inputs.chunks_mut(2 * BOARD_INPUTS));
        if let Some(step) = step {
            let answers = half.outputs.chunks(2 * BOARD_OUTPUTS);
            self.team
                .map(tables.zip(answers), |((branch, inputs), outputs)| {
                    step(branch, outputs);
                    encode(branch, inputs);
                });
        } else {
            self.team
                .map(tables, |(branch, inputs)| encode(branch, inputs));
        }
        half.questions
            .send(Question {
                inputs,
                outputs: Vec::new(),
                boards,
                back: half.answered.clone(),
            })
            .map_err(|_| GONE.into())
    }

    fn wait(&mut self, half: usize) -> Result<(), Box<dyn Error>> {
        let clock = Instant::now();
        let half = &mut self.halves[half];
        let answer = half.answers.recv_timeout(PATIENCE).map_err(|_| GONE)?;
        half.inputs = answer.inputs;
        half.outputs = answer.outputs;
        self.waited += clock.elapsed();
        Ok(())
    }
}

/// Far longer than any batch takes.
const PATIENCE: Duration = Duration::from_secs(60);
const GONE: &str = "the evaluator no longer answers";

impl Backend for Local {
    type Output = f32;

    fn team(&mut self) -> &mut Team {
        &mut self.team
    }

    fn waited(&self) -> Duration {
        self.waited
    }

    fn answer(&mut self, seats: &[&Seat]) -> Result<Vec<Vec<f32>>, Box<dyn Error>> {
        if seats.is_empty() {
            return Ok(Vec::new());
        }
        let mut inputs = vec![0.0; seats.len() * BOARD_INPUTS];
        let boards = seats.iter().zip(inputs.chunks_mut(BOARD_INPUTS));
        (self.team).map(boards, |(seat, inputs)| seat.observer.encode(inputs));
        let clock = Instant::now();
        let outputs = self.evaluator.forward_batch(&inputs, seats.len());
        self.waited += clock.elapsed();
        Ok(outputs.chunks(BOARD_OUTPUTS).map(<[f32]>::to_vec).collect())
    }

    fn play(
        &mut self,
        branches: &mut [Branch],
        depth: usize,
        deadline: Option<Instant>,
        step: impl Fn(&mut Branch, &[f32], usize) + Sync,
    ) -> Result<(), Box<dyn Error>> {
        if branches.is_empty() {
            return Ok(());
        }
        let size = branches.len().div_ceil(HALVES);
        let mut halves: Vec<&mut [Branch]> = branches.chunks_mut(size).collect();
        for (half, branches) in halves.iter_mut().enumerate() {
            self.show(half, branches, None::<&fn(&mut Branch, &[f32])>)?;
        }
        for tick in 0..=depth {
            // Both halves have to end at the same tick, because their games are compared.
            let is_last =
                tick == depth || deadline.is_some_and(|deadline| Instant::now() >= deadline);
            for (half, branches) in halves.iter_mut().enumerate() {
                self.wait(half)?;
                if is_last {
                    let answers = self.halves[half].outputs.chunks(2 * BOARD_OUTPUTS);
                    self.team
                        .map(branches.iter_mut().zip(answers), |(branch, outputs)| {
                            step(branch, outputs, depth);
                        });
                } else {
                    let step = |branch: &mut Branch, outputs: &[f32]| step(branch, outputs, tick);
                    self.show(half, branches, Some(&step))?;
                }
            }
            if is_last {
                break;
            }
        }
        Ok(())
    }
}
