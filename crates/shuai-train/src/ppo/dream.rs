//! Teaches the network to imagine: to follow the moves of both players in its latent space.
//!
//! Some boards of each batch start from an observation and then only read the next moves. At each
//! step the network has to answer like it would for the real position, and to know the true board
//! and economy. No observation corrects it on the way, so its errors show how far it can look.

use fastrand::Rng;
use serde::{Deserialize, Serialize};
use shuai_net::{
    Answer, CELLS, FORESIGHT, Foresight, GLOBALS, Moves, OUTPUTS, PASS, RESOURCES, TOKENS,
};

use super::decision::{Decision, Source};
use crate::bf16::Bf16;
use crate::device::{BOARD_OUTPUTS, BOARDS, CHIPS, DreamPlan, MOVE_WORDS};
use crate::loss::Lesson;
use shuai_search::Team;
use shuai_search::softmax_in_place;

const BOARD_FORESIGHT: usize = TOKENS * FORESIGHT;
/// The numbers that all tokens share lie before the entries, in pairs.
const HEADER: usize = 24;
const _: () = assert!(HEADER + Moves::ENTRIES <= MOVE_WORDS && GLOBALS.div_ceil(2) <= HEADER);

/// The ticks to imagine and how much each lesson of them counts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Weights {
    pub policy: f32,
    pub other: f32,
    pub win: f32,
    /// What the critic said about the real position, which has less noise than the result.
    pub critic: f32,
    pub board: f32,
    pub economy: f32,
    /// How often a dream does not get to know the opponent's moves.
    pub blind: f32,
}

/// What the lessons of one step say about the predictions, as sums over `boards`.
#[derive(Debug, Default, Clone, Copy)]
pub struct Score {
    pub boards: f32,
    /// Cross-entropy with the policy that played, and that policy's own entropy.
    pub policy: f32,
    pub entropy: f32,
    pub policy_boards: f32,
    pub other: f32,
    pub other_boards: f32,
    pub win: f32,
    /// The error against the critic at the real position, and that of its first answer.
    pub critic: f32,
    pub still_critic: f32,
    pub economy: f32,
    /// The error of expecting the economy of the first position.
    pub still_economy: f32,
    /// Tiles that changed hands since the first position, and how many of them are right.
    pub changed: f32,
    pub changed_right: f32,
    /// Tiles, and those whose owner is wrong.
    pub tiles: f32,
    pub wrong: f32,
    pub army: f32,
    /// The error of expecting the armies of the first position.
    pub still_army: f32,
}

impl Score {
    pub fn plus(self, other: Self) -> Self {
        Self {
            boards: self.boards + other.boards,
            policy: self.policy + other.policy,
            entropy: self.entropy + other.entropy,
            policy_boards: self.policy_boards + other.policy_boards,
            other: self.other + other.other,
            other_boards: self.other_boards + other.other_boards,
            win: self.win + other.win,
            critic: self.critic + other.critic,
            still_critic: self.still_critic + other.still_critic,
            economy: self.economy + other.economy,
            still_economy: self.still_economy + other.still_economy,
            changed: self.changed + other.changed,
            changed_right: self.changed_right + other.changed_right,
            tiles: self.tiles + other.tiles,
            wrong: self.wrong + other.wrong,
            army: self.army + other.army,
            still_army: self.still_army + other.still_army,
        }
    }

    pub fn show(self) -> serde_json::Value {
        let mean = |sum: f32| sum / self.boards.max(1.0);
        serde_json::json!({
            "boards": self.boards,
            "policy_kl": (self.policy - self.entropy) / self.policy_boards.max(1.0),
            "other_nll": self.other / self.other_boards.max(1.0),
            "win_mse": mean(self.win),
            "critic_mse": mean(self.critic),
            "still_critic_mse": mean(self.still_critic),
            "economy_mse": mean(self.economy),
            "still_economy_mse": mean(self.still_economy),
            "changed": mean(self.changed),
            "changed_right": self.changed_right / self.changed.max(1.0),
            "wrong_tiles": self.wrong / self.tiles.max(1.0),
            "army_mse": self.army / self.tiles.max(1.0),
            "still_army_mse": self.still_army / self.tiles.max(1.0),
        })
    }
}

/// Chooses where the dreams of each batch start, and writes the moves that they follow.
pub fn plan(
    team: &mut Team,
    decisions: &[Decision],
    batches: usize,
    blind: f32,
    rng: &mut Rng,
    DreamPlan {
        steps,
        boards,
        moves,
        order,
    }: DreamPlan<'_>,
) -> Vec<bool> {
    let share = boards / CHIPS;
    let chip_boards = BOARDS / 2 / CHIPS;
    let ticks = decisions.len() / BOARDS - steps;
    let mut hidden = Vec::with_capacity(batches * boards);
    let mut starts = Vec::with_capacity(batches * boards);
    for place in 0..batches * boards {
        let chip = place % boards / share;
        // Each half of a tick gives every chip a run of boards.
        let board = rng.usize(..2) * BOARDS / 2 + chip * chip_boards + rng.usize(..chip_boards);
        let start = rng.usize(..ticks) * BOARDS + board;
        let batch = place / boards * (steps + 1) * boards;
        let mut at = start;
        for step in 0..=steps {
            order[batch + step * boards + place % boards] =
                u32::try_from(at).expect("a round fits in u32");
            // A game that ends leaves no later position, so its last one stays.
            if at == start + step * BOARDS && !decisions[at].is_last() {
                at += BOARDS;
            }
        }
        starts.push(start);
        hidden.push(rng.f32() < blind);
    }
    let words = CHIPS * steps * share * MOVE_WORDS;
    team.map(
        moves[..batches * words].chunks_mut(words).enumerate(),
        |(batch, moves)| {
            for (place, &start) in starts[batch * boards..][..boards].iter().enumerate() {
                let (chip, place_in_chip) = (place / share, place % share);
                let mut ended = false;
                for step in 0..steps {
                    let decision = &decisions[start + step * BOARDS];
                    let line = (chip * steps + step) * share + place_in_chip;
                    let step_moves = if ended {
                        Moves {
                            own: PASS,
                            other: None,
                            turn: decision.turn(),
                        }
                    } else {
                        decision.moves(hidden[batch * boards + place])
                    };
                    write_moves(step_moves, &mut moves[line * MOVE_WORDS..][..MOVE_WORDS]);
                    if decision.is_last() {
                        ended = true;
                    }
                }
            }
        },
    );
    hidden
}

fn write_moves(moves: Moves, words: &mut [u32]) {
    let bits = |number: f32| u32::from(Bf16::from(number).to_bits());
    words.fill(0);
    for (pair, word) in moves.shared().chunks(2).zip(&mut *words) {
        *word = bits(pair[0]) | bits(pair[1]) << 16;
    }
    for (entry, word) in moves.entries().into_iter().zip(&mut words[HEADER..]) {
        // An entry that is missing writes a zero to an input that nothing uses.
        *word = entry.map_or((2 * UNUSED) << 16, |input| {
            (2 * u32::try_from(input).expect("a board has few inputs")) << 16 | bits(1.0)
        });
    }
}

/// An input of the moves without a meaning.
const UNUSED: u32 = 200;

/// Grades the dreams of a batch and writes the gradients of their loss into `slopes`.
///
/// Returns the scores of the first position and of each step.
pub fn grade(
    team: &mut Team,
    decisions: &[Decision],
    starts: &[u32],
    steps: usize,
    (weights, sharpness): (Weights, f32),
    outputs: &[Bf16],
    slopes: &mut [Bf16],
) -> Vec<Score> {
    let boards = starts.len();
    let columns = |part: usize| {
        if part % 2 == 1 {
            BOARD_OUTPUTS
        } else {
            BOARD_FORESIGHT
        }
    };
    // The answers and foresight of each step lie apart, each for all boards.
    let mut rests: Vec<Vec<(&[Bf16], &mut [Bf16])>> = (0..boards).map(|_| Vec::new()).collect();
    let (mut outputs, mut slopes) = (outputs, slopes);
    for part in 0..=2 * steps {
        let size = columns(part);
        let (now, later) = outputs.split_at(boards * size);
        let (now_slopes, later_slopes) = std::mem::take(&mut slopes).split_at_mut(boards * size);
        (outputs, slopes) = (later, later_slopes);
        for (rest, pair) in
            (rests.iter_mut()).zip(now.chunks(size).zip(now_slopes.chunks_mut(size)))
        {
            rest.push(pair);
        }
    }
    let scores = team.map(rests.into_iter().zip(starts), |(parts, &start)| {
        let mut parts = parts.into_iter();
        let mut scores = Vec::with_capacity(steps + 1);
        let mut lesson = Lesson::default();
        let mut end = None;
        let first = &decisions[start as usize];
        // The steps share the weight of a batch, so that longer dreams do not count more.
        let share = 1.0 / (boards * steps) as f32;
        for step in 0..=steps {
            let decision = &decisions[start as usize + step * BOARDS];
            let mut score = Score::default();
            let answers = (step > 0).then(|| parts.next().expect("each step has an answer"));
            let (sights, sight_slopes) = parts.next().expect("each step has a foresight");
            if let Some((outputs, slopes)) = answers {
                lesson.reset(outputs);
                if let Some(result) = end {
                    // The dream goes on after the game with its result, unless it has none.
                    if let Some(result) = result {
                        score.win = lesson.learn_win(result, weights.win);
                    }
                } else {
                    learn_answer(&mut lesson, decision, weights, sharpness, &mut score);
                    score.still_critic = (first.win_chance() - decision.win_chance()).powi(2);
                }
                lesson.finish(share, slopes);
            }
            if end.is_none() {
                look(
                    sights,
                    sight_slopes,
                    [first, decision],
                    weights,
                    share,
                    &mut score,
                );
            } else {
                sight_slopes.fill(Bf16::default());
            }
            if end.is_none() && decision.is_last() {
                end = Some(decision.result());
            }
            scores.push(score);
        }
        scores
    });
    (scores.into_iter()).fold(vec![Score::default(); steps + 1], |sums, scores| {
        sums.into_iter()
            .zip(scores)
            .map(|(sum, one)| sum.plus(one))
            .collect()
    })
}

fn learn_answer(
    lesson: &mut Lesson,
    decision: &Decision,
    weights: Weights,
    sharpness: f32,
    score: &mut Score,
) {
    if decision.source != Source::Rival {
        let wanted: Vec<(usize, f32)> = (decision.actions.iter().zip(&decision.chances))
            .map(|(&action, &chance)| (action.into(), chance))
            .collect();
        score.policy_boards = 1.0;
        score.policy = lesson.learn_every_action(&wanted, sharpness, weights.policy);
        score.entropy = -wanted
            .iter()
            .map(|&(_, p)| p * p.max(1e-9).ln())
            .sum::<f32>();
    }
    score.win = lesson.learn_win(decision.win_target, weights.win);
    score.critic = lesson.learn_win(decision.win_chance(), weights.critic);
    lesson.learn_value(decision.value_target, weights.win);
    // The critic saw the position, so it knows more about one move than the result tells.
    let economy = if weights.critic > 0.0 {
        &decision.expected
    } else {
        &decision.economy_target
    };
    lesson.learn_economy(economy, &decision.economy, weights.economy);
    lesson.learn_truth(&decision.truth, 0.2 * weights.board);
}

/// Learns the opponent's move, the true board and the economy of a position.
fn look(
    sights: &[Bf16],
    slopes: &mut [Bf16],
    [first, decision]: [&Decision; 2],
    weights: Weights,
    share: f32,
    score: &mut Score,
) {
    let numbers: Vec<f32> = sights.iter().copied().map(f32::from).collect();
    let sight = Foresight::new(&numbers);
    let mut slope = vec![0.0_f32; BOARD_FORESIGHT];
    score.boards = 1.0;

    // The opponent's move, out of all moves, because its options are hidden.
    let mut logits = Vec::with_capacity(PASS + 1);
    for token in numbers.as_chunks::<FORESIGHT>().0 {
        logits.extend_from_slice(&token[..8 * CELLS]);
    }
    logits.push(sight.other_action(PASS));
    softmax_in_place(&mut logits);
    if let Some(action) = decision.other_action {
        score.other_boards = 1.0;
        score.other = -logits[action].max(1e-9).ln();
        logits[action] -= 1.0;
        for (token, logits) in
            (slope.as_chunks_mut::<FORESIGHT>().0.iter_mut()).zip(logits.chunks(8 * CELLS))
        {
            for (slope, error) in token.iter_mut().zip(logits) {
                *slope = weights.other * error;
            }
        }
        for output in Foresight::other_pass_outputs() {
            slope[output] = weights.other * logits[PASS] * Answer::SHARE;
        }
    }

    // The board. Every tile counts, since the network has to know where nothing happens.
    let board_share = weights.board / TOKENS as f32;
    let owners = |decision: &Decision| {
        let mut armies = [0.0_f32; TOKENS * CELLS];
        for &(slot, army) in &decision.board {
            armies[usize::from(slot)] = army;
        }
        armies
    };
    let (before, now) = (owners(first), owners(decision));
    for &slot in decision.truth.valid_slots.iter() {
        let slot = usize::from(slot);
        let is_mine = now[slot] > 0.0;
        let (mine, army) = (sight.mine(slot), sight.army(slot));
        slope[Foresight::mine_output(slot)] =
            board_share * (shuai_search::sigmoid(mine) - f32::from(u8::from(is_mine)));
        slope[Foresight::army_output(slot)] = board_share * (army - now[slot]);
        let is_right = (mine > 0.0) == is_mine;
        score.tiles += 1.0;
        score.wrong += f32::from(u8::from(!is_right));
        score.army += (army - now[slot]).powi(2);
        score.still_army += (before[slot] - now[slot]).powi(2);
        if (before[slot] > 0.0) != is_mine {
            score.changed += 1.0;
            score.changed_right += f32::from(u8::from(is_right));
        }
    }
    for resource in 0..RESOURCES {
        let error = sight.now(resource) - decision.economy[resource];
        score.economy += error.powi(2) / RESOURCES as f32;
        score.still_economy +=
            (first.economy[resource] - decision.economy[resource]).powi(2) / RESOURCES as f32;
        for output in Foresight::now_outputs(resource) {
            slope[output] = weights.economy * error * Answer::SHARE;
        }
    }
    for (target, slope) in slopes.iter_mut().zip(slope) {
        *target = (slope * share).into();
    }
}

const _: () = assert!(OUTPUTS * TOKENS == BOARD_OUTPUTS);

#[cfg(test)]
mod tests {
    use shuai_search::Cores;

    use super::*;
    use crate::device::SPARE_CORES;
    use crate::ppo::decision::sample_decision;

    #[test]
    fn dreams_learn_the_slope_of_their_loss() {
        const STEPS: usize = 2;
        let mut rng = Rng::with_seed(5);
        let answers = BOARD_OUTPUTS;
        let sights = TOKENS * FORESIGHT;
        let decisions: Vec<Decision> = (0..(STEPS + 1) * BOARDS)
            .map(|index| {
                let mut one = sample_decision(0.0, 0.0, false);
                one.other_action = Some(index % 3 * 77);
                one.board = vec![(0, 0.5), (1, -0.25)];
                one.economy = [0.1, 0.2, 0.3, 0.4];
                one
            })
            .collect();
        let outputs: Vec<Bf16> = (0..sights + STEPS * (answers + sights))
            .map(|_| Bf16::from(rng.f32() - 0.5))
            .collect();
        let mut team = Team::on(&Cores::split(SPARE_CORES));
        let weights = Weights {
            policy: 1.0,
            other: 1.0,
            win: 0.0,
            critic: 0.0,
            board: 64.0,
            economy: 1.0,
            blind: 0.0,
        };
        let mut measure = |outputs: &[Bf16]| {
            let mut slopes = vec![Bf16::default(); outputs.len()];
            let how = (weights, 4.0);
            let scores = grade(
                &mut team,
                &decisions,
                &[3],
                STEPS,
                how,
                outputs,
                &mut slopes,
            );
            let loss: f32 = (scores.iter())
                .map(|one| {
                    one.policy + one.other + f32::midpoint(one.army, RESOURCES as f32 * one.economy)
                })
                .sum();
            (loss / STEPS as f32, slopes)
        };
        let (_, slopes) = measure(&outputs);
        let army = Foresight::army_output(1);
        let now = Foresight::now_outputs(2).next().unwrap();
        let second = sights + answers;
        for place in [
            77,
            army,
            second + army,
            second + now,
            sights,
            sights + 9,
            second + 154,
        ] {
            let sides = [-0.0625, 0.0625].map(|step| {
                let mut moved = outputs.clone();
                moved[place] = Bf16::from(f32::from(moved[place]) + step);
                (f32::from(moved[place]), measure(&moved).0)
            });
            let slope = (sides[1].1 - sides[0].1) / (sides[1].0 - sides[0].0);
            let given = f32::from(slopes[place]);
            assert!(
                (slope - given).abs() < 1e-3 + 0.05 * slope.abs(),
                "{place}: {slope} and {given}"
            );
        }
    }
}
