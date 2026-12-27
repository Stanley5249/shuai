use std::sync::Arc;

use shuai_net::{Answer, CELLS, HORIZONS, OUTPUTS, PASS, RESOURCES, TOKENS};

use crate::bf16::Bf16;
use crate::device::BOARD_OUTPUTS;

/// How much finding the hidden general counts, compared with the move.
const GENERAL_WEIGHT: f32 = 0.35;
const LAND_WEIGHT: f32 = 0.25;
const ARMY_PATCH_WEIGHT: f32 = 0.10;
const SLOTS: usize = TOKENS * CELLS;

/// What the network should have known about a position, although the player could not.
#[derive(Debug, Clone)]
pub struct Truth {
    /// The slot of the opponent's general.
    pub general: usize,
    /// Whether the player has seen that general.
    pub is_known: bool,
    /// All valid on-board tile slots (excludes off-board `24x24` padding slots).
    pub valid_slots: Arc<[u16]>,
    /// The slots that the opponent owns.
    pub land: Vec<u16>,
    /// Scaled log total enemy army (`ln(1 + army) / 8.0`) per `3x3` token patch.
    pub enemy_army_patch: [f32; TOKENS],
}

/// The scaled resources over each horizon.
pub type Economy = [[f32; RESOURCES]; HORIZONS.len()];

/// The network's answers for one board, and the gradient of the loss for them.
#[derive(Default)]
pub struct Lesson {
    outputs: Vec<f32>,
    slopes: Vec<f32>,
}

impl Lesson {
    pub fn new(outputs: &[Bf16]) -> Self {
        let mut lesson = Self::default();
        lesson.reset(outputs);
        lesson
    }

    pub fn reset(&mut self, outputs: &[Bf16]) {
        assert_eq!(outputs.len(), BOARD_OUTPUTS);
        self.outputs.clear();
        self.outputs.extend(outputs.iter().copied().map(f32::from));
        self.slopes.clear();
        self.slopes.resize(BOARD_OUTPUTS, 0.0);
    }

    pub fn answer(&self) -> Answer<'_> {
        Answer::new(&self.outputs)
    }

    /// Adds the gradient of the logit of an action.
    pub fn push_action(&mut self, action: usize, slope: f32) {
        if action == PASS {
            for output in Answer::pass_outputs() {
                self.slopes[output] += slope * Answer::SHARE;
            }
        } else {
            self.slopes[Answer::action_output(action)] += slope;
        }
    }

    /// Learns the chances of some actions against all others, legal or not, and returns the
    /// cross-entropy.
    pub fn learn_every_action(
        &mut self,
        wanted: &[(usize, f32)],
        sharpness: f32,
        weight: f32,
    ) -> f32 {
        const MOVES: usize = 8 * CELLS;
        let mut chances = Vec::with_capacity(PASS + 1);
        for token in self.outputs.as_chunks::<OUTPUTS>().0 {
            chances.extend(token[..MOVES].iter().map(|logit| logit * sharpness));
        }
        chances.push(self.answer().action(PASS) * sharpness);
        softmax_in_place(&mut chances);
        let mut loss = 0.0;
        for &(action, chance) in wanted {
            loss -= chance * chances[action].max(1e-9).ln();
        }
        for &(action, chance) in wanted {
            chances[action] -= chance;
        }
        let tokens = self.slopes.as_chunks_mut::<OUTPUTS>().0.iter_mut();
        for (token, errors) in tokens.zip(chances.chunks(MOVES)) {
            for (slope, error) in token.iter_mut().zip(errors) {
                *slope += weight * sharpness * error;
            }
        }
        self.push_action(PASS, weight * sharpness * chances[PASS]);
        loss
    }

    /// Learns the future economy and returns the squared error over each horizon.
    pub fn learn_economy(
        &mut self,
        target: &Economy,
        now: &[f32; RESOURCES],
        weight: f32,
    ) -> [f32; HORIZONS.len()] {
        let mut errors = [0.0; HORIZONS.len()];
        for (horizon, (target, sum)) in target.iter().zip(&mut errors).enumerate() {
            for (resource, target) in target.iter().enumerate() {
                let error =
                    now[resource] + self.answer().economy_change(horizon, resource) - target;
                *sum += error * error / RESOURCES as f32;
                for output in Answer::economy_outputs(horizon, resource) {
                    self.slopes[output] += weight * error * Answer::ECONOMY_SHARE;
                }
            }
        }
        errors
    }

    /// Learns the chance of winning and returns the squared error of the old answer.
    pub fn learn_win(&mut self, target: f32, weight: f32) -> f32 {
        let error = sigmoid(self.answer().win()) - target;
        for output in Answer::win_outputs() {
            self.slopes[output] += weight * error * Answer::SHARE;
        }
        error * error
    }

    /// Learns the expected return and returns the squared error of the old answer.
    pub fn learn_value(&mut self, target: f32, weight: f32) -> f32 {
        let error = self.answer().value() - target;
        for output in Answer::value_outputs() {
            self.slopes[output] += weight * error * Answer::SHARE;
        }
        error * error
    }

    /// Learns what the fog hid (general, enemy land, and per-patch enemy army) over valid
    /// on-board slots only, scaled by `weight`, avoiding wasted gradient on off-board `24x24` padding.
    /// Returns the chance that the old answer gave to the general's slot.
    pub fn learn_truth(&mut self, truth: &Truth, weight: f32) -> f32 {
        let mut most = f32::NEG_INFINITY;
        for &slot in truth.valid_slots.iter() {
            most = most.max(self.answer().general(usize::from(slot)));
        }
        let mut chances = [0.0_f32; SLOTS];
        let mut sum = 0.0_f32;
        if most.is_finite() {
            for &slot in truth.valid_slots.iter() {
                let idx = usize::from(slot);
                let prob = (self.answer().general(idx) - most).exp();
                chances[idx] = prob;
                sum += prob;
            }
        }
        let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for &slot in truth.valid_slots.iter() {
            let idx = usize::from(slot);
            let prob = chances[idx] * inv_sum;
            chances[idx] = prob;
            let slope = prob - f32::from(u8::from(idx == truth.general));
            self.slopes[Answer::general_output(idx)] = weight * GENERAL_WEIGHT * slope;
        }
        let share = weight * LAND_WEIGHT / 64.0;
        for &slot in truth.valid_slots.iter() {
            let idx = usize::from(slot);
            self.slopes[Answer::land_output(idx)] = share * sigmoid(self.answer().enemy_land(idx));
        }
        for &slot in &truth.land {
            let idx = usize::from(slot);
            self.slopes[Answer::land_output(idx)] -= share;
        }
        let army_share = weight * ARMY_PATCH_WEIGHT / 64.0;
        for (token, &target) in truth.enemy_army_patch.iter().enumerate() {
            let pred = self.answer().enemy_army_patch(token);
            self.slopes[Answer::enemy_army_output(token)] = army_share * (pred - target);
        }
        chances[truth.general]
    }

    /// Writes the gradient for a board that counts as `share` of the batch.
    pub fn finish(&self, share: f32, slopes: &mut [Bf16]) {
        for (target, slope) in slopes.iter_mut().zip(&self.slopes) {
            *target = (slope * share).into();
        }
    }
}

pub fn sigmoid(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
}

pub fn softmax_in_place(logits: &mut [f32]) {
    let most = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !most.is_finite() {
        logits.fill(0.0);
        return;
    }
    let mut sum = 0.0_f32;
    for logit in logits.iter_mut() {
        let p = (*logit - most).exp();
        *logit = p;
        sum += p;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for prob in logits.iter_mut() {
            *prob *= inv;
        }
    }
}

pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let mut chances = logits.to_vec();
    softmax_in_place(&mut chances);
    chances
}

/// Returns the logits of some actions.
pub fn logits(answer: Answer<'_>, actions: &[u16]) -> Vec<f32> {
    (actions.iter().map(|&action| answer.action(action.into()))).collect()
}

const _: () = assert!(OUTPUTS == 96 && PASS <= u16::MAX as usize);
