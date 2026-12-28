//! Turns the network's numbers into chances.

use shuai_net::{Answer, PASS};

/// Averages the numbers of an answer that say the same.
pub fn mean_output(outputs: &[impl Copy + Into<f32>], indices: impl Iterator<Item = usize>) -> f32 {
    indices.map(|i| outputs[i].into()).sum::<f32>() * Answer::SHARE
}

/// Returns how likely the policy is to take each action, with its logits times `sharpness`.
pub fn move_chances(
    outputs: &[impl Copy + Into<f32>],
    actions: &[u16],
    sharpness: f32,
) -> Vec<f32> {
    let logits = actions
        .iter()
        .map(|&action| {
            let action = usize::from(action);
            if action == PASS {
                mean_output(outputs, Answer::pass_outputs())
            } else {
                outputs[Answer::action_output(action)].into()
            }
        })
        .collect();
    probabilities(logits, sharpness)
}

fn probabilities(mut logits: Vec<f32>, sharpness: f32) -> Vec<f32> {
    for logit in &mut logits {
        *logit *= sharpness;
    }
    softmax_in_place(&mut logits);
    logits
}

#[must_use]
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

#[must_use]
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let mut chances = logits.to_vec();
    softmax_in_place(&mut chances);
    chances
}
