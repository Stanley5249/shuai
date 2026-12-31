//! The loss of each decision and its gradient.

use shuai_net::{HORIZONS, RESOURCES};
use shuai_search::Team;

use super::decision::{Decision, Source};
use super::settings::Settings;
use crate::bf16::Bf16;
use crate::device::{BOARD_OUTPUTS, BOARDS, Batch};
use crate::loss::Lesson;

/// Decisions that a thread grades at a time.
const GRADED: usize = 8;

/// Averages over the decisions of a round.
#[derive(Default, Clone, Copy)]
pub(super) struct Score {
    pub(super) boards: f32,
    /// Active `Source::Policy` (non-truncated) decisions that received PPO policy metrics.
    pub(super) policy_boards: f32,
    /// On-policy decisions that received critic (`value`/`win`) updates.
    pub(super) critic_boards: f32,
    pub(super) policy_loss: f32,
    pub(super) kl: f32,
    pub(super) clipped: f32,
    pub(super) entropy: f32,
    /// The entropy of picking any legal action with equal chance.
    pub(super) uniform_entropy: f32,
    pub(super) value_error: f32,
    pub(super) win_error: f32,
    /// The error of the predicted economy over each horizon, and of expecting no change.
    pub(super) economy_error: [f32; HORIZONS.len()],
    pub(super) still_error: [f32; HORIZONS.len()],
    pub(super) hidden: usize,
    pub(super) logit_span: f32,
    pub(super) policy_gradient_sq: f32,
    pub(super) hidden_nll: f32,
}

impl Score {
    pub(super) fn plus(self, other: Self) -> Self {
        Self {
            boards: self.boards + other.boards,
            policy_boards: self.policy_boards + other.policy_boards,
            critic_boards: self.critic_boards + other.critic_boards,
            policy_loss: self.policy_loss + other.policy_loss,
            kl: self.kl + other.kl,
            clipped: self.clipped + other.clipped,
            entropy: self.entropy + other.entropy,
            uniform_entropy: self.uniform_entropy + other.uniform_entropy,
            value_error: self.value_error + other.value_error,
            win_error: self.win_error + other.win_error,
            economy_error: std::array::from_fn(|i| self.economy_error[i] + other.economy_error[i]),
            still_error: std::array::from_fn(|i| self.still_error[i] + other.still_error[i]),
            hidden: self.hidden + other.hidden,
            logit_span: self.logit_span + other.logit_span,
            policy_gradient_sq: self.policy_gradient_sq + other.policy_gradient_sq,
            hidden_nll: self.hidden_nll + other.hidden_nll,
        }
    }
}

#[derive(Default)]
pub(super) struct GradeScratch {
    lesson: Lesson,
    scaled: Vec<f32>,
    chances: Vec<f32>,
    logs: Vec<f32>,
}

/// What the policy learns from each decision of a round.
#[derive(Clone, Copy)]
pub(super) struct Grader {
    pub(super) settings: Settings,
    pub(super) teaches_policy: bool,
    /// The spread of the advantages.
    pub(super) mean: f32,
    pub(super) deviation: f32,
}

impl Grader {
    pub(super) fn grade(
        self,
        team: &mut Team,
        decisions: &[Decision],
        batch: &[u32],
        Batch { outputs, slopes }: Batch<'_>,
    ) -> Score {
        let boards = (batch.chunks(GRADED))
            .zip(outputs.chunks(GRADED * BOARD_OUTPUTS))
            .zip(slopes.chunks_mut(GRADED * BOARD_OUTPUTS));
        let scores = team.map(boards, |((batch, outputs), slopes)| {
            let scratch = &mut GradeScratch::default();
            (batch.iter())
                .zip(outputs.as_chunks::<BOARD_OUTPUTS>().0)
                .zip(slopes.as_chunks_mut::<BOARD_OUTPUTS>().0)
                .map(|((&index, outputs), slopes)| {
                    self.grade_one(&decisions[index as usize], outputs, slopes, scratch)
                })
                .fold(Score::default(), Score::plus)
        });
        scores.into_iter().fold(Score::default(), Score::plus)
    }

    /// Writes the gradient of the loss of one decision into `slopes`.
    fn grade_one(
        self,
        decision: &Decision,
        outputs: &[Bf16],
        slopes: &mut [Bf16],
        scratch: &mut GradeScratch,
    ) -> Score {
        let Self {
            settings,
            teaches_policy,
            mean,
            deviation,
        } = self;
        let lesson = &mut scratch.lesson;
        lesson.reset(outputs);
        if decision.source == Source::Rival
            || (decision.is_truncated && !settings.truncate_as_terminal)
        {
            lesson.finish(0.0, slopes);
            return Score {
                boards: 1.0,
                ..Score::default()
            };
        }
        let answer = lesson.answer();
        scratch.scaled.clear();
        let mut min_raw = f32::INFINITY;
        let mut max_raw = f32::NEG_INFINITY;
        for &action in &decision.actions {
            let value = answer.action(action.into());
            min_raw = min_raw.min(value);
            max_raw = max_raw.max(value);
            scratch.scaled.push(value * settings.sharpness);
        }
        let logit_span = max_raw - min_raw;
        log_softmax_into(&scratch.scaled, &mut scratch.chances, &mut scratch.logs);
        let mut policy_gradient_sq = 0.0;
        let mut entropy = 0.0;
        for (&chance, &log) in scratch.chances.iter().zip(&scratch.logs) {
            if chance > 0.0 {
                entropy -= chance * log;
            }
        }
        let advantage = (decision.advantage - mean) / deviation;
        let change = scratch.logs[decision.choice] - decision.old_log_prob;
        let ratio = change.clamp(-10.0, 10.0).exp();
        let cut = ratio.clamp(1.0 - settings.clip, 1.0 + settings.clip);
        let is_clipped = cut * advantage < ratio * advantage;
        let pull = if is_clipped { 0.0 } else { advantage * ratio };
        let mut kl = 0.0;
        for (number, (&action, (&chance, &log))) in (decision
            .actions
            .iter()
            .zip(scratch.chances.iter().zip(&scratch.logs)))
        .enumerate()
        {
            let before = decision.chances[number];
            if before > 0.0 {
                kl += before * (before.ln() - log);
            }
            let is_choice = f32::from(u8::from(number == decision.choice));
            let slope = if teaches_policy {
                pull * (chance - is_choice) + settings.entropy * chance * (log + entropy)
            } else {
                chance - before
            };
            let scaled = settings.sharpness * slope;
            policy_gradient_sq += scaled * scaled;
            lesson.push_action(action.into(), scaled);
        }
        let found = lesson.learn_truth(&decision.truth, settings.truth);
        let value_error = lesson.learn_value(decision.value_target, settings.value);
        let win_error = lesson.learn_win(decision.win_target, settings.win);
        let economy_error = lesson.learn_economy(
            &decision.economy_target,
            &decision.economy,
            settings.economy,
        );
        let still_error = decision.economy_target.map(|target| {
            let errors = target.iter().zip(&decision.economy);
            errors.map(|(a, b)| (a - b).powi(2)).sum::<f32>() / RESOURCES as f32
        });
        lesson.finish(1.0 / BOARDS as f32, slopes);
        let is_hidden = f32::from(u8::from(!decision.truth.is_known));
        Score {
            boards: 1.0,
            policy_boards: 1.0,
            critic_boards: 1.0,
            policy_loss: -(ratio * advantage).min(cut * advantage),
            kl,
            clipped: f32::from(u8::from((ratio - 1.0).abs() > settings.clip)),
            entropy,
            uniform_entropy: (scratch.chances.len() as f32).ln(),
            value_error,
            win_error,
            economy_error,
            still_error,
            hidden: usize::from(!decision.truth.is_known),
            logit_span,
            policy_gradient_sq,
            hidden_nll: -is_hidden * found.max(1e-9).ln(),
        }
    }
}

/// Computes exact `(probs, log_probs)` from scaled `logits` in `f64` without probability floors.
pub(super) fn log_softmax_into(logits: &[f32], probs: &mut Vec<f32>, logs: &mut Vec<f32>) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f64;
    for &logit in logits {
        sum += f64::from(logit - max).exp();
    }
    let lse = f64::from(max) + sum.ln();
    probs.clear();
    logs.clear();
    probs.reserve(logits.len());
    logs.reserve(logits.len());
    for &logit in logits {
        #[expect(clippy::cast_possible_truncation, reason = "log-softmax fits in f32")]
        let log_p = (f64::from(logit) - lse) as f32;
        logs.push(log_p);
        probs.push(log_p.exp());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ppo::decision::sample_decision;
    use crate::ppo::play::action_distribution;
    use fastrand::Rng;
    use shuai_net::{Answer, PASS};
    use shuai_search::mean_output;

    #[test]
    fn a_good_move_gains_probability_until_the_clip() {
        let settings = Settings {
            entropy: 0.0,
            ..Settings::default()
        };
        let mut good = sample_decision(0.0, 0.0, false);
        good.advantage = 1.0;
        let action = Answer::action_output(0);
        let slope_at = |logit: f32| {
            let mut outputs = vec![Bf16::default(); BOARD_OUTPUTS];
            outputs[action] = logit.into();
            let mut slopes = vec![Bf16::default(); BOARD_OUTPUTS];
            let batch = Batch {
                outputs: &outputs,
                slopes: &mut slopes,
            };
            let grader = Grader {
                settings,
                teaches_policy: true,
                mean: 0.0,
                deviation: 1.0,
            };
            grader.grade(&mut Team::new(1), std::slice::from_ref(&good), &[0], batch);
            f32::from(slopes[action])
        };
        assert!(slope_at(0.0) < 0.0);
        assert_eq!(slope_at(1.0), 0.0);
    }

    #[test]
    fn a_rival_teaches_nothing() {
        let action = Answer::action_output(0);
        let slope_from = |source: Source| {
            let mut shown = sample_decision(0.0, 0.0, false);
            shown.source = source;
            shown.advantage = -5.0;
            let outputs = vec![Bf16::default(); BOARD_OUTPUTS];
            let mut slopes = vec![Bf16::default(); BOARD_OUTPUTS];
            let batch = Batch {
                outputs: &outputs,
                slopes: &mut slopes,
            };
            let grader = Grader {
                settings: Settings::default(),
                teaches_policy: true,
                mean: 0.0,
                deviation: 1.0,
            };
            grader.grade(&mut Team::new(1), std::slice::from_ref(&shown), &[0], batch);
            f32::from(slopes[action])
        };
        assert_eq!(slope_from(Source::Rival), 0.0);
        assert!(slope_from(Source::Policy) > 0.0);
    }

    #[test]
    fn critic_rounds_pull_the_policy_back_to_the_moves_it_played() {
        let mut played = sample_decision(0.0, 0.0, false);
        played.advantage = 5.0;
        let action = Answer::action_output(0);
        let slope_at = |logit: f32| {
            let mut outputs = vec![Bf16::default(); BOARD_OUTPUTS];
            outputs[action] = logit.into();
            let mut slopes = vec![Bf16::default(); BOARD_OUTPUTS];
            let batch = Batch {
                outputs: &outputs,
                slopes: &mut slopes,
            };
            let one = std::slice::from_ref(&played);
            let grader = Grader {
                settings: Settings::default(),
                teaches_policy: false,
                mean: 0.0,
                deviation: 1.0,
            };
            let score = grader.grade(&mut Team::new(1), one, &[0], batch);
            (f32::from(slopes[action]), score.kl)
        };
        assert_eq!(slope_at(0.0), (0.0, 0.0));
        assert!(slope_at(1.0).0 > 0.0 && slope_at(1.0).1 > 0.0);
        assert!(slope_at(-1.0).0 < 0.0);
    }

    #[test]
    fn mixed_batch_reports_true_policy_entropy_and_zeroes_rival_and_truncated_gradients() {
        let settings = Settings {
            entropy: 0.01,
            value: 1.0,
            win: 1.0,
            truth: 0.1,
            ..Settings::default()
        };
        let mut policy = sample_decision(0.0, 0.0, false);
        policy.advantage = 0.5;
        let mut rival = sample_decision(0.0, 0.0, false);
        rival.source = Source::Rival;
        let mut trunc = sample_decision(0.0, 0.0, false);
        trunc.is_truncated = true;
        let decisions = [policy, rival, trunc];

        let outputs = vec![Bf16::default(); 3 * BOARD_OUTPUTS];
        let mut slopes = vec![Bf16::default(); 3 * BOARD_OUTPUTS];
        let grader = Grader {
            settings,
            teaches_policy: true,
            mean: 0.0,
            deviation: 1.0,
        };
        let score = grader.grade(
            &mut Team::new(1),
            &decisions,
            &[0, 1, 2],
            Batch {
                outputs: &outputs,
                slopes: &mut slopes,
            },
        );
        assert_eq!(score.boards, 3.0);
        assert_eq!(score.policy_boards, 1.0);
        assert_eq!(score.critic_boards, 1.0);
        // True policy entropy on 2 uniform actions is ln(2) ≈ 0.693, not diluted by the other boards.
        assert!((score.entropy / score.policy_boards - 2.0_f32.ln()).abs() < 1e-5);
        // Rival (board 1) and truncated (board 2) must receive exact zero gradients.
        assert!(slopes[BOARD_OUTPUTS..].iter().all(|&s| f32::from(s) == 0.0));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies finite differences across policy, entropy, value and win heads"
    )]
    fn ppo_grader_matches_finite_differences_for_policy_entropy_value_and_win() {
        let settings = Settings {
            clip: 0.2,
            entropy: 0.05,
            value: 2.0,
            win: 1.5,
            truth: 0.0,
            economy: 0.0,
            sharpness: 1.5,
            ..Settings::default()
        };
        let mut rng = Rng::with_seed(123);
        let mut outputs = vec![Bf16::default(); BOARD_OUTPUTS];
        let actions = vec![0, 1, 2, u16::try_from(PASS).unwrap()];
        for &a in &actions {
            let v = Bf16::from(rng.f32() - 0.5);
            if usize::from(a) == PASS {
                for slot in Answer::pass_outputs() {
                    outputs[slot] = v;
                }
            } else {
                outputs[Answer::action_output(a.into())] = v;
            }
        }
        let (chances, log_probs) = action_distribution(&outputs, &actions, settings.sharpness);
        let mut d = sample_decision(0.1, 0.0, false);
        d.actions = actions;
        d.choice = 1;
        d.chances = chances;
        d.old_log_prob = log_probs[1];
        d.advantage = 0.7;
        d.value_target = 0.4;
        d.win_target = 0.8;

        // Slightly shift logits so ratio != 1.0 while staying unclipped.
        let mut shifted = outputs.clone();
        shifted[Answer::action_output(1)] =
            Bf16::from(f32::from(shifted[Answer::action_output(1)]) + 0.05);
        let mut slopes = vec![Bf16::default(); BOARD_OUTPUTS];
        let grader = Grader {
            settings,
            teaches_policy: true,
            mean: 0.0,
            deviation: 1.0,
        };
        grader.grade(
            &mut Team::new(1),
            std::slice::from_ref(&d),
            &[0],
            Batch {
                outputs: &shifted,
                slopes: &mut slopes,
            },
        );

        let total_loss = |buf: &[Bf16]| -> f64 {
            let scaled: Vec<f32> = d
                .actions
                .iter()
                .map(|&a| {
                    let raw = if usize::from(a) == PASS {
                        mean_output(buf, Answer::pass_outputs())
                    } else {
                        f32::from(buf[Answer::action_output(a.into())])
                    };
                    raw * settings.sharpness
                })
                .collect();
            let (mut probs, mut logs) = (Vec::new(), Vec::new());
            log_softmax_into(&scaled, &mut probs, &mut logs);
            let ratio = f64::from((logs[d.choice] - d.old_log_prob).clamp(-10.0, 10.0).exp());
            let adv = f64::from(d.advantage);
            let clip = f64::from(settings.clip);
            let ppo = -(ratio * adv).min(ratio.clamp(1.0 - clip, 1.0 + clip) * adv);
            let ent: f64 = probs
                .iter()
                .zip(&logs)
                .map(|(&p, &lp)| -f64::from(p) * f64::from(lp))
                .sum();
            let val = f64::from(mean_output(buf, Answer::value_outputs()));
            let val_loss =
                0.5 * f64::from(settings.value) * (val - f64::from(d.value_target)).powi(2);
            let win_logit = f64::from(mean_output(buf, Answer::win_outputs()));
            let win_p = 1.0 / (1.0 + (-win_logit).exp());
            let wt = f64::from(d.win_target);
            let win_loss =
                -f64::from(settings.win) * (wt * win_p.ln() + (1.0 - wt) * (1.0 - win_p).ln());
            (ppo - f64::from(settings.entropy) * ent + val_loss + win_loss) / BOARDS as f64
        };

        let eps = 1.0 / 64.0_f32;
        for slot in [
            Answer::action_output(0),
            Answer::action_output(1),
            Answer::value_outputs().next().unwrap(),
            Answer::win_outputs().next().unwrap(),
        ] {
            let mut hi = shifted.clone();
            let mut lo = shifted.clone();
            hi[slot] = Bf16::from(f32::from(shifted[slot]) + eps);
            lo[slot] = Bf16::from(f32::from(shifted[slot]) - eps);
            let dx = f64::from(f32::from(hi[slot]) - f32::from(lo[slot]));
            let fd = (total_loss(&hi) - total_loss(&lo)) / dx;
            let got = f64::from(f32::from(slopes[slot]));
            assert!(
                (fd - got).abs() < 2e-5 + 0.05 * fd.abs(),
                "slot {slot}: fd={fd} got={got}"
            );
        }
    }
}
