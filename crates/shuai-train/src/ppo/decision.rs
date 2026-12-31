//! What a round decided, and how well that went.

use shuai_net::{HORIZONS, Moves, RESOURCES};

use super::settings::Settings;
use crate::loss::{Economy, Truth};

/// Who made a decision, which tells what it can teach.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Policy,
    /// An earlier snapshot, whose move is no lesson.
    Rival,
}

/// One decision, with what the critic thought of it.
pub struct Decision {
    pub actions: Vec<u16>,
    pub choice: usize,
    /// The chance of each action when it was played.
    pub chances: Vec<f32>,
    /// Exact log-probability of the chosen action when it was played.
    pub old_log_prob: f32,
    pub truth: Truth,
    pub(super) turn: u32,
    /// The moves of both players on the seat's board, even if they did not come from the policy.
    pub(super) own_action: usize,
    pub other_action: Option<usize>,
    /// The slot and scaled army of each owned tile for dreams. The opponent's are negative.
    pub board: Vec<(u16, f32)>,
    /// The resources before the tick, and what the network expected of their future.
    pub economy: [f32; RESOURCES],
    pub expected: Economy,
    pub economy_target: Economy,
    pub(super) value: f32,
    pub(super) win: f32,
    /// The shaped reward of the tick and the reward of its result.
    pub(super) rewards: [f32; 2],
    /// True when the game ended with a natural winner/loser on this tick.
    pub is_terminated: bool,
    /// True when the game hit its turn limit without a winner on this tick.
    pub is_truncated: bool,
    pub source: Source,
    /// The code of [`Coverage`](super::Coverage) for the true position.
    pub(super) situation: usize,
    pub(super) advantage: f32,
    pub value_target: f32,
    pub win_target: f32,
}

impl Decision {
    /// Returns whether this tick ended the episode (naturally or by time limit).
    #[must_use]
    pub const fn is_last(&self) -> bool {
        self.is_terminated || self.is_truncated
    }

    /// Returns the turn of this decision.
    #[must_use]
    pub const fn turn(&self) -> u32 {
        self.turn
    }

    /// Returns what both players did, or only the own move for a dream that is `blind`.
    pub fn moves(&self, blind: bool) -> Moves {
        Moves {
            own: self.own_action,
            other: self.other_action.filter(|_| !blind),
            turn: self.turn,
        }
    }

    /// Returns the chance of winning that the critic saw.
    pub fn win_chance(&self) -> f32 {
        f32::midpoint(self.win, 1.0)
    }

    /// Returns the chance of having won after the last tick of a game, if somebody did.
    pub fn result(&self) -> Option<f32> {
        (self.rewards[1] != 0.0).then_some(f32::midpoint(self.rewards[1], 1.0))
    }
}

/// Fills in the advantages and targets with generalized advantage estimation.
pub(super) fn judge(
    rounds: &mut [Vec<Decision>],
    last: &[([f32; 2], [f32; RESOURCES], Economy)],
    settings: Settings,
) {
    let mut next: Vec<[f32; 2]> = last.iter().map(|one| one.0).collect();
    foresee_economy(rounds, last);
    let mut advantages = vec![[0.0_f32; 2]; last.len()];
    for decisions in rounds.iter_mut().rev() {
        for ((decision, next), advantages) in
            decisions.iter_mut().zip(&mut next).zip(&mut advantages)
        {
            let now = [decision.value, decision.win];
            if decision.is_truncated && !settings.truncate_as_terminal {
                // Masked truncation boundary (Average Joe convention): do not bootstrap from
                // the restarted game's state and do not treat timeout as a 0-value terminal.
                // Setting `advantages = 0` and `*next = now` lets step `t - 1` bootstrap cleanly
                // from `V(s_t)` while step `t` itself is masked out of policy/critic loss.
                advantages[0] = 0.0;
                advantages[1] = 0.0;
                decision.advantage = 0.0;
                decision.value_target = now[0];
                decision.win_target = f32::midpoint(now[1], 1.0).clamp(0.0, 1.0);
                *next = now;
                continue;
            }
            for kind in 0..2 {
                let keep = if decision.is_last() {
                    0.0
                } else {
                    settings.gamma
                };
                let surprise = decision.rewards[kind] + keep * next[kind] - now[kind];
                advantages[kind] = surprise + keep * settings.lambda * advantages[kind];
            }
            decision.advantage = advantages[0];
            decision.value_target = advantages[0] + now[0];
            decision.win_target = ((advantages[1] + now[1] + 1.0) / 2.0).clamp(0.0, 1.0);
            *next = now;
        }
    }
}

/// Fills in the average economy over each horizon, which later predictions continue.
pub(super) fn foresee_economy(
    rounds: &mut [Vec<Decision>],
    last: &[([f32; 2], [f32; RESOURCES], Economy)],
) {
    /// How much a target trusts what came later over the next prediction.
    const TRUST: f32 = 0.97;
    // The resources, predictions and targets after the tick.
    let mut later: Vec<([f32; RESOURCES], Economy, Economy)> =
        last.iter().map(|one| (one.1, one.2, one.2)).collect();
    for decisions in rounds.iter_mut().rev() {
        for (decision, (reached, expected, target)) in decisions.iter_mut().zip(&mut later) {
            if !decision.is_last() {
                for (horizon, ticks) in HORIZONS.into_iter().enumerate() {
                    let keep = 1.0 - 1.0 / ticks;
                    for resource in 0..RESOURCES {
                        let future = (1.0 - TRUST) * expected[horizon][resource]
                            + TRUST * target[horizon][resource];
                        decision.economy_target[horizon][resource] =
                            (1.0 - keep) * reached[resource] + keep * future;
                    }
                }
            }
            *reached = decision.economy;
            *expected = decision.expected;
            *target = decision.economy_target;
        }
    }
}

/// Returns whether a decision is eligible for on-policy PPO updates and advantage stats.
pub(super) fn is_active_policy(decision: &Decision, settings: Settings) -> bool {
    decision.source == Source::Policy && (!decision.is_truncated || settings.truncate_as_terminal)
}

pub(super) fn spread(decisions: &[Decision], settings: Settings) -> (f32, f32) {
    let own = || {
        decisions
            .iter()
            .filter(|one| is_active_policy(one, settings))
    };
    let count = own().count().max(1) as f32;
    let mean = own().map(|one| one.advantage).sum::<f32>() / count;
    let square = own().map(|one| (one.advantage - mean).powi(2)).sum::<f32>();
    (mean, (square / count).sqrt().max(1e-6))
}

/// Returns the share of the variance of the returns that the critic predicted on policy decisions.
pub(super) fn explained(decisions: &[Decision], settings: Settings) -> f32 {
    let own = || {
        decisions
            .iter()
            .filter(|one| is_active_policy(one, settings))
    };
    let count = own().count().max(1) as f32;
    let mean = own().map(|one| one.value_target).sum::<f32>() / count;
    let (missed, spread) = own().fold((0.0, 0.0), |(missed, spread), one| {
        (
            missed + (one.value_target - one.value).powi(2),
            spread + (one.value_target - mean).powi(2),
        )
    });
    1.0 - missed / f32::max(spread, 1e-9)
}

/// Returns a decision for tests, after a game without news.
#[cfg(test)]
pub fn sample_decision(value: f32, reward: f32, is_last: bool) -> Decision {
    Decision {
        actions: vec![0, u16::try_from(shuai_net::PASS).unwrap()],
        choice: 0,
        chances: vec![0.5; 2],
        old_log_prob: 0.5_f32.ln(),
        truth: Truth {
            general: 0,
            is_known: false,
            valid_slots: [0, 1].into(),
            land: vec![],
            enemy_army_patch: [0.0; shuai_net::TOKENS],
        },
        turn: 50,
        own_action: shuai_net::PASS,
        other_action: None,
        board: vec![],
        economy: [0.0; RESOURCES],
        expected: Economy::default(),
        economy_target: Economy::default(),
        value,
        win: value,
        rewards: [reward; 2],
        is_terminated: is_last,
        is_truncated: false,
        source: Source::Policy,
        situation: 0,
        advantage: 0.0,
        value_target: 0.0,
        win_target: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advantages_stop_at_the_end_of_a_game() {
        let settings = Settings {
            gamma: 0.5,
            lambda: 0.5,
            ..Settings::default()
        };
        let mut rounds = [
            vec![sample_decision(0.2, 0.0, false)],
            vec![sample_decision(0.4, 1.0, true)],
            vec![sample_decision(-0.5, 0.0, false)],
        ];
        judge(
            &mut rounds,
            &[([0.8, 0.8], [0.0; RESOURCES], Economy::default())],
            settings,
        );
        let close = |a: f32, b: f32| assert!((a - b).abs() < 1e-6, "{a} {b}");
        close(rounds[2][0].advantage, 0.5 * 0.8 + 0.5);
        close(rounds[1][0].advantage, 0.6);
        close(rounds[0][0].advantage, 0.5 * 0.4 - 0.2 + 0.25 * 0.6);
        close(rounds[1][0].value_target, 1.0);
        close(rounds[1][0].win_target, 1.0);
    }

    #[test]
    fn truncation_masks_boundary_and_preserves_prior_step_bootstrap() {
        let settings = Settings {
            gamma: 0.9,
            lambda: 0.5,
            truncate_as_terminal: false,
            ..Settings::default()
        };
        let mut trunc = sample_decision(0.7, 0.0, false);
        trunc.is_truncated = true;
        let mut rounds = [
            vec![sample_decision(0.2, 0.1, false)],
            vec![trunc],
            // Restarted game on same table has completely unrelated value -0.9.
            vec![sample_decision(-0.9, 0.0, false)],
        ];
        judge(
            &mut rounds,
            &[([0.0, 0.0], [0.0; RESOURCES], Economy::default())],
            settings,
        );
        // Step 1 (truncated boundary) is masked: zero advantage, value_target == V(s_1).
        assert_eq!(rounds[1][0].advantage, 0.0);
        assert_eq!(rounds[1][0].value_target, 0.7);
        // Step 0 bootstraps cleanly from V(s_1) = 0.7 without leaking the restarted game's -0.9!
        let expected_a0 = 0.1 + 0.9 * 0.7 - 0.2;
        assert!((rounds[0][0].advantage - expected_a0).abs() < 1e-6);
    }
}
