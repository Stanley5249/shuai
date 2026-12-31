//! How a run learns.

use std::error::Error;

use serde::{Deserialize, Serialize};

use crate::device::{BOARDS, CHIPS, Dreams};
use crate::dream;

/// How a run learns. A text such as `gamma=0.999,epochs=2` changes the defaults.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each switch is one independent choice of a run"
)]
pub struct Settings {
    /// Ticks that all games play between two learning rounds.
    pub(super) ticks: usize,
    /// How often a round learns from each decision.
    pub(super) epochs: usize,
    /// Percentage of decisions kept by absolute normalized advantage.
    #[serde(default = "all_decisions")]
    pub(super) keep_percent: usize,
    pub(super) gamma: f32,
    /// How far the advantage looks past the critic's estimate.
    pub(super) lambda: f32,
    /// The largest change of a move's probability that still earns a gradient.
    pub(super) clip: f32,
    pub(super) entropy: f32,
    /// The critic's weight. Its gradient shares the trunk, so a large one harms the policy.
    pub(super) value: f32,
    pub(super) win: f32,
    /// The weight of predicting what the fog hides.
    pub(super) truth: f32,
    /// How much a lead in land, army and cities counts next to a win.
    pub(super) shaping: f32,
    pub(super) rate: f32,
    pub(super) grad_clip: f32,
    /// Multiplies the logits of the moves, which makes a flat first policy more decisive.
    pub(super) sharpness: f32,
    /// Scales the share of small maps. A first policy that already wins full maps needs few.
    pub(super) small_maps: f32,
    /// Ticks that the games play before the first round, so that they reach different stages.
    pub(super) burn_in: usize,
    /// Rounds in which only the critic learns, because a random critic misleads the policy.
    /// The policy stays close to the one that played.
    pub(super) critic_rounds: usize,
    /// The share of every second table's games in which an earlier snapshot plays one seat.
    #[serde(default)]
    pub(super) league: f32,
    /// The weight of predicting the economy, which only shapes what the trunk knows.
    #[serde(default)]
    pub(super) economy: f32,
    /// The boards of each batch that learn to imagine, and for how many ticks.
    #[serde(default)]
    pub(super) dreams: usize,
    #[serde(default)]
    pub(super) dream_steps: usize,
    #[serde(default)]
    pub(super) dream_policy: f32,
    #[serde(default)]
    pub(super) dream_other: f32,
    #[serde(default)]
    pub(super) dream_win: f32,
    /// The weight of agreeing with the critic at the position that followed.
    #[serde(default)]
    pub(super) dream_critic: f32,
    /// The weight of matching the latent position that followed.
    #[serde(default)]
    pub(super) dream_latent: f32,
    #[serde(default)]
    pub(super) dream_board: f32,
    #[serde(default)]
    pub(super) dream_economy: f32,
    /// Optional legacy ablation flag: treat time-limit truncations as 0-value terminals.
    /// Defaults to `false` (mask truncated boundary steps so earlier steps bootstrap cleanly).
    #[serde(default)]
    pub(super) truncate_as_terminal: bool,
    /// Enable Average-Joe-style generals-distance curriculum on realistic boards (17..23).
    #[serde(default)]
    pub(super) distance_curriculum: bool,
    /// Move the generals apart when most games end with a winner, and closer when few do. Without
    /// this, each distance gets the same share of the run.
    #[serde(default)]
    pub(super) gated_curriculum: bool,
    /// Start full maps from turn 0 instead of playing the 50-turn scripted opening.
    #[serde(default)]
    pub(super) skip_opening: bool,
    /// The share of full games in which one player starts its opening up to [`LATEST`](super::starts::LATEST) ticks late,
    /// which leaves it behind in land and army.
    #[serde(default)]
    pub(super) late_start: f32,
    /// The share of full games whose neutral cities cost only a part of their army.
    #[serde(default)]
    pub(super) cheap_cities: f32,
    /// The share of full games that restart from a recorded position.
    #[serde(default)]
    pub(super) positions: f32,
    /// Optional final entropy bonus for smooth cosine decay across training progress.
    #[serde(default)]
    pub(super) entropy_end: Option<f32>,
    /// Ends a short test after this round but keeps the schedule of the whole run.
    pub(super) last_round: usize,
}

pub(super) const fn all_decisions() -> usize {
    100
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            ticks: 64,
            epochs: 1,
            keep_percent: all_decisions(),
            gamma: 1.0,
            lambda: 0.95,
            clip: 0.2,
            entropy: 0.003,
            value: 5.0,
            win: 5.0,
            truth: 0.05,
            shaping: 1.0,
            rate: 3e-5,
            grad_clip: 0.5,
            sharpness: 1.0,
            small_maps: 1.0,
            burn_in: 600,
            critic_rounds: 10,
            league: 0.0,
            economy: 0.0,
            dreams: 0,
            dream_steps: 5,
            dream_policy: 0.1,
            dream_other: 0.5,
            dream_win: 2.0,
            dream_critic: 0.0,
            dream_latent: 0.0,
            dream_board: 2.0,
            dream_economy: 5.0,
            truncate_as_terminal: false,
            distance_curriculum: false,
            gated_curriculum: false,
            skip_opening: false,
            late_start: 0.0,
            cheap_cities: 0.0,
            positions: 0.0,
            entropy_end: None,
            last_round: usize::MAX,
        }
    }
}

impl Settings {
    /// Changes the defaults by a list of `key=value`.
    pub fn parse(text: &str) -> Result<Self, Box<dyn Error>> {
        let mut settings = serde_json::to_value(Self::default())?;
        for item in text.split(',').filter(|item| !item.is_empty()) {
            let (key, number) = item.split_once('=').ok_or("PPO settings need key=value")?;
            let known = settings
                .get_mut(key)
                .ok_or_else(|| format!("unknown PPO setting {key}"))?;
            *known = serde_json::from_str(number)?;
        }
        let settings: Self = serde_json::from_value(settings)?;
        settings.validate()?;
        Ok(settings)
    }

    fn validate(&self) -> Result<(), Box<dyn Error>> {
        if self.ticks == 0 || self.epochs == 0 {
            return Err("PPO needs at least one tick and one epoch".into());
        }
        if !matches!(self.keep_percent, 25 | 50 | 100)
            || !self.ticks.is_multiple_of(100 / self.keep_percent)
        {
            return Err("keep_percent must be 25, 50 or 100 and retain whole batches".into());
        }
        if !(0.0..=1.0).contains(&self.gamma) || self.gamma == 0.0 {
            return Err("gamma must be in (0, 1]".into());
        }
        if !(0.0..=1.0).contains(&self.lambda) {
            return Err("lambda must be in [0, 1]".into());
        }
        if self.clip <= 0.0 || !self.clip.is_finite() {
            return Err("clip must be positive and finite".into());
        }
        if self.rate <= 0.0 || !self.rate.is_finite() {
            return Err("rate must be positive and finite".into());
        }
        if self.grad_clip <= 0.0 || !self.grad_clip.is_finite() {
            return Err("grad_clip must be positive and finite".into());
        }
        if self.sharpness <= 0.0 || !self.sharpness.is_finite() {
            return Err("sharpness must be positive and finite".into());
        }
        if self.entropy < 0.0 || !self.entropy.is_finite() {
            return Err("entropy must be non-negative and finite".into());
        }
        if let Some(end) = self.entropy_end
            && (end < 0.0 || !end.is_finite())
        {
            return Err("entropy_end must be non-negative and finite".into());
        }
        if self.gated_curriculum && !self.distance_curriculum {
            return Err("gated_curriculum needs distance_curriculum".into());
        }
        if !(0.0..=1.0).contains(&self.league) {
            return Err("league must be in [0, 1]".into());
        }
        if !(0.0..=1.0).contains(&self.late_start) || !(0.0..=1.0).contains(&self.cheap_cities) {
            return Err("late_start and cheap_cities must be in [0, 1]".into());
        }
        if !(0.0..=1.0).contains(&self.positions) {
            return Err("positions must be in [0, 1]".into());
        }
        if self.positions > 0.0 && self.small_maps > 0.0 {
            return Err("positions replace full games, so they need small_maps=0".into());
        }
        if self.late_start > 0.0 && (self.skip_opening || self.distance_curriculum) {
            return Err("late_start needs the planned opening".into());
        }
        if self.dreams > 0
            && (self.dream_steps == 0
                || self.ticks <= self.dream_steps
                || !self.dreams.is_multiple_of(CHIPS)
                || self.dreams > BOARDS)
        {
            return Err(
                "dreams requires 0 < dream_steps < ticks and dreams divisible by CHIPS and <= BOARDS"
                    .into(),
            );
        }
        Ok(())
    }

    /// Returns whether two configs agree on all training-affecting fields (ignoring `last_round`).
    pub(super) fn matches_for_resume(&self, other: &Self) -> bool {
        Self {
            last_round: 0,
            ..*self
        } == Self {
            last_round: 0,
            ..*other
        }
    }

    pub(super) fn dreams(&self) -> Option<Dreams> {
        (self.dreams > 0).then_some(Dreams {
            steps: self.dream_steps,
            boards: self.dreams,
            latent: self.dream_latent,
        })
    }

    pub(super) fn dream_weights(&self) -> dream::Weights {
        dream::Weights {
            policy: self.dream_policy,
            other: self.dream_other,
            win: self.dream_win,
            critic: self.dream_critic,
            board: self.dream_board,
            economy: self.dream_economy,
            blind: 0.5,
        }
    }

    /// Returns the effective entropy coefficient at `progress in [0.0, 1.0]`.
    pub(super) fn entropy_at(&self, progress: f32) -> f32 {
        match self.entropy_end {
            Some(end) => {
                let t = f32::midpoint(1.0, (std::f32::consts::PI * progress.clamp(0.0, 1.0)).cos());
                end + (self.entropy - end) * t
            }
            None => self.entropy,
        }
    }

    /// Rewards a step between two potentials. A finished game has none, so that the sum over a
    /// game only depends on its start and shaping cannot change which play is best.
    pub(super) fn shape(&self, before: f32, after: f32) -> f32 {
        self.shaping * (self.gamma * after - before)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_schedules_keep_every_decision() {
        let mut old = serde_json::to_value(Settings::default()).unwrap();
        old.as_object_mut().unwrap().remove("keep_percent");
        assert_eq!(
            serde_json::from_value::<Settings>(old).unwrap(),
            Settings::default()
        );
    }

    #[test]
    fn shaping_sums_to_the_start_of_the_game_only() {
        for gamma in [1.0, 0.99] {
            let settings = Settings {
                gamma,
                ..Settings::default()
            };
            let total = |potentials: &[f32]| {
                let steps = potentials.windows(2).zip(0..);
                steps
                    .map(|(pair, step)| gamma.powi(step) * settings.shape(pair[0], pair[1]))
                    .sum::<f32>()
            };
            assert!((total(&[0.2, 0.9, 0.4, 0.0]) + 0.2).abs() < 1e-6);
            assert!((total(&[0.2, -0.7, -0.9, 0.0]) + 0.2).abs() < 1e-6);
        }
    }

    #[test]
    fn settings_validation_rejects_invalid_hyperparameters() {
        for bad in [
            "ticks=0",
            "epochs=0",
            "clip=0.0",
            "rate=-1e-4",
            "grad_clip=0.0",
            "sharpness=0.0",
            "gamma=0.0",
            "gamma=1.1",
            "lambda=-0.1",
            "rival=0.2",
            "dreams=16,dream_steps=64,ticks=64",
            "positions=0.5,small_maps=1",
        ] {
            assert!(Settings::parse(bad).is_err(), "expected error for `{bad}`");
        }
        Settings::parse("ticks=64,keep_percent=25,league=0.5").unwrap();
    }
}
