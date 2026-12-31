//! A curriculum that follows the results.

use serde::{Deserialize, Serialize};

use crate::curriculum::DISTANCE_STAGES;

/// How far apart the generals start, when results decide that instead of the schedule.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) struct Gate {
    /// The index in [`DISTANCE_STAGES`].
    pub(super) stage: usize,
    /// The recent share of games with a winner.
    decided: f32,
}

impl Default for Gate {
    fn default() -> Self {
        Self {
            stage: 0,
            decided: Self::START,
        }
    }
}

impl Gate {
    const ADVANCE: f32 = 0.75;
    const RETREAT: f32 = 0.35;
    /// The share assumed in a new stage, between both limits.
    const START: f32 = 0.55;
    /// How many ended games it takes to forget most of the older ones.
    const MEMORY: f32 = 1000.0;

    /// Returns the point of a timed run in the middle of this stage.
    pub(super) fn progress(self) -> f32 {
        (self.stage as f32 + 0.5) / DISTANCE_STAGES.len() as f32
    }

    /// Learns the results of a round, and changes the stage if they are clear.
    pub(super) fn count(&mut self, decided: usize, open: usize) {
        let games = (decided + open) as f32;
        if games == 0.0 {
            return;
        }
        let share = decided as f32 / games;
        self.decided += (share - self.decided) * (1.0 - (-games / Self::MEMORY).exp());
        let stage = if self.decided >= Self::ADVANCE {
            (self.stage + 1).min(DISTANCE_STAGES.len() - 1)
        } else if self.decided <= Self::RETREAT {
            self.stage.saturating_sub(1)
        } else {
            return;
        };
        if stage != self.stage {
            *self = Self {
                stage,
                decided: Self::START,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curriculum::distance_stage;

    #[test]
    fn the_gate_follows_the_share_of_decided_games() {
        let mut gate = Gate::default();
        for _ in 0..40 {
            gate.count(50, 50);
        }
        assert_eq!(gate.stage, 0);
        for _ in 0..200 {
            gate.count(90, 10);
        }
        assert_eq!(gate.stage, DISTANCE_STAGES.len() - 1);
        for (stage, &expected) in DISTANCE_STAGES.iter().enumerate() {
            let gate = Gate {
                stage,
                decided: 0.0,
            };
            assert_eq!(distance_stage(gate.progress()), expected);
        }
        gate.count(0, 0);
        assert_eq!(gate.stage, DISTANCE_STAGES.len() - 1);
        for _ in 0..200 {
            gate.count(0, 100);
        }
        assert_eq!(gate.stage, 0);
    }
}
