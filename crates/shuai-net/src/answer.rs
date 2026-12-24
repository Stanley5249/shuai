use crate::{CELLS, OUTPUTS, TOKENS};

/// The action that makes no move. Smaller ones are moves, which [`crate::Frame`] names.
pub const PASS: usize = TOKENS * CELLS * 8;

/// Where the outputs of a token are, after eight moves for each of its tiles.
const GENERAL: usize = CELLS * 8;
const LAND: usize = GENERAL + CELLS;
const PASSING: usize = LAND + CELLS;
const WINNING: usize = PASSING + 1;

/// What the network says about one position.
#[derive(Debug, Clone, Copy)]
pub struct Answer<'a> {
    outputs: &'a [f32],
}

impl<'a> Answer<'a> {
    /// Reads the network's outputs for one position.
    ///
    /// # Panics
    /// Panics if there are not [`OUTPUTS`] numbers for each token.
    #[must_use]
    pub fn new(outputs: &'a [f32]) -> Self {
        assert_eq!(outputs.len(), TOKENS * OUTPUTS);
        Self { outputs }
    }

    /// Returns the logit of an action.
    #[must_use]
    pub fn action(self, action: usize) -> f32 {
        if action == PASS {
            self.mean(PASSING)
        } else {
            self.outputs[Self::action_output(action)]
        }
    }

    /// Returns the logit of winning.
    #[must_use]
    pub fn win(self) -> f32 {
        self.mean(WINNING)
    }

    /// Returns the logit of the opponent's general being in a slot.
    #[must_use]
    pub fn general(self, slot: usize) -> f32 {
        self.outputs[Self::general_output(slot)]
    }

    /// Returns the logit of the opponent owning a slot.
    #[must_use]
    pub fn enemy_land(self, slot: usize) -> f32 {
        self.outputs[Self::land_output(slot)]
    }

    fn mean(self, output: usize) -> f32 {
        let sum: f32 = self.outputs.iter().skip(output).step_by(OUTPUTS).sum();
        sum * Self::SHARE
    }

    /// How much each token counts in the logits of a pass and of winning.
    pub const SHARE: f32 = 1.0 / 64.0;

    /// Returns which output is the logit of a move.
    #[must_use]
    pub fn action_output(action: usize) -> usize {
        action / GENERAL * OUTPUTS + action % GENERAL
    }

    /// Returns which output is the logit of a general in a slot.
    #[must_use]
    pub fn general_output(slot: usize) -> usize {
        slot / CELLS * OUTPUTS + GENERAL + slot % CELLS
    }

    /// Returns which output is the logit of the opponent owning a slot.
    #[must_use]
    pub fn land_output(slot: usize) -> usize {
        slot / CELLS * OUTPUTS + LAND + slot % CELLS
    }

    /// Iterates over the outputs whose mean is the logit of a pass.
    pub fn pass_outputs() -> impl Iterator<Item = usize> {
        (0..TOKENS).map(|token| token * OUTPUTS + PASSING)
    }

    /// Iterates over the outputs whose mean is the logit of winning.
    pub fn win_outputs() -> impl Iterator<Item = usize> {
        (0..TOKENS).map(|token| token * OUTPUTS + WINNING)
    }
}
