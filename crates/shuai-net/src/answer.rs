use crate::{CELLS, HORIZONS, OUTPUTS, RESOURCES, TOKENS};

/// The fast-path `24x24` action code that makes no move. Larger boards use `Frame::pass_action`.
pub const PASS: usize = TOKENS * CELLS * 8;

/// Where the outputs of a token are, after eight moves for each of its tiles.
const GENERAL: usize = CELLS * 8;
const LAND: usize = GENERAL + CELLS;
const PASSING: usize = LAND + CELLS;
const WINNING: usize = PASSING + 1;
const ENEMY_ARMY: usize = WINNING + 1;
const VALUE: usize = ENEMY_ARMY + 1;
/// Two outputs of each token hold the economy. Every number is the mean over eight tokens.
const ECONOMY: usize = VALUE + 1;
const ECONOMY_ROW: usize = 8;
const _: () = assert!(HORIZONS.len() * RESOURCES <= 2 * TOKENS / ECONOMY_ROW);

/// What the network says about one position.
#[derive(Debug, Clone, Copy)]
pub struct Answer<'a> {
    outputs: &'a [f32],
    tokens: usize,
}

impl<'a> Answer<'a> {
    /// Reads the network's outputs for one position (`tokens * OUTPUTS` floats).
    ///
    /// # Panics
    /// Panics if `outputs` is empty or not a whole multiple of [`OUTPUTS`].
    #[must_use]
    pub fn new(outputs: &'a [f32]) -> Self {
        assert!(!outputs.is_empty() && outputs.len().is_multiple_of(OUTPUTS));
        Self {
            outputs,
            tokens: outputs.len() / OUTPUTS,
        }
    }

    /// Returns the number of tokens represented by this answer.
    #[must_use]
    pub fn tokens(self) -> usize {
        self.tokens
    }

    /// Returns the pass action code matching this answer's token count.
    #[must_use]
    pub fn pass_action(self) -> usize {
        self.tokens * CELLS * 8
    }

    /// Returns the logit of an action (including pass).
    #[must_use]
    pub fn action(self, action: usize) -> f32 {
        if action == self.pass_action() {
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

    /// Returns the shaped return that training expects. Older weights never learned it.
    #[must_use]
    pub fn value(self) -> f32 {
        self.mean(VALUE)
    }

    /// Returns how far the [`resources`](crate::resources) over one of the [`HORIZONS`] should lie
    /// from the present ones, which each player can read off the scores.
    #[must_use]
    pub fn economy_change(self, horizon: usize, resource: usize) -> f32 {
        let sum: f32 = Self::economy_outputs(horizon, resource)
            .map(|output| self.outputs[output])
            .sum();
        sum * Self::ECONOMY_SHARE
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

    /// Returns the predicted scaled log enemy army (`ln(1 + patch_enemy_army) / 8.0`) in `token`.
    #[must_use]
    pub fn enemy_army_patch(self, token: usize) -> f32 {
        self.outputs[Self::enemy_army_output(token)]
    }

    #[expect(clippy::cast_precision_loss, reason = "token counts are small")]
    fn mean(self, output: usize) -> f32 {
        let sum: f32 = self.outputs.iter().skip(output).step_by(OUTPUTS).sum();
        sum / self.tokens as f32
    }

    /// How much each of its outputs counts in a number of the economy.
    pub const ECONOMY_SHARE: f32 = 1.0 / 8.0;

    /// Iterates over the outputs whose mean is [`Self::economy_change`].
    pub fn economy_outputs(horizon: usize, resource: usize) -> impl Iterator<Item = usize> {
        let number = horizon * RESOURCES + resource;
        let (column, row) = (
            number * ECONOMY_ROW / TOKENS,
            number % (TOKENS / ECONOMY_ROW),
        );
        (0..ECONOMY_ROW).map(move |token| (row * ECONOMY_ROW + token) * OUTPUTS + ECONOMY + column)
    }

    /// How much each token counts in the logits of a pass and of winning on the `24x24` fast path.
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

    /// Returns which output predicts the scaled log enemy army in a `3x3` token patch.
    #[must_use]
    pub fn enemy_army_output(token: usize) -> usize {
        token * OUTPUTS + ENEMY_ARMY
    }

    /// Iterates over the outputs whose mean is the logit of a pass on the `24x24` fast path.
    pub fn pass_outputs() -> impl Iterator<Item = usize> {
        (0..TOKENS).map(|token| token * OUTPUTS + PASSING)
    }

    /// Iterates over the outputs whose mean is the logit of winning on the `24x24` fast path.
    pub fn win_outputs() -> impl Iterator<Item = usize> {
        (0..TOKENS).map(|token| token * OUTPUTS + WINNING)
    }

    /// Iterates over the outputs whose mean is the expected return on the `24x24` fast path.
    pub fn value_outputs() -> impl Iterator<Item = usize> {
        (0..TOKENS).map(|token| token * OUTPUTS + VALUE)
    }
}
