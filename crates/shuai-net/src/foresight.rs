use crate::{
    Answer, CELLS, CHANNELS, FORESIGHT, GLOBALS, INPUTS, OUTPUTS, PASS, PATCH, SIDE, TOKENS,
};

/// The numbers that describe the economy: own land, the opponent's land, own army and the
/// opponent's army.
pub const RESOURCES: usize = 4;

/// The ticks over which the network predicts the economy. Each horizon weighs the future by
/// `1 - 1 / horizon` per tick, so that predictions can learn from later predictions.
pub const HORIZONS: [f32; 3] = [10.0, 50.0, 200.0];

/// Scales the land and armies of both players, own numbers first, for the network.
#[must_use]
#[expect(clippy::cast_precision_loss, reason = "armies fit f32")]
pub fn resources(land: [u32; 2], army: [i64; 2]) -> [f32; RESOURCES] {
    let scale = |number: f32| number.max(0.0).ln_1p() / 5.0;
    [
        scale(land[0] as f32),
        scale(land[1] as f32),
        scale(army[0] as f32),
        scale(army[1] as f32),
    ]
}

/// What both players do in a tick, in action codes of the same fast-path frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Moves {
    pub own: usize,
    /// The opponent's action, or `None` to expect the usual one.
    pub other: Option<usize>,
    /// The turn before the tick.
    pub turn: u32,
}

/// Where a tile that moves starts and ends. The first nine channels of a player name its start
/// and direction, so the token of the target would not know that an army arrives.
const OWN_TARGET: usize = 144;
const OTHER_TARGET: usize = OWN_TARGET + CELLS;
const _: () = assert!(OTHER_TARGET + CELLS <= CELLS * CHANNELS);

impl Moves {
    /// The most tokens inputs that the moves of a tick fill in.
    pub const ENTRIES: usize = 4;

    /// Returns the numbers that every token gets.
    #[must_use]
    #[expect(clippy::cast_precision_loss, reason = "turns fit f32")]
    pub fn shared(self) -> [f32; GLOBALS] {
        let flag = |is_set: bool| f32::from(u8::from(is_set));
        let phase = (self.turn % 50) as f32 / 50.0 * std::f32::consts::TAU;
        let mut shared = [0.0; GLOBALS];
        shared[..9].copy_from_slice(&[
            flag(self.own == PASS),
            flag(self.other == Some(PASS)),
            flag(self.other.is_none()),
            // Generals and cities recruit when the next turn is even, and all land every 50.
            flag(self.turn % 2 == 1),
            flag(self.turn % 50 == 49),
            phase.sin(),
            phase.cos(),
            (self.turn as f32 / 500.0).min(4.0),
            1.0,
        ]);
        shared
    }

    /// Returns the inputs that are one, as an index into the board.
    #[must_use]
    pub fn entries(self) -> [Option<usize>; Self::ENTRIES] {
        let place = |action: Option<usize>, start: usize, target: usize| {
            let action = action.filter(|&action| action != PASS);
            let slot = |slot: usize, column: usize| slot / CELLS * INPUTS + column;
            [
                action.map(|code| slot(code / 8, start + code % (8 * CELLS))),
                action
                    .and_then(target_slot)
                    .map(|end| slot(end, target + end % CELLS)),
            ]
        };
        let [own, own_end] = place(Some(self.own), 0, OWN_TARGET);
        let [other, other_end] = place(self.other, 8 * CELLS, OTHER_TARGET);
        [own, own_end, other, other_end]
    }
}

/// Returns the slot where a move of a fast-path frame ends, unless it leaves the board.
#[must_use]
fn target_slot(action: usize) -> Option<usize> {
    const TOKEN_SIDE: usize = SIDE / PATCH;
    let slot = action / 8;
    let (token, cell) = (slot / CELLS, slot % CELLS);
    let row = token / TOKEN_SIDE * PATCH + cell / PATCH;
    let column = token % TOKEN_SIDE * PATCH + cell % PATCH;
    let (row, column) = match action / 2 % 4 {
        0 => (row.checked_sub(1)?, column),
        1 => (row + 1, column),
        2 => (row, column.checked_sub(1)?),
        _ => (row, column + 1),
    };
    let token = row / PATCH * TOKEN_SIDE + column / PATCH;
    (row < SIDE && column < SIDE).then(|| token * CELLS + row % PATCH * PATCH + column % PATCH)
}

const MINE: usize = 8 * CELLS;
const ARMY: usize = MINE + CELLS;
const OTHER_PASSING: usize = ARMY + CELLS;
const NOW: usize = OTHER_PASSING + 1;
const _: () = assert!(NOW + RESOURCES <= FORESIGHT);

/// What an imagining network says about a latent position beside its [`Answer`].
#[derive(Debug, Clone, Copy)]
pub struct Foresight<'a>(&'a [f32]);

impl<'a> Foresight<'a> {
    /// # Panics
    /// Panics if there are not [`FORESIGHT`] numbers for each token of a fast-path board.
    #[must_use]
    pub fn new(outputs: &'a [f32]) -> Self {
        assert_eq!(outputs.len(), TOKENS * FORESIGHT);
        Self(outputs)
    }

    /// Returns the logit of an action of the opponent.
    #[must_use]
    pub fn other_action(self, action: usize) -> f32 {
        if action == PASS {
            self.mean(OTHER_PASSING)
        } else {
            self.0[Self::other_action_output(action)]
        }
    }

    /// Returns the logit of owning a slot.
    #[must_use]
    pub fn mine(self, slot: usize) -> f32 {
        self.0[Self::mine_output(slot)]
    }

    /// Returns the army on a slot, scaled like [`Self::scale_army`].
    #[must_use]
    pub fn army(self, slot: usize) -> f32 {
        self.0[Self::army_output(slot)]
    }

    /// Returns the [`resources`] at this position.
    #[must_use]
    pub fn now(self, resource: usize) -> f32 {
        self.mean(NOW + resource)
    }

    #[expect(clippy::cast_precision_loss, reason = "token counts are small")]
    fn mean(self, output: usize) -> f32 {
        self.0.iter().skip(output).step_by(FORESIGHT).sum::<f32>() / TOKENS as f32
    }

    /// Scales an army for the network. Armies of the opponent are negative.
    #[must_use]
    #[expect(clippy::cast_precision_loss, reason = "armies fit f32")]
    pub fn scale_army(army: i32, is_mine: bool) -> f32 {
        let size = (army.max(0) as f32).ln_1p() / 4.0;
        if is_mine { size } else { -size }
    }

    #[must_use]
    pub fn other_action_output(action: usize) -> usize {
        action / MINE * FORESIGHT + action % MINE
    }

    #[must_use]
    pub fn mine_output(slot: usize) -> usize {
        slot / CELLS * FORESIGHT + MINE + slot % CELLS
    }

    #[must_use]
    pub fn army_output(slot: usize) -> usize {
        slot / CELLS * FORESIGHT + ARMY + slot % CELLS
    }

    /// Iterates over the outputs whose mean is the logit of the opponent's pass.
    pub fn other_pass_outputs() -> impl Iterator<Item = usize> {
        (0..TOKENS).map(|token| token * FORESIGHT + OTHER_PASSING)
    }

    /// Iterates over the outputs whose mean is [`Self::now`].
    pub fn now_outputs(resource: usize) -> impl Iterator<Item = usize> {
        (0..TOKENS).map(move |token| token * FORESIGHT + NOW + resource)
    }
}

const _: () = assert!(Answer::SHARE * TOKENS as f32 == 1.0 && OUTPUTS == 96);

#[cfg(test)]
mod tests {
    use fastrand::Rng;
    use shuai_sim::prelude::{Attack, Grid};

    use super::*;
    use crate::{Frame, Network, Shape};

    #[test]
    fn targets_follow_the_frame() {
        let mut rng = Rng::with_seed(3);
        let grid = Grid {
            width: 19,
            height: 21,
        };
        for _ in 0..20 {
            let frame = Frame::random(grid, &mut rng);
            for (start, end) in [(40, 41), (40, 39), (40, 59), (40, 21)] {
                let attack = Attack {
                    start,
                    end,
                    half: false,
                };
                let action = frame.action(attack).unwrap();
                assert_eq!(target_slot(action), Some(frame.slot(end)));
            }
        }
    }

    #[test]
    fn imagined_positions_do_not_depend_on_the_batch() {
        let mut rng = Rng::with_seed(4);
        let shape = Shape {
            width: 32,
            layers: 1,
            heads: 1,
            hidden: 32,
            dynamics: 2,
        };
        let network = Network::random(shape, &mut rng);
        let network = Network::decode(&network.encode()).unwrap();
        assert_eq!(network.shape(), shape);
        let latents: Vec<f32> = (0..2 * TOKENS * 32).map(|_| rng.f32() - 0.5).collect();
        let moves = [
            Moves {
                own: 100,
                other: None,
                turn: 49,
            },
            Moves {
                own: PASS,
                other: Some(3000),
                turn: 50,
            },
        ];
        let both = network.imagine(&latents, &moves);
        let second = network.imagine(&latents[TOKENS * 32..], &moves[1..]);
        for (a, b) in both[TOKENS * 32..].iter().zip(&second) {
            assert!((a - b).abs() < 1e-4);
        }
        assert_eq!(network.foresights(&both).len(), 2 * TOKENS * FORESIGHT);
        assert_eq!(network.answers(&both).len(), 2 * TOKENS * OUTPUTS);
    }
}
