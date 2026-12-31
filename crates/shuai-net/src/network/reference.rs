use super::{Evaluator, INPUTS, Network, Shape, TOKENS};
use crate::frame::TOKEN_SIDE;

/// Keeps the norm of a token without numbers finite.
const EPSILON: f32 = 1e-6;

impl Network {
    /// Runs the network on the [`INPUTS`] numbers of each token of one board.
    ///
    /// Returns [`crate::OUTPUTS`] numbers for each token.
    ///
    /// # Panics
    /// Panics if `inputs` has another length.
    #[must_use]
    pub fn forward(&self, inputs: &[f32]) -> Vec<f32> {
        self.forward_batch(inputs, 1)
    }

    fn first_layer_index(&self) -> usize {
        if self.shape.spatial { 1 } else { 2 }
    }

    fn answer_index(&self) -> usize {
        self.first_layer_index() + 4 * self.shape.layers
    }

    /// Returns the latent position of `count` boards: `width` numbers for each token, which
    /// [`Self::answers`] and [`Self::imagine`] read.
    ///
    /// # Panics
    /// Panics if `inputs` has another length.
    #[must_use]
    pub fn represent(&self, inputs: &[f32], count: usize) -> Vec<f32> {
        assert!(count > 0 && inputs.len() == count * TOKENS * INPUTS);
        let mut x = multiply(inputs, self.matrix(0), count * TOKENS);
        if !self.shape.spatial {
            for board in x.chunks_exact_mut(TOKENS * self.shape.width) {
                add(board, self.matrix(1));
            }
        }
        self.run_layers(x, self.first_layer_index(), self.shape.layers)
    }

    /// Answers from latent positions.
    #[must_use]
    pub fn answers(&self, latents: &[f32]) -> Vec<f32> {
        let rows = latents.len() / self.shape.width;
        multiply(latents, self.matrix(self.answer_index()), rows)
    }

    /// Returns what only an imagining network says about latent positions: [`crate::FORESIGHT`] numbers
    /// for each token, which [`crate::Foresight`] reads.
    ///
    /// # Panics
    /// Panics if the network has no dynamics.
    #[must_use]
    pub fn foresights(&self, latents: &[f32]) -> Vec<f32> {
        assert!(self.shape.dynamics > 0, "the network cannot imagine");
        let last = self.ranges.len() - 1;
        multiply(latents, self.matrix(last), latents.len() / self.shape.width)
    }

    /// Returns the latent positions one tick after `latents`, one for each of `moves`.
    ///
    /// # Panics
    /// Panics if the network has no dynamics or the numbers do not match.
    #[must_use]
    pub fn imagine(&self, latents: &[f32], moves: &[crate::Moves]) -> Vec<f32> {
        assert!(self.shape.dynamics > 0, "the network cannot imagine");
        let (width, count) = (self.shape.width, moves.len());
        assert_eq!(latents.len(), count * TOKENS * width);
        let first = self.answer_index() + 1;
        let act = self.matrix(first);
        let row = |input: usize| &act[input * width..][..width];
        let mut x = latents.to_vec();
        let mut shared = vec![0.0; width];
        for (board, moves) in x.chunks_exact_mut(TOKENS * width).zip(moves) {
            shared.fill(0.0);
            for (number, input) in moves.shared().into_iter().zip(INPUTS - crate::GLOBALS..) {
                if number != 0.0 {
                    add_scaled(&mut shared, row(input), number);
                }
            }
            for token in board.chunks_exact_mut(width) {
                add(token, &shared);
            }
            for input in moves.entries().into_iter().flatten() {
                add(
                    &mut board[input / INPUTS * width..][..width],
                    row(input % INPUTS),
                );
            }
        }
        self.run_layers(x, first + 1, self.shape.dynamics)
    }

    fn matrix(&self, index: usize) -> &[f32] {
        &self.weights[self.ranges[index].clone()]
    }

    /// Adds `layers` layers, whose matrices start at `first`, to `x` and normalizes the sum.
    fn run_layers(&self, mut x: Vec<f32>, first: usize, layers: usize) -> Vec<f32> {
        let Shape {
            width,
            heads,
            hidden,
            spatial,
            ..
        } = self.shape;
        let rows = x.len() / width;
        let mut matrices = self.ranges[first..]
            .iter()
            .map(|range| &self.weights[range.clone()]);
        let mut next = || matrices.next().expect("the weights fit the shape");
        for _ in 0..layers {
            let mixed = multiply(&normalize(&x, width), next(), rows);
            let attended = attend(&mixed, width, heads);
            add(&mut x, &multiply(&attended, next(), rows));
            let mut wide = multiply(&normalize(&x, width), next(), rows);
            for number in &mut wide {
                *number = number.max(0.0);
            }
            if spatial {
                wide = shift(&wide, hidden);
            }
            add(&mut x, &multiply(&wide, next(), rows));
        }
        normalize(&x, width)
    }
}

/// Splits the numbers of each token into six groups. Two stay, and the others come from the
/// tokens above, below, left and right.
fn shift(x: &[f32], hidden: usize) -> Vec<f32> {
    let group = hidden / 6;
    let mut shifted = vec![0.0; x.len()];
    let boards = x.chunks_exact(TOKENS * hidden);
    for (from, to) in boards.zip(shifted.chunks_exact_mut(TOKENS * hidden)) {
        for (token, to) in to.chunks_exact_mut(hidden).enumerate() {
            let (row, column) = (token / TOKEN_SIDE, token % TOKEN_SIDE);
            let sources = [
                Some(token),
                Some(token),
                (row > 0).then(|| token - TOKEN_SIDE),
                (row + 1 < TOKEN_SIDE).then(|| token + TOKEN_SIDE),
                (column > 0).then(|| token - 1),
                (column + 1 < TOKEN_SIDE).then(|| token + 1),
            ];
            for (part, source) in sources.into_iter().enumerate() {
                if let Some(source) = source {
                    let part = part * group..(part + 1) * group;
                    to[part.clone()].copy_from_slice(&from[source * hidden..][part]);
                }
            }
        }
    }
    shifted
}

/// Mixes the tokens of each board. `mixed` holds the queries, keys and values of every head.
#[expect(clippy::cast_precision_loss, reason = "a head is small")]
fn attend(mixed: &[f32], width: usize, heads: usize) -> Vec<f32> {
    let depth = width / heads;
    let scale = 1.0 / (depth as f32).sqrt();
    let row = 3 * width;
    let mut attended = vec![0.0; mixed.len() / 3];
    let boards = mixed.chunks_exact(TOKENS * row);
    for (mixed, attended) in boards.zip(attended.chunks_exact_mut(TOKENS * width)) {
        for head in 0..heads {
            let part = |token: usize, part: usize| {
                &mixed[token * row + part * width + head * depth..][..depth]
            };
            for (token, attended) in attended.chunks_exact_mut(width).enumerate() {
                let query = part(token, 0);
                let mut scores: [f32; TOKENS] = std::array::from_fn(|other| {
                    let key = part(other, 1).iter();
                    scale * query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>()
                });
                let most = scores.iter().copied().fold(f32::MIN, f32::max);
                for score in &mut scores {
                    *score = (*score - most).exp();
                }
                let sum: f32 = scores.iter().sum();
                for (other, score) in scores.into_iter().enumerate() {
                    add_scaled(
                        &mut attended[head * depth..][..depth],
                        part(other, 2),
                        score / sum,
                    );
                }
            }
        }
    }
    attended
}

fn normalize(x: &[f32], width: usize) -> Vec<f32> {
    let mut normalized = x.to_vec();
    for token in normalized.chunks_exact_mut(width) {
        #[expect(clippy::cast_precision_loss, reason = "a token is small")]
        let mean = token.iter().map(|number| number * number).sum::<f32>() / width as f32;
        let scale = 1.0 / (mean + EPSILON).sqrt();
        for number in token {
            *number *= scale;
        }
    }
    normalized
}

fn add_scaled(x: &mut [f32], y: &[f32], scale: f32) {
    for (x, y) in x.iter_mut().zip(y) {
        *x += scale * y;
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (x, y) in x.iter_mut().zip(y) {
        *x += y;
    }
}

/// Multiplies two matrices that are stored row by row.
fn multiply(left: &[f32], right: &[f32], rows: usize) -> Vec<f32> {
    let inner = left.len() / rows;
    let columns = right.len() / inner;
    assert!(left.len() == rows * inner && right.len() == inner * columns);
    let mut result = vec![0.0; rows * columns];
    for (left, result) in left
        .chunks_exact(inner)
        .zip(result.chunks_exact_mut(columns))
    {
        for (&number, right) in left.iter().zip(right.chunks_exact(columns)) {
            if number != 0.0 {
                add_scaled(result, right, number);
            }
        }
    }
    result
}
