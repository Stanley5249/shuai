use std::collections::HashMap;
use std::ops::Range;

use fastrand::Rng;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use thiserror::Error;

use crate::frame::FAST_TOKEN_SIDE;
use crate::{FORESIGHT, INPUTS, OUTPUTS, SEARCH_WEIGHTS, SearchWeights, TOKENS};

/// Keeps the norm of a token without numbers finite.
const EPSILON: f32 = 1e-6;

/// A file that does not hold a network.
#[derive(Debug, Error)]
pub enum NetworkError {
    /// The bytes are not a safetensors file.
    #[error("the file is not in the safetensors format")]
    Format(#[from] safetensors::SafeTensorError),
    /// The header does not give the network's shape.
    #[error("the file does not say how large its network is")]
    Shape,
    /// A tensor has another size than the shape asks for.
    #[error("tensor {0} has the wrong size or type")]
    Tensor(String),
}

/// How large a network is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// The numbers of a token inside the network.
    pub width: usize,
    /// The layers, each with attention and a feed-forward part.
    pub layers: usize,
    /// The attention heads of a layer.
    pub heads: usize,
    /// The numbers of a token inside a feed-forward part.
    pub hidden: usize,
    /// The layers that turn a latent position and the moves of a tick into the next one. A
    /// network without any cannot imagine.
    pub dynamics: usize,
}

impl Shape {
    /// Returns the name, rows and columns of each matrix, in the order of the weights.
    #[must_use]
    pub fn matrices(self) -> Vec<(String, usize, usize)> {
        let Self { width, hidden, .. } = self;
        let mut matrices = vec![
            ("embed".to_owned(), INPUTS, width),
            ("place".to_owned(), TOKENS, width),
        ];
        let layer = |layer: usize| {
            [
                (format!("{layer}.attend"), width, 3 * width),
                (format!("{layer}.join"), width, width),
                (format!("{layer}.widen"), width, hidden),
                (format!("{layer}.narrow"), hidden, width),
            ]
        };
        matrices.extend((0..self.layers).flat_map(layer));
        matrices.push(("answer".to_owned(), width, OUTPUTS));
        if self.dynamics > 0 {
            matrices.push(("act".to_owned(), INPUTS, width));
            matrices.extend((self.layers..self.layers + self.dynamics).flat_map(layer));
            matrices.push(("foresee".to_owned(), width, FORESIGHT));
        }
        matrices
    }

    /// Returns the number of weights.
    #[must_use]
    pub fn size(self) -> usize {
        self.matrices()
            .iter()
            .map(|(_, rows, columns)| rows * columns)
            .sum()
    }
}

/// Evaluates one or more encoded board inputs (`tokens * INPUTS` floats per board).
///
/// [`Network`] provides the default CPU implementation. Native hosts can supply an accelerator
/// backend without introducing I/O into `shuai-net`, keeping WebAssembly builds intact.
pub trait Evaluator: Send + Sync + std::fmt::Debug {
    /// Runs a forward pass on one fast-path `24x24` board (`inputs.len() == TOKENS * INPUTS`).
    fn forward(&self, inputs: &[f32]) -> Vec<f32>;

    /// Runs a forward pass on `count` fast-path `24x24` boards packed contiguously.
    fn forward_batch(&self, inputs: &[f32], count: usize) -> Vec<f32> {
        let board_in = TOKENS * INPUTS;
        assert_eq!(inputs.len(), count * board_in);
        let mut out = Vec::with_capacity(count * TOKENS * OUTPUTS);
        for chunk in inputs.chunks_exact(board_in) {
            out.extend_from_slice(&self.forward(chunk));
        }
        out
    }

    /// Runs a forward pass on `count` boards with arbitrary token grid `(token_rows, token_cols)`.
    ///
    /// Fast-path `24x24` boards pass `(8, 8)`. Larger maps (`32x32`, `50x50+`) pass their
    /// dynamic token grid and interpolate the `8x8` positional embedding.
    fn forward_grid_batch(
        &self,
        inputs: &[f32],
        count: usize,
        token_rows: usize,
        token_cols: usize,
    ) -> Vec<f32> {
        if token_rows == FAST_TOKEN_SIDE && token_cols == FAST_TOKEN_SIDE {
            return self.forward_batch(inputs, count);
        }
        panic!(
            "evaluator does not support dynamic token grid {token_rows}x{token_cols}; use Network or a grid-aware backend"
        );
    }
}

impl Evaluator for Network {
    fn forward(&self, inputs: &[f32]) -> Vec<f32> {
        Self::forward(self, inputs)
    }

    fn forward_batch(&self, inputs: &[f32], count: usize) -> Vec<f32> {
        self.forward_grid_batch(inputs, count, FAST_TOKEN_SIDE, FAST_TOKEN_SIDE)
    }

    fn forward_grid_batch(
        &self,
        inputs: &[f32],
        count: usize,
        token_rows: usize,
        token_cols: usize,
    ) -> Vec<f32> {
        Self::forward_grid_batch(self, inputs, count, token_rows, token_cols)
    }
}

/// The weights of a transformer that reads a board of tokens, plus optional learned search
/// heuristic weights.
///
/// Each layer adds attention, then a feed-forward part, to its normalized input. Its
/// matrices have no biases, and the norms have no weights.
#[derive(Debug, Clone)]
pub struct Network {
    shape: Shape,
    weights: Vec<f32>,
    /// Where each matrix is in the weights.
    ranges: Vec<Range<usize>>,
    search: Option<SearchWeights>,
}

impl Network {
    /// Uses weights in the order of [`Shape::matrices`].
    ///
    /// # Panics
    /// Panics if their number does not fit the shape.
    #[must_use]
    pub fn new(shape: Shape, weights: Vec<f32>) -> Self {
        assert_eq!(weights.len(), shape.size());
        let mut end = 0;
        let ranges = (shape.matrices().iter())
            .map(|(_, rows, columns)| {
                let start = end;
                end += rows * columns;
                start..end
            })
            .collect();
        Self {
            shape,
            weights,
            ranges,
            search: None,
        }
    }

    /// Returns an untrained network.
    #[must_use]
    #[expect(clippy::cast_precision_loss, reason = "a network has few rows")]
    pub fn random(shape: Shape, rng: &mut Rng) -> Self {
        let mut weights = Vec::with_capacity(shape.size());
        for (name, rows, columns) in shape.matrices() {
            let gain = match name.rsplit('.').next() {
                Some("place" | "answer" | "foresee") => 0.1,
                // Every layer adds to the same sum.
                Some("join" | "narrow") => 1.0 / (2.0 * shape.layers as f32).sqrt(),
                _ => 1.0,
            };
            let scale = gain * (3.0 / rows as f32).sqrt();
            weights.extend((0..rows * columns).map(|_| scale * (2.0 * rng.f32() - 1.0)));
        }
        Self::new(shape, weights)
    }

    /// Returns a network that answers the same and has untrained dynamics.
    ///
    /// # Panics
    /// Panics if the network already has dynamics.
    #[must_use]
    pub fn with_dynamics(&self, dynamics: usize, rng: &mut Rng) -> Self {
        assert_eq!(self.shape.dynamics, 0, "the network can already imagine");
        let mut weights = Self::random(
            Shape {
                dynamics,
                ..self.shape
            },
            rng,
        )
        .weights;
        // The matrices of the dynamics come after all others.
        weights[..self.weights.len()].copy_from_slice(&self.weights);
        Self::new(
            Shape {
                dynamics,
                ..self.shape
            },
            weights,
        )
    }

    /// Returns the network's shape.
    #[must_use]
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Returns the weights in the order of [`Shape::matrices`].
    #[must_use]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Returns the optional learned search heuristic weights stored in this checkpoint.
    #[must_use]
    pub fn search_weights(&self) -> Option<&SearchWeights> {
        self.search.as_ref()
    }

    /// Returns a clone of this network carrying the given learned search heuristic weights.
    #[must_use]
    pub fn with_search_weights(&self, search: SearchWeights) -> Self {
        let mut copy = self.clone();
        copy.search = Some(search);
        copy
    }

    /// Reads a safetensors file.
    ///
    /// # Errors
    /// Returns an error if the file is damaged or holds something else.
    pub fn decode(file: &[u8]) -> Result<Self, NetworkError> {
        let (_, header) = SafeTensors::read_metadata(file)?;
        let field = |name: &str| {
            let fields = header.metadata().as_ref()?;
            fields.get(name)?.parse::<usize>().ok()
        };
        let shape = (|| {
            Some(Shape {
                width: field("width")?,
                layers: field("layers")?,
                heads: field("heads")?,
                hidden: field("hidden")?,
                dynamics: field("dynamics").unwrap_or(0),
            })
        })();
        let shape = shape.ok_or(NetworkError::Shape)?;
        let tensors = SafeTensors::deserialize(file)?;
        let mut weights = Vec::new();
        for (name, rows, columns) in shape.matrices() {
            let tensor = tensors.tensor(&name)?;
            if tensor.dtype() != Dtype::F32 || tensor.shape() != [rows, columns] {
                return Err(NetworkError::Tensor(name));
            }
            let (numbers, _) = tensor.data().as_chunks::<4>();
            weights.extend(numbers.iter().map(|&bytes| f32::from_le_bytes(bytes)));
        }
        let mut network = Self::new(shape, weights);
        if let Ok(tensor) = tensors.tensor("search.weights") {
            if tensor.dtype() != Dtype::F32 || tensor.shape() != [SEARCH_WEIGHTS] {
                return Err(NetworkError::Tensor("search.weights".to_owned()));
            }
            let (numbers, _) = tensor.data().as_chunks::<4>();
            let mut values = [0.0_f32; SEARCH_WEIGHTS];
            for (slot, &bytes) in values.iter_mut().zip(numbers) {
                *slot = f32::from_le_bytes(bytes);
            }
            network.search = Some(SearchWeights(values));
        }
        Ok(network)
    }

    /// Writes a safetensors file.
    ///
    /// # Panics
    /// Never panics, because the matrices match their own shape.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let Shape {
            width,
            layers,
            heads,
            hidden,
            dynamics,
        } = self.shape;
        let header = [
            ("format".to_owned(), "v2".to_owned()),
            ("inputs".to_owned(), INPUTS.to_string()),
            ("width".to_owned(), width.to_string()),
            ("layers".to_owned(), layers.to_string()),
            ("heads".to_owned(), heads.to_string()),
            ("hidden".to_owned(), hidden.to_string()),
            ("dynamics".to_owned(), dynamics.to_string()),
        ];
        let bytes: Vec<u8> = self.weights.iter().flat_map(|w| w.to_le_bytes()).collect();
        let search_bytes: Vec<u8> = self
            .search
            .as_ref()
            .map_or_default(|s| s.0.iter().flat_map(|w| w.to_le_bytes()).collect());
        let matrices = self.shape.matrices();
        let mut tensors: Vec<(String, TensorView<'_>)> = (matrices.iter().zip(&self.ranges))
            .map(|((name, rows, columns), range)| {
                let data = &bytes[4 * range.start..4 * range.end];
                let view = TensorView::new(Dtype::F32, vec![*rows, *columns], data);
                (name.clone(), view.expect("a range covers its matrix"))
            })
            .collect();
        if self.search.is_some() {
            let view = TensorView::new(Dtype::F32, vec![SEARCH_WEIGHTS], &search_bytes)
                .expect("search weights have fixed shape");
            tensors.push(("search.weights".to_owned(), view));
        }
        safetensors::serialize(tensors, Some(HashMap::from(header)))
            .expect("the tensors have valid shapes")
    }

    /// Runs the network on the [`INPUTS`] numbers of each token of one `24x24` board.
    ///
    /// Returns [`OUTPUTS`] numbers for each token.
    ///
    /// # Panics
    /// Panics if `inputs` has another length.
    #[must_use]
    pub fn forward(&self, inputs: &[f32]) -> Vec<f32> {
        self.forward_grid_batch(inputs, 1, FAST_TOKEN_SIDE, FAST_TOKEN_SIDE)
    }

    /// Runs the network on one board of arbitrary token grid `(token_rows, token_cols)`.
    ///
    /// # Panics
    /// Panics if `inputs.len() != token_rows * token_cols * INPUTS`.
    #[must_use]
    pub fn forward_grid(&self, inputs: &[f32], token_rows: usize, token_cols: usize) -> Vec<f32> {
        self.forward_grid_batch(inputs, 1, token_rows, token_cols)
    }

    /// Runs a batched forward pass on `count` boards of token grid `(token_rows, token_cols)`.
    ///
    /// Packs all `count * tokens` rows into single batched `sgemm` calls per linear layer.
    ///
    /// # Panics
    /// Panics if `inputs.len() != count * token_rows * token_cols * INPUTS`.
    #[must_use]
    pub fn forward_grid_batch(
        &self,
        inputs: &[f32],
        count: usize,
        token_rows: usize,
        token_cols: usize,
    ) -> Vec<f32> {
        let latents = self.represent(inputs, count, token_rows, token_cols);
        let rows = count * token_rows * token_cols;
        multiply(&latents, self.matrix(2 + 4 * self.shape.layers), rows)
    }

    /// Returns the latent position of `count` boards: `width` numbers for each token, which
    /// [`Self::answers`] and [`Self::imagine`] read.
    ///
    /// # Panics
    /// Panics if `inputs.len() != count * token_rows * token_cols * INPUTS`.
    #[must_use]
    pub fn represent(
        &self,
        inputs: &[f32],
        count: usize,
        token_rows: usize,
        token_cols: usize,
    ) -> Vec<f32> {
        let tokens = token_rows * token_cols;
        assert!(tokens > 0 && count > 0);
        assert_eq!(inputs.len(), count * tokens * INPUTS);
        let width = self.shape.width;
        let total_rows = count * tokens;
        let mut x = multiply(inputs, self.matrix(0), total_rows);
        let place_raw = self.matrix(1);
        let place_interp;
        let place: &[f32] = if token_rows == FAST_TOKEN_SIDE && token_cols == FAST_TOKEN_SIDE {
            place_raw
        } else {
            place_interp = interpolate_place(place_raw, token_rows, token_cols, width);
            &place_interp
        };
        for board in x.chunks_exact_mut(tokens * width) {
            add(board, place);
        }

        self.run_layers(x, 2, self.shape.layers, [count, tokens])
    }

    /// Answers from latent positions of fast-path boards.
    #[must_use]
    pub fn answers(&self, latents: &[f32]) -> Vec<f32> {
        let rows = latents.len() / self.shape.width;
        multiply(latents, self.matrix(2 + 4 * self.shape.layers), rows)
    }

    /// Returns what only an imagining network says about latent positions: [`FORESIGHT`] numbers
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

    /// Returns the latent positions one tick after fast-path `latents`, one for each of `moves`.
    ///
    /// # Panics
    /// Panics if the network has no dynamics or the numbers do not match.
    #[must_use]
    pub fn imagine(&self, latents: &[f32], moves: &[crate::Moves]) -> Vec<f32> {
        assert!(self.shape.dynamics > 0, "the network cannot imagine");
        let (width, count) = (self.shape.width, moves.len());
        assert_eq!(latents.len(), count * TOKENS * width);
        let first = 2 + 4 * self.shape.layers + 1;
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
        self.run_layers(x, first + 1, self.shape.dynamics, [count, TOKENS])
    }

    fn matrix(&self, index: usize) -> &[f32] {
        &self.weights[self.ranges[index].clone()]
    }

    /// Adds `layers` layers, whose matrices start at `first`, to `x` and normalizes the sum.
    fn run_layers(
        &self,
        mut x: Vec<f32>,
        first: usize,
        layers: usize,
        [count, tokens]: [usize; 2],
    ) -> Vec<f32> {
        let Shape {
            width,
            heads,
            hidden,
            ..
        } = self.shape;
        let total_rows = count * tokens;
        let mut matrices = self.ranges[first..]
            .iter()
            .map(|range| &self.weights[range.clone()]);
        let mut next = || matrices.next().expect("the weights fit the shape");
        let mut attended = vec![0.0; total_rows * width];
        let mut scores = vec![0.0; tokens * tokens];
        for _ in 0..layers {
            let mixed = multiply(&normalize(&x, width), next(), total_rows);
            attend_batch(
                &mixed,
                count,
                tokens,
                width,
                heads,
                &mut scores,
                &mut attended,
            );
            add(&mut x, &multiply(&attended, next(), total_rows));
            let mut wide = multiply(&normalize(&x, width), next(), total_rows);
            debug_assert_eq!(wide.len(), total_rows * hidden);
            for number in &mut wide {
                *number = number.max(0.0);
            }
            add(&mut x, &multiply(&wide, next(), total_rows));
        }
        normalize(&x, width)
    }
}

/// Bilinearly interpolates the `8x8` positional embedding grid to `token_rows x token_cols`.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "token grid dimensions are small non-negative integers"
)]
fn interpolate_place(
    place: &[f32],
    token_rows: usize,
    token_cols: usize,
    width: usize,
) -> Vec<f32> {
    let mut out = vec![0.0; token_rows * token_cols * width];
    let src_max = (FAST_TOKEN_SIDE - 1) as f32;
    let r_den = token_rows.saturating_sub(1).max(1) as f32;
    let c_den = token_cols.saturating_sub(1).max(1) as f32;
    for r in 0..token_rows {
        let sr = (r as f32) * src_max / r_den;
        let r0 = (sr.floor() as usize).min(FAST_TOKEN_SIDE - 1);
        let r1 = (r0 + 1).min(FAST_TOKEN_SIDE - 1);
        let wr = sr - r0 as f32;
        for c in 0..token_cols {
            let sc = (c as f32) * src_max / c_den;
            let c0 = (sc.floor() as usize).min(FAST_TOKEN_SIDE - 1);
            let c1 = (c0 + 1).min(FAST_TOKEN_SIDE - 1);
            let wc = sc - c0 as f32;

            let p00 = &place[(r0 * FAST_TOKEN_SIDE + c0) * width..][..width];
            let p01 = &place[(r0 * FAST_TOKEN_SIDE + c1) * width..][..width];
            let p10 = &place[(r1 * FAST_TOKEN_SIDE + c0) * width..][..width];
            let p11 = &place[(r1 * FAST_TOKEN_SIDE + c1) * width..][..width];
            let dst = &mut out[(r * token_cols + c) * width..][..width];
            let w00 = (1.0 - wr) * (1.0 - wc);
            let w01 = (1.0 - wr) * wc;
            let w10 = wr * (1.0 - wc);
            let w11 = wr * wc;
            for i in 0..width {
                dst[i] = w00 * p00[i] + w01 * p01[i] + w10 * p10[i] + w11 * p11[i];
            }
        }
    }
    out
}

/// Runs multi-head self-attention for a batch of `count` boards with `tokens` each.
#[expect(clippy::cast_precision_loss, reason = "a head is small")]
fn attend_batch(
    mixed: &[f32],
    count: usize,
    tokens: usize,
    width: usize,
    heads: usize,
    scores: &mut [f32],
    attended: &mut [f32],
) {
    let depth = width / heads;
    let scale = 1.0 / (depth as f32).sqrt();
    let row = 3 * width;
    let mixed_board = tokens * row;
    let att_board = tokens * width;
    attended.fill(0.0);
    for b in 0..count {
        let board_mixed = &mixed[b * mixed_board..(b + 1) * mixed_board];
        let board_att = &mut attended[b * att_board..(b + 1) * att_board];
        for head in 0..heads {
            let [queries, keys, values] =
                [0, 1, 2].map(|part| &board_mixed[part * width + head * depth..]);
            product(
                [tokens, depth, tokens],
                scale,
                (queries, [row, 1]),
                (keys, [1, row]),
                (scores, tokens),
            );
            for row_scores in scores.chunks_exact_mut(tokens) {
                let most = row_scores.iter().copied().fold(f32::MIN, f32::max);
                let mut sum = 0.0;
                for score in &mut *row_scores {
                    *score = (*score - most).exp();
                    sum += *score;
                }
                for score in row_scores {
                    *score /= sum;
                }
            }
            product(
                [tokens, tokens, depth],
                1.0,
                (scores, [tokens, 1]),
                (values, [row, 1]),
                (&mut board_att[head * depth..], width),
            );
        }
    }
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
    let mut result = vec![0.0; rows * columns];
    product(
        [rows, inner, columns],
        1.0,
        (left, [inner, 1]),
        (right, [columns, 1]),
        (&mut result, columns),
    );
    result
}

/// Writes `scale * left * right`. Each input comes with the steps between its rows and
/// between its columns, and the result with the step between its rows.
fn product(
    [rows, inner, columns]: [usize; 3],
    scale: f32,
    (left, left_steps): (&[f32], [usize; 2]),
    (right, right_steps): (&[f32], [usize; 2]),
    (result, result_step): (&mut [f32], usize),
) {
    let last = |[rows, columns]: [usize; 2], [down, across]: [usize; 2]| {
        (rows - 1) * down + (columns - 1) * across
    };
    assert!(last([rows, inner], left_steps) < left.len());
    assert!(last([inner, columns], right_steps) < right.len());
    assert!(columns <= result_step && last([rows, columns], [result_step, 1]) < result.len());
    // SAFETY: The checks above keep every element inside its slice, and rows of the
    // result do not overlap.
    #[expect(unsafe_code, reason = "the library takes pointers")]
    unsafe {
        matrixmultiply::sgemm(
            rows,
            inner,
            columns,
            scale,
            left.as_ptr(),
            left_steps[0].cast_signed(),
            left_steps[1].cast_signed(),
            right.as_ptr(),
            right_steps[0].cast_signed(),
            right_steps[1].cast_signed(),
            0.0,
            result.as_mut_ptr(),
            result_step.cast_signed(),
            1,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: Shape = Shape {
        width: 32,
        layers: 2,
        heads: 2,
        hidden: 64,
        dynamics: 0,
    };

    #[test]
    fn a_saved_network_answers_the_same() {
        let mut rng = Rng::with_seed(2);
        let network = Network::random(SMALL, &mut rng);
        let inputs: Vec<f32> = (0..TOKENS * INPUTS).map(|_| rng.f32()).collect();
        let loaded = Network::decode(&network.encode()).unwrap();
        assert_eq!(loaded.shape(), SMALL);
        assert_eq!(loaded.search_weights(), None);
        assert_eq!(network.forward(&inputs), loaded.forward(&inputs));
        let with_search = network.with_search_weights(SearchWeights::default());
        let loaded_search = Network::decode(&with_search.encode()).unwrap();
        assert_eq!(
            loaded_search.search_weights(),
            Some(&SearchWeights::default())
        );
        Network::decode(&network.encode()[..100]).unwrap_err();
    }

    #[test]
    fn batched_and_large_grid_forward_match_single_board() {
        let mut rng = Rng::with_seed(9);
        let network = Network::random(SMALL, &mut rng);
        let b0: Vec<f32> = (0..TOKENS * INPUTS).map(|_| rng.f32()).collect();
        let b1: Vec<f32> = (0..TOKENS * INPUTS).map(|_| rng.f32()).collect();
        let mut both = b0.clone();
        both.extend_from_slice(&b1);
        let batched = Evaluator::forward_batch(&network, &both, 2);
        let single0 = network.forward(&b0);
        let single1 = network.forward(&b1);
        for (a, b) in batched[..TOKENS * OUTPUTS].iter().zip(&single0) {
            assert!((a - b).abs() < 1e-4);
        }
        for (a, b) in batched[TOKENS * OUTPUTS..].iter().zip(&single1) {
            assert!((a - b).abs() < 1e-4);
        }

        // Dynamic 32x32 (11x11 tokens) and 50x50 (17x17 tokens) grids run cleanly.
        for side in [11, 17] {
            let big: Vec<f32> = (0..side * side * INPUTS).map(|_| rng.f32()).collect();
            let out = network.forward_grid(&big, side, side);
            assert_eq!(out.len(), side * side * OUTPUTS);
            assert!(out.iter().all(|v| v.is_finite()));
        }
    }
}
