use std::collections::HashMap;
use std::ops::Range;

use fastrand::Rng;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use thiserror::Error;

use crate::{INPUTS, OUTPUTS, SEARCH_WEIGHTS, SearchWeights, TOKENS};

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
        for layer in 0..self.layers {
            matrices.extend([
                (format!("{layer}.attend"), width, 3 * width),
                (format!("{layer}.join"), width, width),
                (format!("{layer}.widen"), width, hidden),
                (format!("{layer}.narrow"), hidden, width),
            ]);
        }
        matrices.push(("answer".to_owned(), width, OUTPUTS));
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

/// Evaluates one or more encoded board inputs (`TOKENS * INPUTS` floats per board).
///
/// [`Network`] provides the default CPU implementation. Native hosts can supply an accelerator
/// backend without introducing I/O into `shuai-net`, keeping WebAssembly builds intact.
pub trait Evaluator: Send + Sync + std::fmt::Debug {
    /// Runs a forward pass on one board (`inputs.len() == TOKENS * INPUTS`).
    fn forward(&self, inputs: &[f32]) -> Vec<f32>;

    /// Runs a forward pass on `count` boards packed contiguously.
    fn forward_batch(&self, inputs: &[f32], count: usize) -> Vec<f32> {
        let board_in = TOKENS * INPUTS;
        assert_eq!(inputs.len(), count * board_in);
        let mut out = Vec::with_capacity(count * TOKENS * OUTPUTS);
        for chunk in inputs.chunks_exact(board_in) {
            out.extend_from_slice(&self.forward(chunk));
        }
        out
    }
}

impl Evaluator for Network {
    fn forward(&self, inputs: &[f32]) -> Vec<f32> {
        Self::forward(self, inputs)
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
                Some("place" | "answer") => 0.1,
                // Every layer adds to the same sum.
                Some("join" | "narrow") => 1.0 / (2.0 * shape.layers as f32).sqrt(),
                _ => 1.0,
            };
            let scale = gain * (3.0 / rows as f32).sqrt();
            weights.extend((0..rows * columns).map(|_| scale * (2.0 * rng.f32() - 1.0)));
        }
        Self::new(shape, weights)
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
        } = self.shape;
        let header = [
            ("width", width),
            ("layers", layers),
            ("heads", heads),
            ("hidden", hidden),
        ];
        let header = header.map(|(name, size)| (name.to_owned(), size.to_string()));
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

    /// Runs the network on the [`INPUTS`] numbers of each token of one board.
    ///
    /// Returns [`OUTPUTS`] numbers for each token.
    ///
    /// # Panics
    /// Panics if `inputs` has another length.
    #[must_use]
    pub fn forward(&self, inputs: &[f32]) -> Vec<f32> {
        assert_eq!(inputs.len(), TOKENS * INPUTS);
        let Shape {
            width,
            heads,
            hidden,
            ..
        } = self.shape;
        let mut matrices = self.ranges.iter().map(|range| &self.weights[range.clone()]);
        let mut next = || matrices.next().expect("the weights fit the shape");

        let mut x = multiply(inputs, next(), TOKENS);
        add(&mut x, next());
        for _ in 0..self.shape.layers {
            let mixed = multiply(&normalize(&x, width), next(), TOKENS);
            let attended = attend(&mixed, width, heads);
            add(&mut x, &multiply(&attended, next(), TOKENS));
            let mut wide = multiply(&normalize(&x, width), next(), TOKENS);
            debug_assert_eq!(wide.len(), TOKENS * hidden);
            for number in &mut wide {
                *number = number.max(0.0);
            }
            add(&mut x, &multiply(&wide, next(), TOKENS));
        }
        multiply(&normalize(&x, width), next(), TOKENS)
    }
}

/// Lets every token read every other one. `mixed` holds queries, keys and values.
#[expect(clippy::cast_precision_loss, reason = "a head is small")]
fn attend(mixed: &[f32], width: usize, heads: usize) -> Vec<f32> {
    let depth = width / heads;
    let scale = 1.0 / (depth as f32).sqrt();
    let mut attended = vec![0.0; TOKENS * width];
    let mut scores = vec![0.0; TOKENS * TOKENS];
    for head in 0..heads {
        let [queries, keys, values] = [0, 1, 2].map(|part| &mixed[part * width + head * depth..]);
        let row = 3 * width;
        product(
            [TOKENS, depth, TOKENS],
            scale,
            (queries, [row, 1]),
            (keys, [1, row]),
            (&mut scores, TOKENS),
        );
        for scores in scores.as_chunks_mut::<TOKENS>().0 {
            let most = scores.iter().copied().fold(f32::MIN, f32::max);
            let mut sum = 0.0;
            for score in &mut *scores {
                *score = (*score - most).exp();
                sum += *score;
            }
            for score in scores {
                *score /= sum;
            }
        }
        product(
            [TOKENS, TOKENS, depth],
            1.0,
            (&scores, [TOKENS, 1]),
            (values, [row, 1]),
            (&mut attended[head * depth..], width),
        );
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
}
