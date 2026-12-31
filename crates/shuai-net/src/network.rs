use std::ops::Range;

use fastrand::Rng;
use thiserror::Error;

use crate::{FORESIGHT, INPUTS, OUTPUTS, ObservationSchema, TOKENS};

mod reference;
#[cfg(test)]
mod tests;
mod weights;

/// A file that does not hold a network.
#[derive(Debug, Error)]
pub enum NetworkError {
    /// The bytes are not a safetensors file.
    #[error("the file is not in the safetensors format")]
    Format(#[from] safetensors::SafeTensorError),
    /// The header does not give the network's shape.
    #[error("the file does not say how large its network is")]
    Shape,
    /// The checkpoint metadata declares an incompatible format, input width, or observation schema.
    #[error("incompatible checkpoint: {0}")]
    Incompatible(String),
    /// A tensor has another size than the shape asks for.
    #[error("tensor {0} has the wrong size or type")]
    Tensor(String),
    /// Training diverged. Such a network still picks legal moves, so it would lose unnoticed.
    #[error("tensor {0} has weights that are not finite")]
    Diverged(String),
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
    /// Enables `GeoViT`: removes absolute `place` embeddings and applies 2D 5-point
    /// orthogonal spatial-shift mixing (`[self, self, N, S, W, E]`) inside every FFN.
    pub spatial: bool,
}

impl Shape {
    /// Returns the name, rows and columns of each matrix, in the order of the weights.
    #[must_use]
    pub fn matrices(self) -> Vec<(String, usize, usize)> {
        let Self { width, hidden, .. } = self;
        let mut matrices = vec![("embed".to_owned(), INPUTS, width)];
        if !self.spatial {
            matrices.push(("place".to_owned(), TOKENS, width));
        }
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

/// Where a network runs.
///
/// [`Network`] is the slow reference for tests. A host supplies a fast one.
pub trait Evaluator: Send + Sync + std::fmt::Debug {
    /// Runs a forward pass on `count` boards of [`TOKENS`] times [`INPUTS`] numbers.
    fn forward_batch(&self, inputs: &[f32], count: usize) -> Vec<f32>;
}

impl Evaluator for Network {
    fn forward_batch(&self, inputs: &[f32], count: usize) -> Vec<f32> {
        self.answers(&self.represent(inputs, count))
    }
}

/// The weights of a transformer that reads a board of tokens.
///
/// Each layer adds attention, then a feed-forward part, to its normalized input. Its
/// matrices have no biases, and the norms have no weights.
#[derive(Debug, Clone)]
pub struct Network {
    shape: Shape,
    schema: ObservationSchema,
    weights: Vec<f32>,
    /// Where each matrix is in the weights.
    ranges: Vec<Range<usize>>,
}

impl Network {
    /// Uses weights in the order of [`Shape::matrices`], targeting the current observation schema.
    ///
    /// # Panics
    /// Panics if the weight count or shape invariants do not fit.
    #[must_use]
    pub fn new(shape: Shape, weights: Vec<f32>) -> Self {
        assert!(
            shape.width > 0
                && shape.heads > 0
                && shape.width.is_multiple_of(shape.heads)
                && shape.hidden > 0
                && (!shape.spatial || shape.hidden.is_multiple_of(6)),
            "invalid network shape {shape:?}"
        );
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
            schema: ObservationSchema::default(),
            weights,
            ranges,
        }
    }

    /// Sets the [`ObservationSchema`] metadata carried by this network.
    #[must_use]
    pub const fn with_schema(mut self, schema: ObservationSchema) -> Self {
        self.schema = schema;
        self
    }

    /// Returns the [`ObservationSchema`] this checkpoint was trained with.
    #[must_use]
    pub const fn schema(&self) -> ObservationSchema {
        self.schema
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
        .with_schema(self.schema)
    }

    /// Returns the part of the network that answers, without its dynamics.
    #[must_use]
    pub fn without_dynamics(&self) -> Self {
        let shape = Shape {
            dynamics: 0,
            ..self.shape
        };
        Self::new(shape, self.weights[..shape.size()].to_vec()).with_schema(self.schema)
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
}
