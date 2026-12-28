use rayon::prelude::*;
use shuai_net::Shape;

const MOMENTUM: f32 = 0.9;
const VARIANCE_MOMENTUM: f32 = 0.999;
const EPSILON: f32 = 1e-6;
const DECAY: f32 = 0.01;
/// The weights that one task updates.
const CHUNK: usize = 1 << 16;

/// `AdamW` with a moving average of the weights, which plays better than the last ones.
pub struct Optimizer {
    pub weights: Vec<f32>,
    pub average: Vec<f32>,
    first: Vec<f32>,
    second: Vec<f32>,
    steps: i32,
    /// How much of the average stays after a step.
    keep: f32,
}

impl Optimizer {
    pub fn new(shape: Shape, weights: Vec<f32>, keep: f32) -> Self {
        assert_eq!(weights.len(), shape.size());
        Self {
            average: weights.clone(),
            first: vec![0.0; weights.len()],
            second: vec![0.0; weights.len()],
            weights,
            steps: 0,
            keep,
        }
    }

    /// Takes one step and returns the norm of the gradient before it was cut to `most`.
    pub fn step(&mut self, gradient: &[f32], rate: f32, most: f32) -> f32 {
        let square: f64 = (gradient.par_chunks(CHUNK))
            .map(|chunk| {
                chunk
                    .iter()
                    .map(|&g| f64::from(g) * f64::from(g))
                    .sum::<f64>()
            })
            .sum();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a norm needs no more digits"
        )]
        let norm = square.sqrt() as f32;
        if !norm.is_finite() {
            return norm;
        }
        let cut = (most / norm.max(1e-12)).min(1.0);
        self.steps += 1;
        let first_scale = 1.0 / (1.0 - MOMENTUM.powi(self.steps));
        let second_scale = 1.0 / (1.0 - VARIANCE_MOMENTUM.powi(self.steps));
        // The average starts from the first weights, so it follows them faster at first.
        let keep = self
            .keep
            .min(self.steps as f32 / (self.steps as f32 + 10.0));
        (
            self.weights.par_chunks_mut(CHUNK),
            self.average.par_chunks_mut(CHUNK),
            self.first.par_chunks_mut(CHUNK),
            self.second.par_chunks_mut(CHUNK),
            gradient.par_chunks(CHUNK),
        )
            .into_par_iter()
            .for_each(|(weights, average, first, second, gradient)| {
                for i in 0..weights.len() {
                    let g = gradient[i] * cut;
                    first[i] += (1.0 - MOMENTUM) * (g - first[i]);
                    second[i] += (1.0 - VARIANCE_MOMENTUM) * (g * g - second[i]);
                    let size = (second[i] * second_scale).sqrt() + EPSILON;
                    let step = first[i] * first_scale / size + DECAY * weights[i];
                    weights[i] -= rate * step;
                    average[i] += (1.0 - keep) * (weights[i] - average[i]);
                }
            });
        norm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_find_the_least_square() {
        let shape = Shape {
            width: 32,
            layers: 0,
            heads: 1,
            hidden: 32,
            dynamics: 0,
            spatial: false,
        };
        let mut optimizer = Optimizer::new(shape, vec![1.0; shape.size()], 0.9);
        for _ in 0..500 {
            let gradient: Vec<f32> = optimizer.weights.iter().map(|w| w - 0.25).collect();
            optimizer.step(&gradient, 0.01, 1e9);
        }
        assert!(optimizer.weights.iter().all(|w| (w - 0.25).abs() < 0.02));
        assert!(optimizer.average.iter().all(|w| (w - 0.25).abs() < 0.02));
    }
}
