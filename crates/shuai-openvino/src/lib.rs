//! Runs the Shuai network with [OpenVINO] on Intel graphics and on processors.
//!
//! The library loads when the first evaluator starts, so this crate builds without it. The
//! default environment of the project's `pyproject.toml` has it.
//!
//! [OpenVINO]: https://docs.openvino.ai/2026/index.html

mod ir;

use std::fmt;
use std::sync::{Arc, Mutex};

use openvino::{
    Core, DeviceType, ElementType, InferRequest, InferenceError, PropertyKey, RwPropertyKey,
    SetupError, Shape, Tensor,
};
use shuai_net::{Evaluator, INPUTS, Network, OUTPUTS, PATCH, SIDE, TOKENS};
use thiserror::Error;

/// The numbers that describe a board to the network.
const BOARD: usize = TOKENS * INPUTS;
/// The numbers of an answer for one board.
const ANSWER: usize = TOKENS * OUTPUTS;
/// The batches to compile. A request for other numbers of boards combines them, and fills the
/// last one with empty boards.
const BATCHES: [usize; 5] = [128, 64, 32, 8, 1];

/// Where OpenVINO runs the network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// The processor, with this many threads.
    Cpu { threads: usize },
    /// The first Intel GPU.
    Gpu,
}

/// Why OpenVINO cannot run the network.
#[derive(Debug, Error)]
pub enum OpenVinoError {
    /// The library is not installed, or the system does not find it.
    #[error(
        "OpenVINO is not on the library path. Start the program with `pixi run` in the project"
    )]
    Missing(#[source] SetupError),
    /// The library has no plugin or driver for the device.
    #[error("OpenVINO finds no {wanted} here, only {found}")]
    Device { wanted: &'static str, found: String },
    /// A call failed.
    #[error("OpenVINO failed: {0}")]
    Call(#[from] InferenceError),
}

/// Runs a [`Network`] with OpenVINO, equal to the reference up to rounding.
///
/// Larger maps than 24x24 run on the reference instead.
pub struct OpenVinoEvaluator {
    /// A request for each of [`BATCHES`]. The device computes one at a time anyway.
    requests: Mutex<Vec<InferRequest>>,
    device: Device,
    fallback: Arc<Network>,
}

impl fmt::Debug for OpenVinoEvaluator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenVinoEvaluator")
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

impl OpenVinoEvaluator {
    /// Compiles the network, which takes about a second.
    ///
    /// # Errors
    /// Returns an error if the library, the device or its driver is missing.
    ///
    /// # Panics
    /// Panics if the network has more weights than a tensor can hold.
    pub fn new(network: Arc<Network>, device: Device) -> Result<Self, OpenVinoError> {
        // Loads the library, which every other call needs.
        let mut core = Core::new().map_err(|error| match error {
            SetupError::Inference(error) => OpenVinoError::Call(error),
            missing @ SetupError::Loading(_) => OpenVinoError::Missing(missing),
        })?;
        let name = match device {
            Device::Cpu { .. } => "CPU",
            Device::Gpu => "GPU",
        };
        let found: Vec<String> = (core.available_devices()?.iter())
            .map(ToString::to_string)
            .collect();
        // Several GPUs are `GPU.0`, `GPU.1` and so on.
        if !found.iter().any(|found| found.starts_with(name)) {
            return Err(OpenVinoError::Device {
                wanted: name,
                found: found.join(", "),
            });
        }
        let target = || DeviceType::from(name);
        core.set_property(&target(), &RwPropertyKey::HintPerformanceMode, "LATENCY")?;
        match device {
            Device::Cpu { threads } => {
                core.set_property(
                    &target(),
                    &RwPropertyKey::InferenceNumThreads,
                    &threads.max(1).to_string(),
                )?;
            }
            Device::Gpu => {
                core.set_property(&target(), &RwPropertyKey::HintInferencePrecision, "f16")?;
            }
        }
        let requests = (BATCHES.iter())
            .map(|&boards| {
                let model = ir::write(&network, boards);
                let size = i64::try_from(model.numbers.len()).expect("a network is small");
                let mut numbers = Tensor::new(ElementType::U8, &Shape::new(&[size])?)?;
                numbers.get_raw_data_mut()?.copy_from_slice(&model.numbers);
                let model = core.read_model_from_buffer(model.graph.as_bytes(), Some(&numbers))?;
                core.compile_model(&model, target())?.create_infer_request()
            })
            .collect::<Result<_, InferenceError>>()?;
        let full_name = core.get_property(&target(), &PropertyKey::DeviceFullName)?;
        tracing::info!(device = full_name, "OpenVINO is ready");
        Ok(Self {
            requests: Mutex::new(requests),
            device,
            fallback: network,
        })
    }

    fn infer(&self, inputs: &[f32], outputs: &mut Vec<f32>) -> Result<(), InferenceError> {
        let mut requests = self.requests.lock().expect("no call panics");
        let mut rest = inputs;
        while !rest.is_empty() {
            let count = rest.len() / BOARD;
            let index = batch(count);
            let (now, later) = rest.split_at(rest.len().min(BATCHES[index] * BOARD));
            rest = later;
            let request = &mut requests[index];
            let mut tensor = request.get_input_tensor()?;
            let slots = tensor.get_data_mut::<f32>()?;
            slots[..now.len()].copy_from_slice(now);
            slots[now.len()..].fill(0.0);
            request.infer()?;
            let answers = request.get_output_tensor()?;
            outputs.extend_from_slice(&answers.get_data::<f32>()?[..now.len() / BOARD * ANSWER]);
        }
        Ok(())
    }
}

/// Returns the largest batch that `count` boards fill to three quarters, or else the smallest.
fn batch(count: usize) -> usize {
    (BATCHES.iter().position(|&size| 4 * count >= 3 * size)).expect("one board fills a batch")
}

impl Evaluator for OpenVinoEvaluator {
    fn forward(&self, inputs: &[f32]) -> Vec<f32> {
        self.forward_batch(inputs, 1)
    }

    fn forward_batch(&self, inputs: &[f32], count: usize) -> Vec<f32> {
        assert_eq!(inputs.len(), count * BOARD);
        let mut outputs = Vec::with_capacity(count * ANSWER);
        self.infer(inputs, &mut outputs)
            .expect("a compiled network answers until its driver fails");
        outputs
    }

    fn forward_grid_batch(
        &self,
        inputs: &[f32],
        count: usize,
        token_rows: usize,
        token_cols: usize,
    ) -> Vec<f32> {
        if [token_rows, token_cols] == [SIDE / PATCH; 2] {
            return self.forward_batch(inputs, count);
        }
        (self.fallback).forward_grid_batch(inputs, count, token_rows, token_cols)
    }
}

#[cfg(test)]
mod tests {
    use fastrand::Rng;
    use shuai_net::Shape as NetworkShape;

    use super::*;

    #[test]
    fn batches_waste_at_most_a_quarter() {
        let sizes = |mut count: usize| {
            let mut sizes = Vec::new();
            while count > 0 {
                let size = BATCHES[batch(count)];
                sizes.push(size);
                count = count.saturating_sub(size);
            }
            sizes
        };
        assert_eq!(sizes(1), [1]);
        assert_eq!(sizes(62), [64]);
        assert_eq!(sizes(130), [128, 1, 1]);
        assert_eq!(sizes(300), [128, 128, 32, 8, 1, 1, 1, 1]);
    }

    /// The runtime is not on every computer. `pixi run` finds it.
    #[test]
    #[ignore = "needs the OpenVINO runtime"]
    fn every_device_answers_like_the_reference() {
        let mut rng = Rng::with_seed(3);
        let shape = NetworkShape {
            width: 64,
            layers: 2,
            heads: 2,
            hidden: 96,
            dynamics: 1,
            spatial: false,
        };
        let network = Arc::new(Network::random(shape, &mut rng));
        let count = 43;
        let inputs: Vec<f32> = (0..count * BOARD)
            .map(|_| f32::from(u8::from(rng.f32() < 0.05)))
            .collect();
        let expected = network.forward_batch(&inputs, count);
        let mut tested = 0;
        for (device, limit) in [(Device::Cpu { threads: 2 }, 1e-4), (Device::Gpu, 1e-2)] {
            let evaluator = match OpenVinoEvaluator::new(Arc::clone(&network), device) {
                Err(OpenVinoError::Device { .. }) if device == Device::Gpu => continue,
                evaluator => evaluator.unwrap(),
            };
            let answers = evaluator.forward_batch(&inputs, count);
            let square = |numbers: &mut dyn Iterator<Item = f32>| -> f32 {
                numbers.map(|number| number * number).sum()
            };
            let error = square(&mut answers.iter().zip(&expected).map(|(a, b)| a - b));
            let error = (error / square(&mut expected.iter().copied())).sqrt();
            assert!(error < limit, "{device:?} is off by {error}");
            tested += 1;
        }
        assert!(tested > 0);
    }
}
