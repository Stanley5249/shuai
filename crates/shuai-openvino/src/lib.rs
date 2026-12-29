//! Runs the Shuai network with [OpenVINO] on Intel graphics and on processors.
//!
//! The library loads when the first evaluator starts, so this crate builds without it. `pixi
//! install` puts it in the default environment of the project, where this crate looks first.
//!
//! [OpenVINO]: https://docs.openvino.ai/2026/index.html

mod ir;

use std::env::consts::{DLL_PREFIX, DLL_SUFFIX};
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};

use openvino::{
    Core, DeviceType, ElementType, InferRequest, InferenceError, Model, PropertyKey, RwPropertyKey,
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
    /// The processor. `games` threads can ask at the same time, and share `threads` cores.
    Cpu { threads: usize, games: usize },
    /// The first Intel GPU.
    Gpu,
}

impl Device {
    fn name(self) -> &'static str {
        match self {
            Self::Cpu { .. } => "CPU",
            Self::Gpu => "GPU",
        }
    }
}

/// Why OpenVINO cannot run the network.
#[derive(Debug, Error)]
pub enum OpenVinoError {
    /// The library is not installed, or the system does not find it.
    #[error("OpenVINO is not installed. Run `pixi install` in the project")]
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
    core: Mutex<Core>,
    /// One for each of [`BATCHES`].
    pools: [Pool; BATCHES.len()],
    device: Device,
    fallback: Arc<Network>,
}

/// The network for one number of boards, and the requests that no thread uses.
struct Pool {
    graph: Model,
    /// The free requests, and how many exist.
    requests: Mutex<(Vec<InferRequest>, usize)>,
    returned: Condvar,
}

impl Pool {
    /// Runs `job` with a request of its own. Without a free one it makes another, up to `most`.
    fn with<T>(
        &self,
        most: usize,
        make: impl FnOnce(&Model) -> Result<InferRequest, InferenceError>,
        job: impl FnOnce(&mut InferRequest) -> Result<T, InferenceError>,
    ) -> Result<T, InferenceError> {
        let mut requests = (self.returned)
            .wait_while(self.requests.lock().expect(NO_PANIC), |(free, count)| {
                free.is_empty() && *count == most
            })
            .expect(NO_PANIC);
        let free = requests.0.pop();
        requests.1 += usize::from(free.is_none());
        drop(requests);
        let mut request = match free {
            Some(request) => request,
            None => make(&self.graph)?,
        };
        let result = job(&mut request);
        self.requests.lock().expect(NO_PANIC).0.push(request);
        self.returned.notify_one();
        result
    }
}

const NO_PANIC: &str = "nothing panics while it holds the requests";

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
        // Without the environment of the project, the next call looks in the system.
        let _ = openvino_sys::library::load_from(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../.pixi/envs/default")
                .join(if cfg!(windows) { "Library/bin" } else { "lib" })
                .join(format!("{DLL_PREFIX}openvino_c{DLL_SUFFIX}")),
        );
        let mut core = Core::new().map_err(|error| match error {
            SetupError::Inference(error) => OpenVinoError::Call(error),
            missing @ SetupError::Loading(_) => OpenVinoError::Missing(missing),
        })?;
        let name = device.name();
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
        match device {
            Device::Cpu { threads, games } => {
                let threads = (threads / games.max(1)).max(1);
                for (key, value) in [
                    (RwPropertyKey::NumStreams, "1".to_owned()),
                    (RwPropertyKey::InferenceNumThreads, threads.to_string()),
                    // Several programs would otherwise crowd on the same cores.
                    (RwPropertyKey::HintEnableCpuPinning, "NO".to_owned()),
                ] {
                    core.set_property(&target(), &key, &value)?;
                }
            }
            Device::Gpu => {
                core.set_property(&target(), &RwPropertyKey::HintPerformanceMode, "LATENCY")?;
                core.set_property(&target(), &RwPropertyKey::HintInferencePrecision, "f16")?;
            }
        }
        let mut pools = Vec::with_capacity(BATCHES.len());
        for boards in BATCHES {
            let model = ir::write(&network, boards);
            let size = i64::try_from(model.numbers.len()).expect("a network is small");
            let mut numbers = Tensor::new(ElementType::U8, &Shape::new(&[size])?)?;
            numbers.get_raw_data_mut()?.copy_from_slice(&model.numbers);
            let graph = core.read_model_from_buffer(model.graph.as_bytes(), Some(&numbers))?;
            let first = compile(&mut core, &graph, device)?;
            pools.push(Pool {
                graph,
                requests: Mutex::new((vec![first], 1)),
                returned: Condvar::new(),
            });
        }
        let full_name = core.get_property(&target(), &PropertyKey::DeviceFullName)?;
        tracing::info!(device = full_name, "OpenVINO is ready");
        Ok(Self {
            core: Mutex::new(core),
            pools: (pools.try_into().ok()).expect("each batch has a pool"),
            device,
            fallback: network,
        })
    }

    fn infer(&self, inputs: &[f32], outputs: &mut Vec<f32>) -> Result<(), InferenceError> {
        let most = match self.device {
            Device::Cpu { games, .. } => games.max(1),
            Device::Gpu => 1,
        };
        let make =
            |graph: &Model| compile(&mut self.core.lock().expect(NO_PANIC), graph, self.device);
        let mut rest = inputs;
        while !rest.is_empty() {
            let index = batch(rest.len() / BOARD);
            let (now, later) = rest.split_at(rest.len().min(BATCHES[index] * BOARD));
            rest = later;
            self.pools[index].with(most, make, |request| {
                let mut tensor = request.get_input_tensor()?;
                let slots = tensor.get_data_mut::<f32>()?;
                slots[..now.len()].copy_from_slice(now);
                slots[now.len()..].fill(0.0);
                request.infer()?;
                let answers = request.get_output_tensor()?;
                let answers = answers.get_data::<f32>()?;
                outputs.extend_from_slice(&answers[..now.len() / BOARD * ANSWER]);
                Ok(())
            })?;
        }
        Ok(())
    }
}

/// Requests of one compiled network would wait for each other, so each gets its own.
fn compile(core: &mut Core, graph: &Model, device: Device) -> Result<InferRequest, InferenceError> {
    core.compile_model(graph, device.name().into())?
        .create_infer_request()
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
        for (device, limit) in [
            (
                Device::Cpu {
                    threads: 2,
                    games: 2,
                },
                1e-4,
            ),
            (Device::Gpu, 1e-2),
        ] {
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
