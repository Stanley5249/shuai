//! Where networks run.

#[cfg(all(feature = "tt", target_os = "linux"))]
mod tt;

use std::path::PathBuf;
use std::sync::Arc;

use miette::Result;
#[cfg(feature = "openvino")]
use miette::{IntoDiagnostic, WrapErr};
use shuai_net::{CpuEvaluator, Evaluator, ForkPool, Network};
#[cfg(feature = "openvino")]
use shuai_openvino::OpenVinoEvaluator;

/// The hardware for the forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Device {
    /// The processor, without other software. This is the reference.
    Cpu,
    /// An Intel GPU and the processor through OpenVINO. They share the games of a search.
    #[cfg(feature = "openvino")]
    Openvino,
    /// The processor through OpenVINO.
    #[cfg(feature = "openvino")]
    OpenvinoCpu,
    /// An Intel GPU through OpenVINO.
    #[cfg(feature = "openvino")]
    OpenvinoGpu,
    /// One Tenstorrent Wormhole chip.
    #[cfg(all(feature = "tt", target_os = "linux"))]
    Tt,
}

impl Device {
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            #[cfg(feature = "openvino")]
            Self::Openvino => "openvino",
            #[cfg(feature = "openvino")]
            Self::OpenvinoCpu => "openvino-cpu",
            #[cfg(feature = "openvino")]
            Self::OpenvinoGpu => "openvino-gpu",
            #[cfg(all(feature = "tt", target_os = "linux"))]
            Self::Tt => "tt",
        }
    }

    /// Tells whether `shuai-train` searches on this device, because it owns the card.
    pub fn searches_elsewhere(self) -> bool {
        match self {
            #[cfg(all(feature = "tt", target_os = "linux"))]
            Self::Tt => true,
            _ => false,
        }
    }

    /// Tells whether the processor computes forward passes.
    pub fn is_processor(self) -> bool {
        match self {
            Self::Cpu => true,
            #[cfg(feature = "openvino")]
            Self::Openvino | Self::OpenvinoCpu => true,
            #[cfg(any(feature = "openvino", all(feature = "tt", target_os = "linux")))]
            _ => false,
        }
    }
}

/// What a bot may use of this computer.
#[derive(Debug, Clone, Copy, clap::Args)]
pub struct ComputeArgs {
    /// Where the networks run.
    #[arg(long, value_enum)]
    pub device: Option<Device>,
    /// How many threads of the processor the networks and short games share. All by default.
    #[arg(long)]
    pub cpu_threads: Option<std::num::NonZeroUsize>,
}

impl ComputeArgs {
    /// Fills in what the command line left out.
    pub fn or(self, device: Device) -> Compute {
        let threads = (self.cpu_threads).or_else(|| std::thread::available_parallelism().ok());
        Compute {
            device: self.device.unwrap_or(device),
            threads: threads.map_or(1, std::num::NonZero::get),
        }
    }
}

/// The threads that more helpers no longer speed up, for either half of the work of a search.
const MOST_THREADS: usize = 8;

/// The hardware that one command uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Compute {
    pub device: Device,
    pub threads: usize,
}

impl Compute {
    /// Returns the threads that simulate the short games of a search.
    pub fn simulators(self) -> usize {
        let free = if self.device.is_processor() {
            self.threads - self.threads.div_ceil(2)
        } else {
            self.threads
        };
        free.clamp(1, MOST_THREADS)
    }

    /// Loads networks for `games` at the same time, and returns the evaluators of each.
    /// The first one is the fastest for a single board.
    #[cfg_attr(
        not(any(feature = "openvino", all(feature = "tt", target_os = "linux"))),
        expect(
            clippy::unnecessary_wraps,
            reason = "only other devices can be missing"
        )
    )]
    pub fn open(
        self,
        models: &[(PathBuf, Arc<Network>)],
        games: usize,
    ) -> Result<Vec<Vec<Arc<dyn Evaluator>>>> {
        if models.is_empty() {
            return Ok(Vec::new());
        }
        match self.device {
            Device::Cpu => {
                // With as many games as threads, a forward pass has no helpers to gain from.
                let pool = (self.threads > games).then(|| ForkPool::start(self.threads, games));
                Ok((models.iter())
                    .map(|(_, network)| -> Vec<Arc<dyn Evaluator>> {
                        let evaluator = CpuEvaluator::new(Arc::clone(network), pool.clone());
                        vec![Arc::new(evaluator)]
                    })
                    .collect())
            }
            #[cfg(feature = "openvino")]
            Device::Openvino | Device::OpenvinoCpu | Device::OpenvinoGpu => {
                let threads = self.threads.div_ceil(2).min(MOST_THREADS);
                let processor = shuai_openvino::Device::Cpu { threads };
                match self.device {
                    Device::Openvino => openvino(models, &[processor, shuai_openvino::Device::Gpu]),
                    Device::OpenvinoCpu => openvino(models, &[processor]),
                    _ => openvino(models, &[shuai_openvino::Device::Gpu]),
                }
            }
            #[cfg(all(feature = "tt", target_os = "linux"))]
            Device::Tt => {
                let evaluators = tt::open(models, games)?;
                Ok(evaluators.into_iter().map(|one| vec![one]).collect())
            }
        }
    }
}

#[cfg(feature = "openvino")]
fn openvino(
    models: &[(PathBuf, Arc<Network>)],
    devices: &[shuai_openvino::Device],
) -> Result<Vec<Vec<Arc<dyn Evaluator>>>> {
    let open = |network: &Arc<Network>, device| -> Result<Arc<dyn Evaluator>> {
        let evaluator = OpenVinoEvaluator::new(Arc::clone(network), device).into_diagnostic()?;
        Ok(Arc::new(evaluator))
    };
    (models.iter())
        .map(|(path, network)| {
            (devices.iter())
                .map(|&device| open(network, device))
                .collect::<Result<_>>()
                .wrap_err_with(|| format!("cannot run {}", path.display()))
        })
        .collect()
}
