//! Where networks run.

use std::path::PathBuf;
use std::sync::Arc;

use clap::ValueEnum;
use miette::{IntoDiagnostic, Result, WrapErr, miette};
use shuai_net::{Evaluator, Network};
use shuai_openvino::OpenVinoEvaluator;

/// The hardware for the forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Device {
    /// An Intel GPU and the processor. They share the games of a rollout.
    Openvino,
    /// The processor. This is the reference.
    OpenvinoCpu,
    /// An Intel GPU.
    OpenvinoGpu,
    /// A Tenstorrent Wormhole card, for `rollout` on Linux.
    Tt,
}

impl Device {
    /// Every computer has a processor, and it answers the same each time.
    pub const DEFAULT: Self = Self::OpenvinoCpu;

    pub fn name(self) -> &'static str {
        match self {
            Self::Openvino => "openvino",
            Self::OpenvinoCpu => "openvino-cpu",
            Self::OpenvinoGpu => "openvino-gpu",
            Self::Tt => "tt",
        }
    }

    /// Reads the name of a device from the settings.
    pub fn parse(name: &str) -> Result<Self> {
        <Self as ValueEnum>::from_str(name, false).map_err(|_| {
            let known: Vec<_> = (Self::value_variants().iter())
                .map(|device| device.name())
                .collect();
            miette!("`{name}` is not one of {}", known.join(", "))
        })
    }

    /// Tells whether `shuai-train` runs the network, because it owns the card.
    pub fn needs_trainer(self) -> bool {
        self == Self::Tt
    }

    /// Tells whether the processor computes forward passes.
    pub fn is_processor(self) -> bool {
        matches!(self, Self::Openvino | Self::OpenvinoCpu)
    }
}

/// What a bot may use of this computer.
#[derive(Debug, Clone, Copy, clap::Args)]
pub struct ComputeArgs {
    /// Where the networks run.
    #[arg(long, value_enum, global = true)]
    pub device: Option<Device>,
    /// How many threads of the processor the networks and short games share. All by default.
    #[arg(long, global = true)]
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

/// The threads that more helpers no longer speed up, for either half of the work of a rollout.
const MOST_THREADS: usize = 8;

/// The hardware that one command uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Compute {
    pub device: Device,
    pub threads: usize,
}

impl Compute {
    /// Returns the threads that simulate the short games of a rollout.
    pub fn simulators(self) -> usize {
        let free = if self.device.is_processor() {
            self.threads - self.threads.div_ceil(2)
        } else {
            self.threads
        };
        free.clamp(1, MOST_THREADS)
    }

    /// Loads networks for `games` at the same time, and returns the evaluators of each.
    /// The first one is the fastest for a single board. A bot that `rolls_out` leaves half of the
    /// processor to its short games.
    pub fn open(
        self,
        models: &[(PathBuf, Arc<Network>)],
        games: usize,
        rolls_out: bool,
    ) -> Result<Vec<Vec<Arc<dyn Evaluator>>>> {
        let (threads, games) = if rolls_out {
            // One thread sends the batches of all rollouts, so each batch gets all cores.
            (self.threads.div_ceil(2).min(MOST_THREADS), 1)
        } else {
            (self.threads, games)
        };
        let processor = shuai_openvino::Device::Cpu { threads, games };
        let devices: &[_] = match self.device {
            Device::Openvino => &[processor, shuai_openvino::Device::Gpu],
            Device::OpenvinoCpu => &[processor],
            Device::OpenvinoGpu => &[shuai_openvino::Device::Gpu],
            Device::Tt if models.is_empty() => &[],
            Device::Tt => return Err(miette!("`tt` only runs `rollout`. Choose another --device")),
        };
        let open = |network: &Arc<Network>, device| -> Result<Arc<dyn Evaluator>> {
            let evaluator = OpenVinoEvaluator::new(Arc::clone(network), device);
            Ok(Arc::new(evaluator.into_diagnostic()?))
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
}
