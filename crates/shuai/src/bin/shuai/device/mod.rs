//! Where networks run.

mod tt;

use std::path::PathBuf;
use std::sync::Arc;

use miette::Result;
use shuai_net::{CpuEvaluator, Evaluator, ForkPool, Network};

/// The hardware for the forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Device {
    /// The processor.
    Cpu,
    /// One Tenstorrent Wormhole chip.
    Tt,
}

impl Device {
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Tt => "tt",
        }
    }
}

/// Loads networks for `games` at the same time, and returns an evaluator for each.
pub fn open(
    device: Device,
    models: &[(PathBuf, Arc<Network>)],
    games: usize,
) -> Result<Vec<Arc<dyn Evaluator>>> {
    if models.is_empty() {
        return Ok(Vec::new());
    }
    match device {
        Device::Cpu => {
            let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
            // With as many games as threads, a forward pass has no helpers to gain from.
            let pool = (threads > games).then(|| ForkPool::start(threads, games));
            Ok((models.iter())
                .map(|(_, network)| -> Arc<dyn Evaluator> {
                    Arc::new(CpuEvaluator::new(Arc::clone(network), pool.clone()))
                })
                .collect())
        }
        Device::Tt => tt::open(models, games),
    }
}
