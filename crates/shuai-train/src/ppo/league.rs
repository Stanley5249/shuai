//! The rivals of a run.

use std::error::Error;
use std::fs;
use std::path::Path;

use fastrand::Rng;
use shuai_net::Network;

use super::SAVE;

/// The snapshots of a run that its policy keeps playing, so that it does not forget how to beat
/// what it beat before.
pub(super) struct League {
    pub(super) past: Vec<(usize, Vec<f32>)>,
    /// Frozen networks of a folder, which may play in other ways than this run.
    guests: Vec<(String, Vec<f32>)>,
    /// The round of the snapshot that plays, or the name of the guest.
    pub(super) now: serde_json::Value,
    /// Currently loaded rival weights on device, persisted in checkpoints for bit-exact resume.
    pub(super) current_weights: Option<Vec<f32>>,
}

impl League {
    /// Rounds that a snapshot plays before another one takes its seats.
    pub(super) const ROUNDS: usize = 10;

    /// Reads the snapshots up to `round` and the guests in a folder.
    pub(super) fn open(
        folder: &Path,
        round: usize,
        first: &Network,
        guest_folder: Option<&Path>,
    ) -> Result<Self, Box<dyn Error>> {
        let mut past = vec![(0, first.weights().to_vec())];
        for number in (5 * SAVE..=round).step_by(5 * SAVE) {
            if let Ok(file) = fs::read(folder.join(format!("round-{number:05}.safetensors"))) {
                let net = Network::decode(&file)?;
                if net.schema() != first.schema() {
                    return Err(
                        format!("snapshot round {number} has incompatible obs schema").into(),
                    );
                }
                past.push((number, net.weights().to_vec()));
            }
        }
        let mut guests = Vec::new();
        if let Some(folder) = guest_folder {
            let mut paths = (fs::read_dir(folder)?)
                .map(|file| file.map(|file| file.path()))
                .collect::<Result<Vec<_>, _>>()?;
            paths.sort();
            for path in paths {
                if path.extension().is_some_and(|ext| ext == "json") {
                    continue;
                }
                let mut guest = Network::decode(&fs::read(&path)?)?;
                if guest.schema() != first.schema() {
                    return Err(format!("{} has incompatible obs schema", path.display()).into());
                }
                if guest.shape().dynamics == 0 {
                    // It only plays, so its dynamics do not matter.
                    guest = guest.with_dynamics(first.shape().dynamics, &mut Rng::with_seed(0));
                }
                if guest.shape() != first.shape() {
                    return Err(format!("{} has another shape", path.display()).into());
                }
                let name = path.file_stem().unwrap_or_default().to_string_lossy();
                guests.push((name.into_owned(), guest.weights().to_vec()));
            }
        }
        Ok(Self {
            past,
            guests,
            now: 0.into(),
            current_weights: None,
        })
    }

    /// Takes a guest a third of the time, and otherwise any snapshot or a late one with equal
    /// chance.
    pub(super) fn pick(&mut self, rng: &mut Rng) -> &[f32] {
        if !self.guests.is_empty() && rng.usize(..3) == 0 {
            let (name, weights) = &self.guests[rng.usize(..self.guests.len())];
            self.now = name.as_str().into();
            return weights;
        }
        let count = self.past.len();
        let least = if rng.bool() { 0 } else { count * 3 / 4 };
        let (round, weights) = &self.past[rng.usize(least..count)];
        self.now = (*round).into();
        weights
    }
}
