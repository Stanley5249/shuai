//! Starts a training run, and restores the exact inputs of its launch on a restart.

use std::error::Error;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use fastrand::Rng;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use shuai_net::{Network, Shape};
use shuai_store::{layout::Training, models, research};

use crate::networks::BASELINE;
use crate::ppo::{self, Settings};

/// What a run may choose. The aliases read the launches from before 2027, which had the names of
/// environment variables.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    /// How PPO learns.
    #[serde(alias = "SHUAI_PPO", deserialize_with = "read_settings")]
    pub ppo: Settings,
    /// The size of a network that starts from random weights.
    #[serde(with = "SavedShape")]
    pub shape: Shape,
    /// The layers that a first network without any gets to imagine with.
    pub dynamics: usize,
    /// The updates between two samples of the gradients, or 0 for none.
    pub gradient_interval: usize,
    /// A folder of frozen networks that play against the policy.
    #[serde(alias = "SHUAI_LEAGUE")]
    pub league: Option<PathBuf>,
    /// Positions from replays that games can restart from.
    #[serde(alias = "SHUAI_POSITIONS")]
    pub positions: Option<PathBuf>,
    /// Maps from replays for the starts. Without them, the generator makes maps.
    #[serde(alias = "SHUAI_TRAIN_MAPS")]
    pub maps: Option<PathBuf>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            ppo: Settings::default(),
            shape: BASELINE,
            dynamics: 0,
            gradient_interval: 64,
            league: None,
            positions: None,
            maps: None,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Shape")]
struct SavedShape {
    width: usize,
    layers: usize,
    heads: usize,
    hidden: usize,
    dynamics: usize,
    spatial: bool,
}

/// Reads all settings, or the text that changed the defaults in the launches from before 2027.
fn read_settings<'de, D: Deserializer<'de>>(source: D) -> Result<Settings, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Saved {
        Text(String),
        Settings(Settings),
    }
    match Saved::deserialize(source)? {
        Saved::Text(text) => Settings::parse(&text).map_err(serde::de::Error::custom),
        Saved::Settings(settings) => Ok(settings),
    }
}

/// The hashes of the files that [`Options`] name.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Inputs {
    #[serde(alias = "SHUAI_LEAGUE")]
    league: Option<String>,
    #[serde(alias = "SHUAI_POSITIONS")]
    positions: Option<String>,
    #[serde(alias = "SHUAI_TRAIN_MAPS")]
    maps: Option<String>,
}

impl Inputs {
    fn of(options: &Options) -> std::io::Result<Self> {
        let hash = |path: &Option<PathBuf>| path.as_deref().map(fingerprint).transpose();
        Ok(Self {
            league: hash(&options.league)?,
            positions: hash(&options.positions)?,
            maps: hash(&options.maps)?,
        })
    }
}

/// Hashes the names and contents of a file, or of the files in a folder.
fn fingerprint(path: &Path) -> std::io::Result<String> {
    let mut paths = if path.is_dir() {
        fs::read_dir(path)?
            .map(|p| p.map(|item| item.path()))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        vec![path.to_owned()]
    };
    paths.sort();
    let mut hash = digest_io::IoWrapper(Sha256::new());
    for file in paths {
        if !file.is_file() {
            continue;
        }
        let name = file.as_os_str().as_encoded_bytes();
        hash.0.update(name.len().to_le_bytes());
        hash.0.update(name);
        let mut input = fs::File::open(&file)?;
        hash.0.update(input.metadata()?.len().to_le_bytes());
        std::io::copy(&mut input, &mut hash)?;
    }
    Ok(hex::encode(hash.0.finalize()))
}

/// Everything that decides how a run goes. The database keeps it.
#[derive(Debug, Serialize, Deserialize)]
struct Launch {
    seed: u64,
    rounds: NonZeroUsize,
    /// The SHA-256 of the first weights, unless they are random.
    initial: Option<String>,
    options: Options,
    inputs: Inputs,
}

/// Starts a run from the weights in `first`, or from random ones.
pub fn start(
    python: &str,
    seed: u64,
    rounds: NonZeroUsize,
    first: Option<&Path>,
    mut options: Options,
    has_profile: bool,
) -> Result<(), Box<dyn Error>> {
    let data = shuai_store::directory().map_err(|e| e.to_string())?;
    for path in [
        &mut options.league,
        &mut options.positions,
        &mut options.maps,
    ]
    .into_iter()
    .flatten()
    {
        *path = path.canonicalize()?;
    }
    let initial = first
        .map(|file| models::freeze(&data, file))
        .transpose()
        .map_err(|e| e.to_string())?
        .map(|path| {
            let name = path.file_stem().expect("archived weights");
            name.to_string_lossy().into_owned()
        });
    let launch = Launch {
        seed,
        rounds,
        initial,
        inputs: Inputs::of(&options)?,
        options,
    };
    let id = format!("{:016x}", getrandom::u64().map_err(std::io::Error::other)?);
    launch.run(python, &data, &id, false, has_profile)
}

/// Continues an interrupted run from its last checkpoint.
pub fn resume(python: &str, id: &str, has_profile: bool) -> Result<(), Box<dyn Error>> {
    let data = shuai_store::directory().map_err(|e| e.to_string())?;
    let paths = Training::new(&data, id).map_err(|e| e.to_string())?;
    let root = paths.root.canonicalize()?;
    let (info, _, _) = research::read(&data, &root.to_string_lossy()).map_err(|e| e.to_string())?;
    let info: Value = serde_json::from_str(&info.ok_or("unknown run")?)?;
    if info["run_id"] != *id {
        return Err("run id mismatch".into());
    }
    let launch: Launch = serde_json::from_value(info["launch"].clone())?;
    if launch.inputs != Inputs::of(&launch.options)? {
        return Err("training input files changed since launch".into());
    }
    launch.run(python, &data, id, true, has_profile)
}

impl Launch {
    fn run(
        &self,
        python: &str,
        data: &Path,
        id: &str,
        is_resuming: bool,
        has_profile: bool,
    ) -> Result<(), Box<dyn Error>> {
        let files = Training::new(data, id).map_err(|e| e.to_string())?;
        let mut rng = Rng::with_seed(self.seed);
        let mut first = match &self.initial {
            Some(sha) => {
                let path = models::verify(data, sha).map_err(|e| e.to_string())?;
                Network::decode(&fs::read(path)?)?
            }
            None => Network::random(self.options.shape, &mut rng),
        };
        if first.shape().dynamics == 0 && self.options.dynamics > 0 {
            first = first.with_dynamics(self.options.dynamics, &mut rng);
        }
        let launch = serde_json::to_value(self)?;
        let origin = self.origin(is_resuming.then_some(files.state.as_path()))?;
        eprintln!("training run {id}");
        ppo::train(
            &ppo::Run {
                id,
                launch: &launch,
                options: &self.options,
                rounds: self.rounds,
                first: &first,
                origin: &origin,
                files: &files,
                is_resuming,
                has_profile,
            },
            python,
            rng,
        )
    }

    /// Describes where the weights of this run come from, for the archive.
    fn origin(&self, checkpoint: Option<&Path>) -> Result<Value, Box<dyn Error>> {
        let resumed = checkpoint
            .map(|path| -> std::io::Result<String> {
                let mut hash = digest_io::IoWrapper(Sha256::new());
                std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
                Ok(hex::encode(hash.0.finalize()))
            })
            .transpose()?;
        let session = getrandom::u64().map_err(std::io::Error::other)?;
        Ok(json!({
            "kind": "training",
            "seed": self.seed,
            "initial_sha256": self.initial,
            "resume_sha256": resumed,
            "export_session": format!("{session:016x}"),
            "trainer_sha256": hex::encode(Sha256::digest(fs::read(std::env::current_exe()?)?)),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_launch_from_before_2027_still_reads() {
        let old = json!({
            "seed": 731, "rounds": 14, "initial": null,
            "options": {
                "SHUAI_LEAGUE": "/guests",
                "SHUAI_PPO": "ticks=8,rate=5e-5,lambda=0.90",
                "SHUAI_TRAIN_MAPS": "/maps.json",
            },
            "inputs": {"SHUAI_LEAGUE": "aa", "SHUAI_TRAIN_MAPS": "bb"},
        });
        let launch: Launch = serde_json::from_value(old).unwrap();
        let settings = Settings::parse("ticks=8,rate=5e-5,lambda=0.90").unwrap();
        assert_eq!(launch.options.ppo, settings);
        assert_eq!(launch.options.league.as_deref(), Some(Path::new("/guests")));
        assert_eq!(launch.options.shape, BASELINE);
        assert_eq!(launch.options.gradient_interval, 64);
        assert_eq!(launch.inputs.maps.as_deref(), Some("bb"));

        let new = serde_json::to_string(&launch).unwrap();
        assert!(!new.contains("SHUAI_"));
        let again: Launch = serde_json::from_str(&new).unwrap();
        assert_eq!(again.options.ppo, settings);
        assert_eq!(again.inputs, launch.inputs);
    }
}
