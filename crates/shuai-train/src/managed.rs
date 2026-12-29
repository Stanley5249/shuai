//! Allocates a persistent run and restores its exact launch inputs on restart.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use shuai_store::{layout::Training, models, research};
use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::process::Command;

const OPTIONS: &[&str] = &[
    "SHUAI_ARCH",
    "SHUAI_BUFFER_CAPACITY",
    "SHUAI_DYNAMICS",
    "SHUAI_GAMMA",
    "SHUAI_GRADIENT_INTERVAL",
    "SHUAI_GRAD_CLIP",
    "SHUAI_HUMANS",
    "SHUAI_LEAGUE",
    "SHUAI_PPO",
    "SHUAI_PRIOR_SPAN",
    "SHUAI_SHAPE",
    "SHUAI_SP_CANDIDATES",
    "SHUAI_TRAIN_MAPS",
];

#[derive(Serialize, Deserialize)]
struct Launch {
    trainer: String,
    seed: u64,
    rounds: usize,
    initial: Option<String>,
    options: BTreeMap<String, String>,
    inputs: BTreeMap<String, String>,
}

const FILE_OPTIONS: &[&str] = &["SHUAI_LEAGUE", "SHUAI_HUMANS", "SHUAI_TRAIN_MAPS"];

fn fingerprints(options: &BTreeMap<String, String>) -> std::io::Result<BTreeMap<String, String>> {
    let mut files = BTreeMap::new();
    for &key in FILE_OPTIONS {
        let Some(value) = options.get(key) else {
            continue;
        };
        let path = Path::new(value);
        let mut paths = if path.is_dir() {
            fs::read_dir(path)?
                .map(|p| p.map(|item| item.path()))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            vec![path.to_owned()]
        };
        paths.sort();
        let mut hash = Sha256::new();
        for file in paths {
            if !file.is_file() {
                continue;
            }
            let name = file.as_os_str().as_encoded_bytes();
            hash.update(name.len().to_le_bytes());
            hash.update(name);
            let mut input = fs::File::open(&file)?;
            hash.update(input.metadata()?.len().to_le_bytes());
            std::io::copy(&mut input, &mut hash)?;
        }
        files.insert(key.to_string(), format!("{:x}", hash.finalize()));
    }
    Ok(files)
}

fn start(
    data: &Path,
    trainer: &str,
    seed: &str,
    rounds: &str,
    rest: &[String],
) -> Result<Launch, Box<dyn Error>> {
    let mut options = BTreeMap::new();
    for &name in OPTIONS {
        if let Ok(mut value) = std::env::var(name) {
            if FILE_OPTIONS.contains(&name) {
                value = Path::new(&value).canonicalize()?.display().to_string();
            }
            options.insert(name.to_string(), value);
        }
    }
    let initial = rest
        .first()
        .map(|file| {
            models::freeze(data, Path::new(file)).map(|path| {
                path.file_stem()
                    .expect("archived weights")
                    .to_string_lossy()
                    .into_owned()
            })
        })
        .transpose()
        .map_err(|e| e.to_string())?;
    Ok(Launch {
        trainer: trainer.into(),
        seed: seed.parse()?,
        rounds: rounds.parse()?,
        initial,
        inputs: fingerprints(&options)?,
        options,
    })
}

pub(super) fn launch(args: &[String]) -> Result<(), Box<dyn Error>> {
    let data = shuai_store::directory().map_err(|e| e.to_string())?;
    let (id, config, resume) = match args {
        [cmd, id] if cmd == "resume" => {
            let paths = Training::new(&data, id).map_err(|e| e.to_string())?;
            let path = paths.root.canonicalize()?;
            let (info, _, _) =
                research::read(&data, &path.to_string_lossy()).map_err(|e| e.to_string())?;
            let info: serde_json::Value = serde_json::from_str(&info.ok_or("unknown run")?)?;
            if info["run_id"] != *id {
                return Err("run id mismatch".into());
            }
            let config: Launch = serde_json::from_value(info["launch"].clone())?;
            if config.inputs != fingerprints(&config.options)? {
                return Err("training input files changed since launch".into());
            }
            (id.clone(), config, true)
        }
        [cmd, trainer, seed, rounds, rest @ ..]
            if cmd == "start"
                && (trainer == "ppo" && rest.len() <= 1
                    || trainer == "self-play" && rest.is_empty()) =>
        {
            let id = format!("{:016x}", getrandom::u64().map_err(std::io::Error::other)?);
            (id, start(&data, trainer, seed, rounds, rest)?, false)
        }
        _ => {
            return Err(concat!(
                "use start ppo <seed> <rounds> [weights], ",
                "start self-play <seed> <rounds> or resume <run-id>"
            )
            .into());
        }
    };
    if !matches!(config.trainer.as_str(), "ppo" | "self-play")
        || config
            .options
            .keys()
            .any(|key| !OPTIONS.contains(&key.as_str()))
    {
        return Err("invalid training launch".into());
    }
    let paths = Training::new(&data, &id).map_err(|e| e.to_string())?;
    let mut command = Command::new(std::env::current_exe()?);
    for name in OPTIONS {
        command.env_remove(name);
    }
    command
        .envs(&config.options)
        .env("SHUAI_RUN_ID", &id)
        .env("SHUAI_LAUNCH", serde_json::to_string(&config)?)
        .env("SHUAI_RECORD", &paths.root)
        .env("SHUAI_CHECKPOINT", &paths.state)
        .env("SHUAI_SNAPSHOTS", &paths.snapshots)
        .env_remove("SHUAI_RESUME");
    if resume {
        command.env("SHUAI_RESUME", &paths.state);
    }
    command
        .arg(&config.trainer)
        .arg(config.seed.to_string())
        .arg(&paths.output)
        .arg(config.rounds.to_string());
    if let Some(sha) = config.initial {
        command.arg(models::verify(&data, &sha).map_err(|e| e.to_string())?);
    }
    eprintln!("training run {id}");
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        Err(command.exec().into())
    }
    #[cfg(not(unix))]
    if command.status()?.success() {
        Ok(())
    } else {
        Err("training failed".into())
    }
}
