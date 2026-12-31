//! Extracts a pool of public 1v1 starts for formal games.

use std::collections::{BTreeMap, HashSet};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use clap::Parser;
use serde::Deserialize;
use shuai_sim::pool::{Map, Sample, canonical_board_key};
use shuai_sim::prelude::{Replay, ReplayError};

/// Print the public 1v1 maps that no training or earlier duel used, as a JSON pool.
#[derive(Parser)]
struct Args {
    /// The folder of the downloaded replays and their `index.json`.
    cache: PathBuf,
    /// The folder of the training replays and their `index.json`.
    training: PathBuf,
    /// The folders of earlier runs, whose maps are left out.
    prior: Vec<PathBuf>,
}

#[derive(Deserialize)]
struct Entry {
    id: String,
    started: u64,
}

fn pool(cache: &Path, training: &Path, prior: &[PathBuf]) -> Result<Vec<Map>, Box<dyn Error>> {
    let history: Vec<Entry> = serde_json::from_slice(&fs::read(training.join("index.json"))?)?;
    let cutoff = history
        .iter()
        .map(|row| row.started)
        .max()
        .ok_or("empty training index")?;
    let training = training.join("gior");
    let mut excluded = HashSet::new();
    let mut ids = HashSet::new();
    let mut id_only = 0;
    for file in fs::read_dir(training)? {
        let path = file?.path();
        if path.extension().is_some_and(|ext| ext == "gior") {
            ids.insert(
                path.file_stem()
                    .ok_or("missing ID")?
                    .to_string_lossy()
                    .into_owned(),
            );
            match Replay::decode_setup(&fs::read(path)?) {
                Ok((id, setup)) => {
                    ids.insert(id);
                    excluded.insert(canonical_board_key(&setup));
                }
                Err(ReplayError::Version(v)) if v < 15 => id_only += 1,
                Err(ReplayError::Unsupported(_)) => id_only += 1,
                Err(error) => return Err(error.into()),
            }
        }
    }
    if ids.len() != history.len() || history.iter().any(|row| !ids.contains(&row.id)) {
        return Err("training index and replay IDs differ".into());
    }
    eprintln!("Excluded {} training IDs ({id_only} by ID only)", ids.len());
    for folder in prior {
        let sample: Sample = serde_json::from_slice(&fs::read(folder.join("sample.json"))?)?;
        for map in sample.maps {
            ids.insert(map.id);
            let setup: shuai_sim::prelude::Setup = map.text.parse()?;
            excluded.insert(canonical_board_key(&setup));
        }
    }
    let entries: Vec<Entry> = serde_json::from_slice(&fs::read(cache.join("index.json"))?)?;
    let mut maps = BTreeMap::new();
    for Entry { id, started } in entries {
        if !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err("invalid replay ID".into());
        }
        if started <= cutoff || ids.contains(&id) {
            continue;
        }
        let (source, setup) = Replay::decode_setup(&fs::read(cache.join(format!("{id}.gior")))?)?;
        if source != id || setup.generals.len() != 2 || setup.speed.to_bits() != 1.0_f64.to_bits() {
            return Err(format!("unexpected 1v1 replay {id}").into());
        }
        let text = setup.to_string();
        let canonical = canonical_board_key(&setup);
        if !excluded.contains(&canonical) {
            maps.entry(canonical).or_insert((id, started, text));
        }
    }
    Ok(maps
        .into_values()
        .map(|(id, started, text)| Map { id, started, text })
        .collect())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let maps = pool(&args.cache, &args.training, &args.prior)?;
    eprintln!("{} unique maps", maps.len());
    serde_json::to_writer(std::io::stdout().lock(), &maps)?;
    Ok(())
}
