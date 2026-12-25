//! Extracts public 1v1 starts and samples them without replacement.
mod ladder;

use std::collections::{BTreeMap, HashSet};
use std::error::Error;
use std::fs;
use std::path::Path;

use ladder::{Map, Sample};
use serde::Deserialize;
use shuai_sim::prelude::{Replay, ReplayError};

#[derive(Deserialize)]
struct Entry {
    id: String,
    started: u64,
}

fn pool(cache: &Path, training: &Path, prior: &[String]) -> Result<Vec<Map>, Box<dyn Error>> {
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
                    excluded.insert(setup.to_string());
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
        let sample: Sample =
            serde_json::from_slice(&fs::read(Path::new(folder).join("sample.json"))?)?;
        for map in sample.maps {
            ids.insert(map.id);
            excluded.insert(map.text);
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
        if !excluded.contains(&text) {
            maps.entry(text).or_insert((id, started));
        }
    }
    Ok(maps
        .into_iter()
        .map(|(text, (id, started))| Map { id, started, text })
        .collect())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, cache, training, prior @ ..] if cmd == "pool" => {
            let maps = pool(Path::new(cache), Path::new(training), prior)?;
            eprintln!("{} unique ladder maps", maps.len());
            serde_json::to_writer(std::io::stdout().lock(), &maps)?;
        }
        [cmd, path, seed, count] if cmd == "sample" => {
            let selected = ladder::sample(&fs::read(path)?, seed.parse()?, count.parse()?)?;
            serde_json::to_writer(std::io::stdout().lock(), &selected)?;
        }
        _ => return Err(
            "use pool <cache> <training folder> [prior runs...] or sample <pool> <seed> <pairs>"
                .into(),
        ),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(id: &str, text: &str) -> Map {
        Map {
            id: id.to_owned(),
            started: 1,
            text: text
                .parse::<shuai_sim::prelude::Setup>()
                .unwrap()
                .to_string(),
        }
    }

    #[test]
    fn sampling_is_reproducible_and_independent_of_index_order() {
        let mut pool = [
            map("first", "A B"),
            map("second", "A . B"),
            map("third", "A # . B"),
        ];
        let bytes = serde_json::to_vec(&pool).unwrap();
        let first = ladder::sample(&bytes, 42, 2).unwrap();
        assert_eq!(first, ladder::sample(&bytes, 42, 2).unwrap());
        assert_ne!(first.maps[0].id, first.maps[1].id);
        pool.reverse();
        let reversed = ladder::sample(&serde_json::to_vec(&pool).unwrap(), 42, 2).unwrap();
        assert_eq!(first.maps, reversed.maps);
        assert_ne!(first.sha256, reversed.sha256);
        assert!(ladder::sample(&bytes, 42, 4).is_err());
    }

    #[test]
    fn rejects_repeated_boards_ids_and_non_duels() {
        for other in [map("b", "A B"), map("a", "A . B"), map("b", "A B C")] {
            let bytes = serde_json::to_vec(&[map("a", "A B"), other]).unwrap();
            assert!(ladder::sample(&bytes, 9, 1).is_err());
        }
    }
}
