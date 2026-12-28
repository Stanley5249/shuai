//! Samples of real ladder maps for formal games.

use std::collections::HashSet;
use std::error::Error;

use crate::setup::Setup;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// One board of the pool.
#[derive(Deserialize, Serialize, Debug, PartialEq)]
#[expect(missing_docs, reason = "the fields are those of the replay index")]
pub struct Map {
    pub id: String,
    pub started: u64,
    pub text: String,
}

/// The boards of one run, with the hash of their pool.
#[derive(Deserialize, Serialize, Debug, PartialEq)]
#[expect(missing_docs, reason = "the struct describes both")]
pub struct Sample {
    pub sha256: String,
    pub maps: Vec<Map>,
}

/// Draws boards without replacement from the JSON of a pool.
///
/// # Errors
/// Returns an error if the pool is too small, repeats a board or has one that is not for two.
pub fn sample(bytes: &[u8], seed: u32, pairs: usize) -> Result<Sample, Box<dyn Error>> {
    let mut pool: Vec<Map> = serde_json::from_slice(bytes)?;
    if pairs == 0 || pairs > pool.len() {
        return Err("insufficient ladder maps".into());
    }
    let mut ids = HashSet::new();
    let mut boards = HashSet::new();
    for map in &pool {
        let setup: Setup = map.text.parse()?;
        if setup.generals.len() != 2
            || setup.to_string() != map.text
            || !ids.insert(&map.id)
            || !boards.insert(&map.text)
        {
            return Err("invalid or duplicate ladder map".into());
        }
    }
    pool.sort_by_cached_key(|map| {
        Sha256::new()
            .chain_update(seed.to_be_bytes())
            .chain_update(map.text.as_bytes())
            .finalize()
    });
    pool.truncate(pairs);
    Ok(Sample {
        sha256: format!("{:x}", Sha256::digest(bytes)),
        maps: pool,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(id: &str, text: &str) -> Map {
        Map {
            id: id.to_owned(),
            started: 1,
            text: text.parse::<Setup>().unwrap().to_string(),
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
        let first = sample(&bytes, 42, 2).unwrap();
        assert_eq!(first, sample(&bytes, 42, 2).unwrap());
        assert_ne!(first.maps[0].id, first.maps[1].id);
        pool.reverse();
        let reversed = sample(&serde_json::to_vec(&pool).unwrap(), 42, 2).unwrap();
        assert_eq!(first.maps, reversed.maps);
        assert_ne!(first.sha256, reversed.sha256);
        sample(&bytes, 42, 4).unwrap_err();
    }

    #[test]
    fn rejects_repeated_boards_ids_and_non_duels() {
        for other in [map("b", "A B"), map("a", "A . B"), map("b", "A B C")] {
            let bytes = serde_json::to_vec(&[map("a", "A B"), other]).unwrap();
            sample(&bytes, 9, 1).unwrap_err();
        }
    }
}
