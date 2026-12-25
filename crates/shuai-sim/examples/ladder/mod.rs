use std::collections::HashSet;
use std::error::Error;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use shuai_sim::prelude::Setup;

#[derive(Deserialize, Serialize, Debug, PartialEq)]
pub struct Map {
    pub id: String,
    pub started: u64,
    pub text: String,
}

#[derive(Deserialize, Serialize, Debug, PartialEq)]
pub struct Sample {
    pub sha256: String,
    pub maps: Vec<Map>,
}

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
