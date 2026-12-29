//! Pools of maps from real games, and the samples that a run plays.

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

/// Canonical board key invariant under all 8 D4 dihedral symmetries and 2-player seat swaps.
///
/// Prevents rotated, reflected, or seat-swapped copies of the same board from leaking across
/// training, development, and formal evaluation pools.
#[must_use]
pub fn canonical_board_key(setup: &Setup) -> String {
    let w = setup.grid.width;
    let h = setup.grid.height;
    let map_tile = |tile: usize, sym: usize| -> usize {
        let (r, c) = (tile / w, tile % w);
        let (nr, nc, nw) = match sym {
            0 => (r, c, w),
            1 => (c, h - 1 - r, h),
            2 => (h - 1 - r, w - 1 - c, w),
            3 => (w - 1 - c, r, h),
            4 => (r, w - 1 - c, w),
            5 => (c, r, h),
            6 => (h - 1 - r, c, w),
            _ => (w - 1 - c, h - 1 - r, h),
        };
        nr * nw + nc
    };
    let mut best: Option<String> = None;
    for sym in 0..8 {
        let (nw, nh) = if sym % 2 == 0 { (w, h) } else { (h, w) };
        let mut mountains: Vec<usize> = setup.mountains.iter().map(|&t| map_tile(t, sym)).collect();
        mountains.sort_unstable();
        let mut cities: Vec<(usize, i32)> = setup
            .cities
            .iter()
            .map(|c| (map_tile(c.tile, sym), c.army))
            .collect();
        cities.sort_unstable();
        let mut neutrals: Vec<(usize, i32)> = setup
            .neutrals
            .iter()
            .map(|c| (map_tile(c.tile, sym), c.army))
            .collect();
        neutrals.sort_unstable();
        let gens: Vec<usize> = setup.generals.iter().map(|&t| map_tile(t, sym)).collect();
        let seat_orders: Vec<Vec<usize>> = if gens.len() == 2 {
            vec![vec![gens[0], gens[1]], vec![gens[1], gens[0]]]
        } else {
            vec![gens]
        };
        for g in seat_orders {
            let key = format!("{nw}x{nh}|g={g:?}|m={mountains:?}|c={cities:?}|n={neutrals:?}");
            if best.as_ref().is_none_or(|prev| key < *prev) {
                best = Some(key);
            }
        }
    }
    best.unwrap_or_default()
}

/// Draws boards without replacement from the JSON of a pool.
///
/// # Errors
/// Returns an error if the pool is too small, repeats a board (including rotated, reflected,
/// or seat-swapped isomorphisms), or has one that is not for two.
pub fn sample(bytes: &[u8], seed: u32, pairs: usize) -> Result<Sample, Box<dyn Error>> {
    let mut pool: Vec<Map> = serde_json::from_slice(bytes)?;
    if pairs == 0 || pairs > pool.len() {
        return Err("the pool has too few maps".into());
    }
    let mut ids = HashSet::new();
    let mut boards = HashSet::new();
    for map in &pool {
        let setup: Setup = map.text.parse()?;
        if setup.generals.len() != 2
            || setup.to_string() != map.text
            || !ids.insert(&map.id)
            || !boards.insert(canonical_board_key(&setup))
        {
            return Err("the pool has an invalid or duplicate map".into());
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

    #[test]
    fn rejects_rotated_reflected_and_seat_swapped_isomorphic_duplicates() {
        let base = map("base", "A # .\n. 40 B");
        // Seat swap
        let swapped = map("swapped", "B # .\n. 40 A");
        // Horizontal reflection
        let flipped = map("flipped", ". # A\nB 40 .");
        // 90-degree clockwise rotation (2x3 -> 3x2)
        let rotated = map("rotated", ". A\n40 #\nB .");
        for dup in [swapped, flipped, rotated] {
            let bytes = serde_json::to_vec(&[
                Map {
                    id: base.id.clone(),
                    started: base.started,
                    text: base.text.clone(),
                },
                dup,
            ])
            .unwrap();
            sample(&bytes, 7, 1).unwrap_err();
        }
    }
}
