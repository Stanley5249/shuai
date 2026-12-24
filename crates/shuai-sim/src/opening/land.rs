//! The tiles an opening can use, numbered by their distance from the general.

use std::collections::VecDeque;

use crate::grid::Grid;

#[cfg(verus_only)]
use vstd::prelude::*;

/// The general's number.
#[cfg_attr(verus_only, verus_verify)]
pub(super) const HOME: usize = 0;

/// Stands for the side that leads back to the general, which no tile lists.
#[cfg_attr(verus_only, verus_verify)]
pub(super) const NO_WAY: usize = 4;

/// A way out of a tile.
#[cfg_attr(verus_only, verus_verify)]
#[derive(Debug, Clone, Copy)]
pub(super) struct Side {
    pub(super) tile: usize,
    /// Which side of `tile` leads back.
    pub(super) back: usize,
}

#[cfg_attr(verus_only, verus_verify)]
#[derive(Debug)]
pub(super) struct Land {
    /// The grid's index of each tile.
    pub(super) tiles: Vec<usize>,
    /// The neighbors of each tile, except home.
    pub(super) sides: Vec<Vec<Side>>,
    pub(super) distances: Vec<usize>,
}

impl Land {
    /// Collects the passable tiles that the general can reach.
    pub(super) fn new(grid: Grid, general: usize, passable: &[bool]) -> Self {
        let mut numbers = vec![None; grid.size()];
        numbers[general] = Some(HOME);
        let mut tiles = vec![general];
        let mut distances = vec![0];
        let mut queue = VecDeque::from([HOME]);
        while let Some(number) = queue.pop_front() {
            for next in grid.neighbors(tiles[number]) {
                if passable[next] && numbers[next].is_none() {
                    numbers[next] = Some(tiles.len());
                    queue.push_back(tiles.len());
                    tiles.push(next);
                    distances.push(distances[number] + 1);
                }
            }
        }
        let neighbors: Vec<Vec<usize>> = (tiles.iter())
            .map(|&tile| {
                (grid.neighbors(tile).filter_map(|next| numbers[next]))
                    .filter(|&next| next != HOME)
                    .collect()
            })
            .collect();
        let back = |tile: usize, from: usize| {
            (neighbors[tile].iter())
                .position(|&next| next == from)
                .unwrap_or(NO_WAY)
        };
        let sides = (neighbors.iter().enumerate())
            .map(|(from, next)| {
                next.iter()
                    .map(|&tile| Side {
                        tile,
                        back: back(tile, from),
                    })
                    .collect()
            })
            .collect();
        Self {
            tiles,
            sides,
            distances,
        }
    }
}

/// Enough for all tiles within 17 moves. No wave has more than 16.
const WORDS: usize = 10;

/// A set of tiles.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(super) struct Tiles([u64; WORDS]);

impl Tiles {
    pub(super) fn contains(&self, tile: usize) -> bool {
        self.0[tile / 64] >> (tile % 64) & 1 == 1
    }

    pub(super) fn insert(&mut self, tile: usize) {
        self.0[tile / 64] |= 1 << (tile % 64);
    }

    pub(super) fn remove(&mut self, tile: usize) {
        self.0[tile / 64] &= !(1 << (tile % 64));
    }

    pub(super) fn len(&self) -> usize {
        self.0.iter().map(|word| word.count_ones() as usize).sum()
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.0.len() * 64).filter(|&tile| self.contains(tile))
    }
}
