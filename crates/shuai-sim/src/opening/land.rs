//! The tiles an opening can use, numbered by their distance from the general.

use std::collections::VecDeque;

use crate::grid::Grid;

/// The general's number.
pub(super) const HOME: usize = 0;

/// Some sides of a tile, as bits.
pub(super) type Sides = u8;

/// A way out of a tile.
#[derive(Debug, Clone, Copy)]
pub(super) struct Side {
    pub(super) tile: usize,
    /// The sides of `tile` that do not lead back.
    pub(super) onward: Sides,
}

#[derive(Debug)]
pub(super) struct Land {
    /// The grid's index of each tile.
    pub(super) tiles: Vec<usize>,
    /// The neighbors of each tile, except home.
    pub(super) sides: Vec<Vec<Side>>,
    pub(super) distances: Vec<usize>,
}

impl Land {
    /// Collects the passable tiles within `radius` moves of the general.
    pub(super) fn new(grid: Grid, general: usize, passable: &[bool], radius: usize) -> Self {
        let mut numbers = vec![None; grid.size()];
        numbers[general] = Some(HOME);
        let mut tiles = vec![general];
        let mut distances = vec![0];
        let mut queue = VecDeque::from([HOME]);
        while let Some(number) = queue.pop_front() {
            if distances[number] == radius {
                continue;
            }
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
        let onward = |tile: usize, from: usize| {
            (neighbors[tile].iter().enumerate())
                .filter(|&(_, &next)| next != from)
                .fold(0, |sides, (side, _)| sides | 1 << side)
        };
        let sides = (neighbors.iter().enumerate())
            .map(|(from, next)| {
                next.iter()
                    .map(|&tile| Side {
                        tile,
                        onward: onward(tile, from),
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

/// Enough for all tiles within 16 moves, the largest radius that a wave has.
const WORDS: usize = 9;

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
