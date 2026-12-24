//! The tiles an opening can use, numbered by their distance from the general.

#![expect(clippy::needless_range_loop, reason = "the proofs talk about indices")]

#[cfg(verus_only)]
pub(super) mod proof;

use crate::grid::Grid;

#[cfg(verus_only)]
use {super::bound::proof::is_sound, proof::*, vstd::prelude::*};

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

#[cfg_attr(verus_only, verus_verify)]
impl Land {
    /// Collects the passable tiles that the general can reach.
    #[cfg_attr(verus_only, verus_spec(land =>
        requires
            general < passable@.len() == grid.tiles() <= 0x10_0000,
        ensures
            is_sound(land),
            is_land_of(land, grid, general as int, passable@),
    ))]
    pub(super) fn new(grid: Grid, general: usize, passable: &[bool]) -> Self {
        let mut numbers = vec![None; passable.len()];
        numbers[general] = Some(HOME);
        let mut tiles = vec![general];
        let mut distances = vec![0];
        proof! { the_general_is_first(grid, general, passable@, tiles@, distances@, numbers@); }
        // Every tile up to the next one is at most as far, so the list is sorted.
        let mut next = 0;
        #[cfg_attr(verus_only, verus_spec(
            invariant
                passable@.len() == grid.tiles() <= 0x10_0000,
                is_explored(grid, general, passable@, tiles@, distances@, numbers@, next as int),
            decreases grid.tiles() - next,
        ))]
        while next < tiles.len() {
            proof! { numbers_are_few(numbers@); }
            let sides = grid.sides(tiles[next]);
            let distance = distances[next] + 1;
            #[cfg_attr(verus_only, verus_spec(
                invariant
                    forall|tile: int| #[trigger] grid.is_near(tiles@[next as int] as int, tile)
                        ==> exists|k: int| 0 <= k < 4 && #[trigger] sides@[k] == Some(tile as usize),
                    passable@.len() == grid.tiles() <= 0x10_0000,
                    next < tiles@.len(),
                    distance == distances@[next as int] + 1,
                    is_explored(grid, general, passable@, tiles@, distances@, numbers@, next as int),
                    forall|k: int| 0 <= k < 4 && (#[trigger] sides@[k]).is_some() ==> sides@[k].unwrap() < grid.tiles(),
                    forall|k: int| 0 <= k < index && (#[trigger] sides@[k]).is_some() && passable@[sides@[k].unwrap() as int]
                        ==> is_beyond(distances@, numbers@, next as int, sides@[k].unwrap() as int),
            ))]
            for index in 0..4 {
                let Some(tile) = sides[index] else {
                    continue;
                };
                if passable[tile] && numbers[tile].is_none() {
                    proof! {
                        numbers_are_few(numbers@);
                        one_more_tile(grid, general, passable@, tiles@, distances@, numbers@, next as int, tile);
                    }
                    numbers[tile] = Some(tiles.len());
                    tiles.push(tile);
                    distances.push(distance);
                }
            }
            proof! { one_more_is_done(grid, general, passable@, tiles@, distances@, numbers@, next as int, sides@); }
            next += 1;
        }
        proof! { numbers_are_few(numbers@); }
        let mut near: Vec<Vec<usize>> = vec![];
        #[cfg_attr(verus_only, verus_spec(
            invariant
                passable@.len() == grid.tiles() <= 0x10_0000,
                is_explored(grid, general, passable@, tiles@, distances@, numbers@, tiles@.len() as int),
                near@.len() == number,
                forall|i: int| 0 <= i < number ==> has_near(grid, tiles@, (#[trigger] near@[i])@, i),
        ))]
        for number in 0..tiles.len() {
            let more = neighbors(grid, tiles[number], &numbers);
            proof! { near_tiles(grid, general, passable@, tiles@, distances@, numbers@, more@, number as int); }
            near.push(more);
        }
        let mut sides: Vec<Vec<Side>> = vec![];
        #[cfg_attr(verus_only, verus_spec(
            invariant
                near@.len() == tiles@.len(),
                forall|i: int| 0 <= i < near@.len() ==> has_near(grid, tiles@, (#[trigger] near@[i])@, i),
                sides@.len() == from,
                forall|i: int| 0 <= i < from ==> are_ways(near@, (#[trigger] sides@[i])@, i),
        ))]
        for from in 0..near.len() {
            proof! { near_are_tiles(grid, tiles@, near@); }
            sides.push(ways(&near, from));
        }
        let land = Self {
            tiles,
            sides,
            distances,
        };
        proof! { the_land_is_right(grid, general, passable@, numbers@, near@, land); }
        land
    }
}

/// Returns the numbers of the tiles next to one, except the general's.
#[cfg_attr(verus_only, verus_spec(near =>
    requires
        tile < grid.tiles() == numbers@.len(),
        grid.tiles() <= 0x10_0000,
    ensures
        near@.len() <= 4,
        lists_numbers(grid, numbers@, tile as int, near@),
        forall|next: int| #[trigger] grid.is_near(tile as int, next) ==> is_listed(numbers@, near@, next),
))]
fn neighbors(grid: Grid, tile: usize, numbers: &[Option<usize>]) -> Vec<usize> {
    let sides = grid.sides(tile);
    let mut near: Vec<usize> = vec![];
    #[cfg_attr(verus_only, verus_spec(
        invariant
            numbers@.len() == grid.tiles(),
            near@.len() <= index,
            forall|k: int| 0 <= k < 4 && (#[trigger] sides@[k]).is_some() ==> grid.is_near(tile as int, sides@[k].unwrap() as int),
            lists_numbers(grid, numbers@, tile as int, near@),
            forall|k: int| 0 <= k < index && (#[trigger] sides@[k]).is_some() ==> is_listed(numbers@, near@, sides@[k].unwrap() as int),
    ))]
    for index in 0..4 {
        let Some(next) = sides[index] else {
            continue;
        };
        proof! { assert(grid.is_near(tile as int, next as int)); }
        let Some(number) = numbers[next] else {
            continue;
        };
        if number != HOME {
            proof_decl! { let ghost before = near@; }
            near.push(number);
            proof! { one_more_number(grid, numbers@, tile as int, next as int, before, near@); }
        }
    }
    near
}

/// Returns the sides that lead to the tiles `near` one.
#[cfg_attr(verus_only, verus_spec(ways =>
    requires
        from < near@.len(),
        forall|k: int| 0 <= k < near@[from as int]@.len() ==> (#[trigger] near@[from as int]@[k]) < near@.len(),
        forall|i: int| 0 <= i < near@.len() ==> (#[trigger] near@[i])@.len() <= NO_WAY,
    ensures are_ways(near@, ways@, from as int),
))]
fn ways(near: &[Vec<usize>], from: usize) -> Vec<Side> {
    let mut ways: Vec<Side> = vec![];
    #[cfg_attr(verus_only, verus_spec(
        invariant
            from < near@.len(),
            forall|k: int| 0 <= k < near@[from as int]@.len() ==> (#[trigger] near@[from as int]@[k]) < near@.len(),
            forall|i: int| 0 <= i < near@.len() ==> (#[trigger] near@[i])@.len() <= NO_WAY,
            ways@.len() == index,
            forall|k: int| 0 <= k < index ==> (#[trigger] ways@[k]).tile == near@[from as int]@[k]
                && is_back(near@[ways@[k].tile as int]@, ways@[k].back, from as int),
    ))]
    for index in 0..near[from].len() {
        let tile = near[from][index];
        ways.push(Side {
            tile,
            back: position(&near[tile], from),
        });
    }
    ways
}

/// Returns the first place of a tile in a list, or `NO_WAY`.
#[cfg_attr(verus_only, verus_spec(back =>
    ensures is_back(near@, back, from as int),
))]
fn position(near: &[usize], from: usize) -> usize {
    #[cfg_attr(verus_only, verus_spec(
        invariant forall|k: int| 0 <= k < index ==> #[trigger] near@[k] != from,
    ))]
    for index in 0..near.len() {
        if near[index] == from {
            return index;
        }
    }
    NO_WAY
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
