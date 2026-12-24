use fastrand::Rng;
use shuai_sim::prelude::{Attack, Grid};

use crate::{CELLS, PATCH, SIDE};

/// Where a map lies on the network's board, and how it is turned.
///
/// The rules are the same for a turned map, so training shows each game turned at random.
#[derive(Debug, Clone)]
pub struct Frame {
    grid: Grid,
    /// The slot of each tile, which counts the cells of the first token, then the next.
    slots: Vec<usize>,
    /// The tile in each slot.
    tiles: Vec<Option<usize>>,
    /// The board's direction for each side of a tile: above, below, left and right.
    turned: [usize; 4],
}

impl Frame {
    /// Puts a map in the top left corner, or returns `None` if it is larger than the board.
    #[must_use]
    pub fn new(grid: Grid) -> Option<Self> {
        (grid.width.max(grid.height) <= SIDE).then(|| Self::place(grid, [false; 3], (0, 0)))
    }

    /// Turns a map at random and puts it anywhere on the board.
    ///
    /// # Panics
    /// Panics if the map is larger than the board.
    #[must_use]
    pub fn random(grid: Grid, rng: &mut Rng) -> Self {
        let turns = [rng.bool(), rng.bool(), rng.bool()];
        let (height, width) = turned_size(grid, turns[0]);
        let mut start = |size: usize| usize::from(rng.u8(..)) % (SIDE - size + 1);
        let corner = (start(height), start(width));
        Self::place(grid, turns, corner)
    }

    fn place(grid: Grid, turns: [bool; 3], corner: (usize, usize)) -> Self {
        let [transposed, upside_down, mirrored] = turns;
        let (height, width) = turned_size(grid, transposed);
        assert!(height <= SIDE && width <= SIDE, "the map fits on the board");
        let mut tiles = vec![None; SIDE * SIDE];
        let slots = (0..grid.size())
            .map(|tile| {
                let (mut row, mut column) = grid.position(tile);
                if transposed {
                    (row, column) = (column, row);
                }
                if upside_down {
                    row = height - 1 - row;
                }
                if mirrored {
                    column = width - 1 - column;
                }
                let (row, column) = (row + corner.0, column + corner.1);
                let token = row / PATCH * (SIDE / PATCH) + column / PATCH;
                let slot = token * CELLS + row % PATCH * PATCH + column % PATCH;
                tiles[slot] = Some(tile);
                slot
            })
            .collect();
        // Above and below are 0 and 1, left and right are 2 and 3.
        let turned = std::array::from_fn(|side| {
            let side = if transposed { side ^ 2 } else { side };
            side ^ usize::from(if side < 2 { upside_down } else { mirrored })
        });
        Self {
            grid,
            slots,
            tiles,
            turned,
        }
    }

    /// Returns the map's dimensions.
    #[must_use]
    pub fn grid(&self) -> Grid {
        self.grid
    }

    /// Returns the slot of a tile.
    #[must_use]
    pub fn slot(&self, tile: usize) -> usize {
        self.slots[tile]
    }

    /// Returns the action that stands for an attack.
    #[must_use]
    pub fn action(&self, attack: Attack) -> Option<usize> {
        let side = sides(self.grid, attack.start).position(|end| end == Some(attack.end))?;
        Some(self.slot(attack.start) * 8 + self.turned[side] * 2 + usize::from(attack.half))
    }

    /// Returns the attack that an action stands for, or `None` for a pass and for a move
    /// that leaves the map.
    #[must_use]
    pub fn attack(&self, action: usize) -> Option<Attack> {
        let start = (*self.tiles.get(action / 8)?)?;
        let side = (self.turned.iter()).position(|&turned| turned == action / 2 % 4)?;
        let end = sides(self.grid, start).nth(side)??;
        Some(Attack {
            start,
            end,
            half: action % 2 == 1,
        })
    }

    /// Returns the tiles next to a tile, by the board's direction.
    pub(crate) fn around(&self, tile: usize) -> [Option<usize>; 4] {
        let mut around = [None; 4];
        for (side, next) in sides(self.grid, tile).enumerate() {
            around[self.turned[side]] = next;
        }
        around
    }
}

fn turned_size(grid: Grid, transposed: bool) -> (usize, usize) {
    if transposed {
        (grid.width, grid.height)
    } else {
        (grid.height, grid.width)
    }
}

/// Iterates over the tiles above, below, left and right of a tile.
fn sides(grid: Grid, tile: usize) -> impl Iterator<Item = Option<usize>> {
    let (row, column) = grid.position(tile);
    [
        (row > 0).then(|| tile - grid.width),
        (row + 1 < grid.height).then(|| tile + grid.width),
        (column > 0).then(|| tile - 1),
        (column + 1 < grid.width).then(|| tile + 1),
    ]
    .into_iter()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_turned_map_keeps_its_moves() {
        let grid = Grid {
            width: 18,
            height: 23,
        };
        let mut rng = Rng::with_seed(1);
        for _ in 0..50 {
            let frame = Frame::random(grid, &mut rng);
            for start in 0..grid.size() {
                for end in grid.neighbors(start) {
                    let attack = Attack {
                        start,
                        end,
                        half: start % 2 == 0,
                    };
                    let action = frame.action(attack).unwrap();
                    assert_eq!(frame.attack(action), Some(attack));
                    // The board's direction leads to the slot where the target lies.
                    let direction = action / 2 % 4;
                    assert_eq!(frame.around(start)[direction], Some(end));
                    assert_eq!(step(frame.slot(start), direction), frame.slot(end));
                }
            }
        }
    }

    fn step(slot: usize, direction: usize) -> usize {
        let (token, cell) = (slot / CELLS, slot % CELLS);
        let row = token / (SIDE / PATCH) * PATCH + cell / PATCH;
        let column = token % (SIDE / PATCH) * PATCH + cell % PATCH;
        let (row, column) = [
            (row.wrapping_sub(1), column),
            (row + 1, column),
            (row, column.wrapping_sub(1)),
            (row, column + 1),
        ][direction];
        (row / PATCH * (SIDE / PATCH) + column / PATCH) * CELLS
            + row % PATCH * PATCH
            + column % PATCH
    }
}
