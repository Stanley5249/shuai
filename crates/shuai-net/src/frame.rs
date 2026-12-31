use fastrand::Rng;
use shuai_sim::prelude::{Attack, Grid};

use crate::{CELLS, CHANNELS, INPUTS, PATCH, SIDE};

/// How many tokens one side of the board has.
pub const TOKEN_SIDE: usize = SIDE / PATCH;

/// Sentinel for a missing neighbor in precomputed adjacency tables.
const NO_TILE: u16 = u16::MAX;

/// Where a map lies on the network's board of [`SIDE`] by [`SIDE`] tiles, and how it is turned.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    grid: Grid,
    /// The slot of each tile, which counts the cells of the first token, then the next.
    slots: Vec<usize>,
    /// The tile in each slot.
    tiles: Vec<Option<usize>>,
    /// The board's direction for each side of a tile: above, below, left and right.
    turned: [usize; 4],
    /// Precomputed frame-oriented neighbors (`NO_TILE` when off-board) for each tile.
    around_tiles: Vec<[u16; 4]>,
    /// Precomputed `(row, col)` for each tile.
    coords: Vec<(u16, u16)>,
    /// Precomputed normalized border distance `(min_edge / 12.0).min(1.0)` for each tile.
    border_norm: Vec<f32>,
    /// Precomputed feature offset `slot / CELLS * INPUTS + slot % CELLS * CHANNELS` for each tile.
    cell_offsets: Vec<u32>,
}

impl Frame {
    /// Places a map in the top-left corner of the board.
    ///
    /// Returns `None` for an empty map and for one that does not fit.
    #[must_use]
    pub fn new(grid: Grid) -> Option<Self> {
        let fits = |size| (1..=SIDE).contains(&size);
        (fits(grid.width) && fits(grid.height)).then(|| Self::place(grid, [false; 3], (0, 0)))
    }

    /// Returns up to `count` symmetry/shift frames for multi-view test-time averaging.
    ///
    /// Always starts with the canonical [`Frame::new`] layout. Then come a horizontal mirror, a
    /// clockwise 90-degree rotation, and a shift by one tile (or a 180-degree rotation of a map
    /// that fills the board). More views are random turns and shifts.
    #[must_use]
    pub fn symmetries(grid: Grid, count: usize) -> Vec<Self> {
        let Some(canonical) = Self::new(grid) else {
            return Vec::new();
        };
        if count <= 1 {
            return vec![canonical];
        }
        let mut frames = Vec::with_capacity(count);
        frames.push(canonical);
        if frames.len() < count {
            frames.push(Self::place(grid, [false, false, true], (0, 0)));
        }
        if frames.len() < count {
            frames.push(Self::place(grid, [true, false, true], (0, 0)));
        }
        if frames.len() < count {
            let (turns, corner) = if grid.width < SIDE {
                ([false, false, false], (0, 1))
            } else if grid.height < SIDE {
                ([false, false, false], (1, 0))
            } else {
                ([false, true, true], (0, 0))
            };
            frames.push(Self::place(grid, turns, corner));
        }
        // More views come from the same places as in training. Small maps have fewer of them.
        let mut rng = Rng::with_seed(0);
        for _ in 0..4 * count {
            if frames.len() >= count {
                break;
            }
            let frame = Self::random(grid, &mut rng);
            if !frames.contains(&frame) {
                frames.push(frame);
            }
        }
        frames
    }

    /// Turns a map at random and places it anywhere on the board.
    ///
    /// # Panics
    /// Panics if the map is empty or does not fit.
    #[must_use]
    pub fn random(grid: Grid, rng: &mut Rng) -> Self {
        assert!(grid.width > 0 && grid.height > 0, "map must be non-empty");
        let turns = [rng.bool(), rng.bool(), rng.bool()];
        let (height, width) = turned_size(grid, turns[0]);
        assert!(height <= SIDE && width <= SIDE, "the map fits on the board");
        let mut start = |size: usize| usize::from(rng.u8(..)) % (SIDE - size + 1);
        let corner = (start(height), start(width));
        Self::place(grid, turns, corner)
    }

    fn place(grid: Grid, turns: [bool; 3], corner: (usize, usize)) -> Self {
        let [transposed, upside_down, mirrored] = turns;
        let (height, width) = turned_size(grid, transposed);
        assert!(
            height + corner.0 <= SIDE && width + corner.1 <= SIDE,
            "the map fits on the board"
        );
        let mut tiles = vec![None; SIDE * SIDE];
        let slots: Vec<usize> = (0..grid.size())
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
                let token = row / PATCH * TOKEN_SIDE + column / PATCH;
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
        let size = grid.size();
        assert!(size < usize::from(NO_TILE), "map fits in u16 tile indices");
        let mut around_tiles = Vec::with_capacity(size);
        let mut coords = Vec::with_capacity(size);
        let mut border_norm = Vec::with_capacity(size);
        let mut cell_offsets = Vec::with_capacity(size);
        for (tile, &slot) in slots.iter().enumerate() {
            let (r, c) = grid.position(tile);
            coords.push((
                u16::try_from(r).expect("row fits in u16"),
                u16::try_from(c).expect("column fits in u16"),
            ));
            let border_dist = r.min(grid.height - 1 - r).min(c).min(grid.width - 1 - c);
            #[expect(clippy::cast_precision_loss, reason = "board dimensions are small")]
            border_norm.push((border_dist as f32 / 12.0).min(1.0));
            let offset = slot / CELLS * INPUTS + slot % CELLS * CHANNELS;
            cell_offsets.push(u32::try_from(offset).expect("feature offset fits in u32"));
            let mut around = [NO_TILE; 4];
            for (side, next) in sides(grid, tile).enumerate() {
                if let Some(next) = next {
                    around[turned[side]] = u16::try_from(next).expect("tile fits in u16");
                }
            }
            around_tiles.push(around);
        }
        Self {
            grid,
            slots,
            tiles,
            turned,
            around_tiles,
            coords,
            border_norm,
            cell_offsets,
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
        self.around_tiles[tile].map(|next| (next != NO_TILE).then_some(usize::from(next)))
    }

    /// Returns precomputed frame-oriented neighbors (`u16::MAX` when off-board).
    pub(crate) fn around_raw(&self, tile: usize) -> [u16; 4] {
        self.around_tiles[tile]
    }

    /// Returns the Manhattan distance between two tiles without integer division.
    #[inline]
    pub(crate) fn distance(&self, first: usize, second: usize) -> usize {
        let (r0, c0) = self.coords[first];
        let (r1, c1) = self.coords[second];
        usize::from(r0.abs_diff(r1) + c0.abs_diff(c1))
    }

    /// Returns precomputed `(border_dist as f32 / 12.0).min(1.0)` for `tile`.
    #[inline]
    pub(crate) fn border_norm(&self, tile: usize) -> f32 {
        self.border_norm[tile]
    }

    /// Returns precomputed `slot / CELLS * INPUTS + slot % CELLS * CHANNELS` for `tile`.
    #[inline]
    pub(crate) fn cell_offset(&self, tile: usize) -> usize {
        self.cell_offsets[tile] as usize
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
                    let direction = action / 2 % 4;
                    assert_eq!(frame.around(start)[direction], Some(end));
                    assert_eq!(step(frame.slot(start), direction), frame.slot(end));
                }
            }
        }
    }

    #[test]
    fn symmetries_keep_every_move() {
        for (width, height) in [(18, 22), (24, 24)] {
            let grid = Grid { width, height };
            let frames = Frame::symmetries(grid, 4);
            assert_eq!(frames.len(), 4);
            for frame in &frames {
                for start in [0, grid.size() / 2, grid.size() - 1] {
                    for end in grid.neighbors(start) {
                        let attack = Attack {
                            start,
                            end,
                            half: false,
                        };
                        let action = frame.action(attack).unwrap();
                        assert_eq!(frame.attack(action), Some(attack));
                    }
                }
            }
        }
        let many = Frame::symmetries(
            Grid {
                width: 18,
                height: 22,
            },
            24,
        );
        assert_eq!(many.len(), 24);
        let large = Grid {
            width: SIDE,
            height: SIDE + 1,
        };
        assert_eq!(Frame::new(large), None);
        assert_eq!(Frame::symmetries(large, 4), []);
    }

    fn step(slot: usize, direction: usize) -> usize {
        let (token, cell) = (slot / CELLS, slot % CELLS);
        let row = token / TOKEN_SIDE * PATCH + cell / PATCH;
        let column = token % TOKEN_SIDE * PATCH + cell % PATCH;
        let (row, column) = [
            (row.wrapping_sub(1), column),
            (row + 1, column),
            (row, column.wrapping_sub(1)),
            (row, column + 1),
        ][direction];
        (row / PATCH * TOKEN_SIDE + column / PATCH) * CELLS + row % PATCH * PATCH + column % PATCH
    }
}
