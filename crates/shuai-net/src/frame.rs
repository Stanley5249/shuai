use fastrand::Rng;
use shuai_sim::prelude::{Attack, Grid};

use crate::{CELLS, CHANNELS, INPUTS, PATCH, SIDE};

/// Fast-path token grid dimension along one side (`24 / 3 = 8`).
pub const FAST_TOKEN_SIDE: usize = SIDE / PATCH;

/// Sentinel for a missing neighbor in precomputed adjacency tables.
const NO_TILE: u16 = u16::MAX;

/// Where a map lies on the network's token grid, and how it is turned.
///
/// Maps up to `24x24` use the exact `8x8 = 64` token fast path. Larger maps (such as
/// `32x32` or `50x50+`) scale dynamically to `ceil(H / 3) x ceil(W / 3)` tokens without
/// fixed large-board padding.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    grid: Grid,
    token_rows: usize,
    token_cols: usize,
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
    /// Places a map in the top-left corner of the fast `24x24` board when it fits, or on
    /// the smallest `PATCH`-aligned token grid that holds it.
    ///
    /// Returns `None` only for empty grids or maps whose action space exceeds `u16::MAX`
    /// (above `90x90` tiles).
    #[must_use]
    pub fn new(grid: Grid) -> Option<Self> {
        if grid.width == 0 || grid.height == 0 {
            return None;
        }
        let (token_rows, token_cols) = token_grid_for(grid.height, grid.width);
        let actions = token_rows
            .checked_mul(token_cols)?
            .checked_mul(CELLS)?
            .checked_mul(8)?;
        if actions > usize::from(u16::MAX) {
            return None;
        }
        Some(Self::place(
            grid,
            [false; 3],
            (0, 0),
            token_rows,
            token_cols,
        ))
    }

    /// Returns up to `count` symmetry/shift frames for multi-view test-time averaging.
    ///
    /// Always starts with the canonical [`Frame::new`] layout. On fast `24x24` boards, adds
    /// horizontal mirror, clockwise 90-degree rotation, and a 1-tile shift (or 180-degree
    /// rotation on exact `24x24` maps) so all views share the `8x8` token grid and pack into
    /// a single batched forward pass. More views are random turns and shifts. Larger boards
    /// return only the canonical frame.
    #[must_use]
    pub fn symmetries(grid: Grid, count: usize) -> Vec<Self> {
        let Some(canonical) = Self::new(grid) else {
            return Vec::new();
        };
        if count <= 1 || !canonical.is_fast_board() {
            return vec![canonical];
        }
        let mut frames = Vec::with_capacity(count);
        frames.push(canonical);
        if frames.len() < count {
            frames.push(Self::place(
                grid,
                [false, false, true],
                (0, 0),
                FAST_TOKEN_SIDE,
                FAST_TOKEN_SIDE,
            ));
        }
        if frames.len() < count {
            frames.push(Self::place(
                grid,
                [true, false, true],
                (0, 0),
                FAST_TOKEN_SIDE,
                FAST_TOKEN_SIDE,
            ));
        }
        if frames.len() < count {
            let (turns, corner) = if grid.width < SIDE {
                ([false, false, false], (0, 1))
            } else if grid.height < SIDE {
                ([false, false, false], (1, 0))
            } else {
                ([false, true, true], (0, 0))
            };
            frames.push(Self::place(
                grid,
                turns,
                corner,
                FAST_TOKEN_SIDE,
                FAST_TOKEN_SIDE,
            ));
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

    /// Turns a map at random and places it anywhere on its token board.
    ///
    /// # Panics
    /// Panics if the map is empty or too large for `u16` action codes.
    #[must_use]
    pub fn random(grid: Grid, rng: &mut Rng) -> Self {
        assert!(grid.width > 0 && grid.height > 0, "map must be non-empty");
        let turns = [rng.bool(), rng.bool(), rng.bool()];
        let (height, width) = turned_size(grid, turns[0]);
        let (token_rows, token_cols) = token_grid_for(height, width);
        let board_h = token_rows * PATCH;
        let board_w = token_cols * PATCH;
        let mut start = |board: usize, size: usize| usize::from(rng.u8(..)) % (board - size + 1);
        let corner = (start(board_h, height), start(board_w, width));
        Self::place(grid, turns, corner, token_rows, token_cols)
    }

    fn place(
        grid: Grid,
        turns: [bool; 3],
        corner: (usize, usize),
        token_rows: usize,
        token_cols: usize,
    ) -> Self {
        let [transposed, upside_down, mirrored] = turns;
        let (height, width) = turned_size(grid, transposed);
        let board_h = token_rows * PATCH;
        let board_w = token_cols * PATCH;
        assert!(
            height + corner.0 <= board_h && width + corner.1 <= board_w,
            "the map fits on the token board"
        );
        let mut tiles = vec![None; token_rows * token_cols * CELLS];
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
                let token = row / PATCH * token_cols + column / PATCH;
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
            token_rows,
            token_cols,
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

    /// Returns `(token_rows, token_cols)` for this frame (`(8, 8)` on the `24x24` fast path).
    #[must_use]
    pub fn token_grid(&self) -> (usize, usize) {
        (self.token_rows, self.token_cols)
    }

    /// Returns the number of tokens (`token_rows * token_cols`, 64 on `24x24`).
    #[must_use]
    pub fn tokens(&self) -> usize {
        self.token_rows * self.token_cols
    }

    /// Returns whether this frame uses the fast `24x24` (`8x8` tokens) layout.
    #[must_use]
    pub fn is_fast_board(&self) -> bool {
        self.token_rows == FAST_TOKEN_SIDE && self.token_cols == FAST_TOKEN_SIDE
    }

    /// Returns the pass action code for this frame (`tokens * CELLS * 8`).
    #[must_use]
    pub fn pass_action(&self) -> usize {
        self.tokens() * CELLS * 8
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

fn token_grid_for(height: usize, width: usize) -> (usize, usize) {
    if height <= SIDE && width <= SIDE {
        (FAST_TOKEN_SIDE, FAST_TOKEN_SIDE)
    } else {
        (height.div_ceil(PATCH), width.div_ceil(PATCH))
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
            assert!(frame.is_fast_board());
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
                    assert_eq!(
                        step(frame.slot(start), direction, frame.token_cols),
                        frame.slot(end)
                    );
                }
            }
        }
    }

    #[test]
    fn large_boards_scale_dynamically_beyond_24x24() {
        for (width, height, exp_rows, exp_cols) in [
            (24, 24, 8, 8),
            (32, 32, 11, 11),
            (50, 50, 17, 17),
            (54, 48, 16, 18),
        ] {
            let grid = Grid { width, height };
            let frame = Frame::new(grid).expect("supported board size");
            assert_eq!(frame.token_grid(), (exp_rows, exp_cols));
            assert_eq!(frame.tokens(), exp_rows * exp_cols);
            assert_eq!(frame.attack(frame.pass_action()), None);
            for start in [0, grid.size() / 2, grid.size() - 1] {
                for end in grid.neighbors(start) {
                    let attack = Attack {
                        start,
                        end,
                        half: true,
                    };
                    let action = frame.action(attack).unwrap();
                    assert!(action < frame.pass_action());
                    assert_eq!(frame.attack(action), Some(attack));
                    let direction = action / 2 % 4;
                    assert_eq!(
                        step(frame.slot(start), direction, frame.token_cols),
                        frame.slot(end)
                    );
                }
            }
        }
    }

    #[test]
    fn symmetries_produce_four_fast_frames_that_round_trip_moves() {
        for (width, height) in [(18, 22), (24, 24)] {
            let grid = Grid { width, height };
            let frames = Frame::symmetries(grid, 4);
            assert_eq!(frames.len(), 4);
            for frame in &frames {
                assert!(frame.is_fast_board());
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
        let large = Frame::symmetries(
            Grid {
                width: 32,
                height: 32,
            },
            4,
        );
        assert_eq!(large.len(), 1);
    }

    fn step(slot: usize, direction: usize, token_cols: usize) -> usize {
        let (token, cell) = (slot / CELLS, slot % CELLS);
        let row = token / token_cols * PATCH + cell / PATCH;
        let column = token % token_cols * PATCH + cell % PATCH;
        let (row, column) = [
            (row.wrapping_sub(1), column),
            (row + 1, column),
            (row, column.wrapping_sub(1)),
            (row, column + 1),
        ][direction];
        (row / PATCH * token_cols + column / PATCH) * CELLS + row % PATCH * PATCH + column % PATCH
    }
}
