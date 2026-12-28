#[cfg(verus_only)]
use vstd::{
    arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse},
    prelude::*,
};

/// The dimensions of a map, whose tiles are numbered row by row.
#[cfg_attr(verus_only, verus_verify, verifier::external_derive)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Grid {
    /// The number of columns.
    pub width: usize,
    /// The number of rows.
    pub height: usize,
}

impl Grid {
    /// Returns the row and column of a tile.
    #[must_use]
    pub fn position(self, tile: usize) -> (usize, usize) {
        (tile / self.width, tile % self.width)
    }

    /// Returns the number of steps between two tiles, ignoring obstacles.
    #[must_use]
    pub fn distance(self, first: usize, second: usize) -> usize {
        let (first, second) = (self.position(first), self.position(second));
        first.0.abs_diff(second.0) + first.1.abs_diff(second.1)
    }

    /// Iterates over the tiles one step away: above, below, left, then right.
    pub fn neighbors(self, tile: usize) -> impl Iterator<Item = usize> {
        self.sides(tile).into_iter().flatten()
    }

    /// Iterates over the tile and the up to eight tiles touching it.
    pub fn surroundings(self, tile: usize) -> impl Iterator<Item = usize> {
        let (row, column) = self.position(tile);
        let columns = column.saturating_sub(1)..(column + 2).min(self.width);
        (row.saturating_sub(1)..(row + 2).min(self.height))
            .flat_map(move |row| columns.clone().map(move |column| row * self.width + column))
    }
}

#[cfg_attr(verus_only, verus_verify)]
impl Grid {
    /// Returns the number of tiles.
    #[cfg_attr(verus_only, verus_spec(size =>
        requires self.tiles() <= usize::MAX,
        ensures size == self.tiles(),
    ))]
    #[must_use]
    pub fn size(self) -> usize {
        self.width * self.height
    }

    #[cfg_attr(verus_only, verus_spec(sides =>
        requires
            tile < self.tiles() <= 0x10_0000,
        ensures
            forall|i: int| 0 <= i < 4 && (#[trigger] sides@[i]).is_some() ==> self.is_near(tile as int, sides@[i].unwrap() as int),
            forall|next: int| #[trigger] self.is_near(tile as int, next)
                ==> exists|i: int| 0 <= i < 4 && #[trigger] sides@[i] == Some(next as usize),
    ))]
    pub(crate) fn sides(self, tile: usize) -> [Option<usize>; 4] {
        proof! {
            self.is_small(tile as int);
            self.a_step_stays_in_its_row(tile as int);
        }
        let (width, size) = (self.width, self.size());
        let column = tile % width;
        let above = if tile >= width {
            Some(tile - width)
        } else {
            None
        };
        let below = if tile + width < size {
            Some(tile + width)
        } else {
            None
        };
        let left = if column > 0 { Some(tile - 1) } else { None };
        let right = if column + 1 < width {
            Some(tile + 1)
        } else {
            None
        };
        let sides = [above, below, left, right];
        proof! {
            assert forall|next: int| #[trigger] self.is_near(tile as int, next) implies
                exists|i: int| 0 <= i < 4 && #[trigger] sides@[i] == Some(next as usize) by {
                if next == tile - width {
                    assert(sides@[0] == Some(next as usize));
                } else if next == tile + width {
                    assert(sides@[1] == Some(next as usize));
                } else if next == tile - 1 {
                    assert(sides@[2] == Some(next as usize));
                } else {
                    assert(sides@[3] == Some(next as usize));
                }
            }
        }
        sides
    }
}

#[cfg(verus_only)]
verus! {

impl Grid {
    pub open spec fn tiles(self) -> int {
        self.width * self.height
    }

    /// Whether two tiles share an edge. A tile and the next one do, unless a row ends
    /// between them.
    pub open spec fn is_near(self, a: int, b: int) -> bool {
        let width = self.width as int;
        &&& 0 <= a < self.tiles() && 0 <= b < self.tiles()
        &&& {
            ||| b == a + width
            ||| a == b + width
            ||| b == a + 1 && b % width != 0
            ||| a == b + 1 && a % width != 0
        }
    }

    proof fn is_small(self, tile: int)
        requires 0 <= tile < self.tiles(),
        ensures 0 < self.width <= self.tiles(), 0 < self.height,
    {
        let (width, height) = (self.width as int, self.height as int);
        assert(width > 0 && height > 0 && width <= width * height) by (nonlinear_arith)
            requires 0 <= tile < width * height, width >= 0, height >= 0;
    }

    /// The next tile starts a row if this one ends it.
    proof fn a_step_stays_in_its_row(self, tile: int)
        requires 0 <= tile < self.tiles(),
        ensures
            (tile + 1) % self.width as int != 0 <==> tile % self.width as int + 1 < self.width,
            tile % self.width as int != 0 ==> tile >= 1,
            tile % self.width as int + 1 < self.width ==> tile + 1 < self.tiles(),
    {
        self.is_small(tile);
        let (width, height) = (self.width as int, self.height as int);
        let (row, column) = (tile / width, tile % width);
        lemma_fundamental_div_mod(tile, width);
        assert(tile == row * width + column) by (nonlinear_arith)
            requires tile == width * row + column;
        assert(0 <= row < height) by (nonlinear_arith)
            requires tile == row * width + column, 0 <= tile < width * height, 0 <= column < width;
        assert((row + 1) * width == row * width + width) by (nonlinear_arith);
        if column + 1 < width {
            lemma_fundamental_div_mod_converse(tile + 1, width, row, column + 1);
            assert((row + 1) * width <= width * height) by (nonlinear_arith)
                requires row + 1 <= height, width > 0;
        } else {
            lemma_fundamental_div_mod_converse(tile + 1, width, row + 1, 0);
        }
        if column != 0 {
            assert(row * width >= 0) by (nonlinear_arith)
                requires row >= 0, width > 0;
        }
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::Grid;

    #[test]
    fn neighborhoods_stop_at_the_edges() {
        let grid = Grid {
            width: 3,
            height: 4,
        };
        let neighbors = |tile| grid.neighbors(tile).collect::<Vec<_>>();
        assert_eq!(neighbors(4), [1, 7, 3, 5]);
        assert_eq!(neighbors(0), [3, 1]);
        assert_eq!(neighbors(11), [8, 10]);
        let surroundings = |tile| grid.surroundings(tile).collect::<Vec<_>>();
        assert_eq!(surroundings(4), [0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(surroundings(2), [1, 2, 4, 5]);
        assert_eq!(grid.distance(2, 9), 5);
    }
}
