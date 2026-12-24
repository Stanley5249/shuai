/// The dimensions of a map, whose tiles are numbered row by row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    /// The number of columns.
    pub width: usize,
    /// The number of rows.
    pub height: usize,
}

impl Grid {
    /// Returns the number of tiles.
    #[must_use]
    pub fn size(self) -> usize {
        self.width * self.height
    }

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
        let column = tile % self.width;
        [
            tile.checked_sub(self.width),
            Some(tile + self.width).filter(|&below| below < self.size()),
            (column > 0).then(|| tile - 1),
            (column + 1 < self.width).then(|| tile + 1),
        ]
        .into_iter()
        .flatten()
    }

    /// Iterates over the tile and the up to eight tiles touching it.
    pub fn surroundings(self, tile: usize) -> impl Iterator<Item = usize> {
        let (row, column) = self.position(tile);
        let columns = column.saturating_sub(1)..(column + 2).min(self.width);
        (row.saturating_sub(1)..(row + 2).min(self.height))
            .flat_map(move |row| columns.clone().map(move |column| row * self.width + column))
    }
}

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
