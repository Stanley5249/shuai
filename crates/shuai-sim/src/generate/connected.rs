use fastrand::Rng;

use crate::grid::Grid;

/// Returns mountain indices that leave a nonempty connected region.
///
/// Kruskal's algorithm builds a minimum spanning tree on random edge weights.
/// Leaves become mountains. The remaining tiles keep every grid adjacency.
/// On a grid with one or two tiles, only tile zero stays open.
///
/// Returns `None` for empty grids or dimensions outside the simulator's grid bounds.
#[must_use]
pub fn connected_mountains(grid: Grid, seed: u64) -> Option<Vec<usize>> {
    let Grid { width, height } = grid;
    let size = width.checked_mul(height)?;
    if !(1..=0x10_0000).contains(&size) {
        return None;
    }
    let mut rng = Rng::with_seed(seed);
    let mut edges = Vec::new();
    for row in 0..height {
        for column in 0..width {
            let vertex = row * width + column;
            if column + 1 < width {
                edges.push((rng.u64(..), vertex, vertex + 1));
            }
            if row + 1 < height {
                edges.push((rng.u64(..), vertex, vertex + width));
            }
        }
    }
    let degree = tree_degrees(size, &mut edges);
    Some(
        (0..size)
            .filter(|&tile| {
                if size <= 2 {
                    tile != 0
                } else {
                    degree[tile] <= 1
                }
            })
            .collect(),
    )
}

fn tree_degrees(size: usize, edges: &mut [(u64, usize, usize)]) -> Vec<usize> {
    edges.sort_unstable();
    let mut parent: Vec<_> = (0..size).collect();
    let mut degree = vec![0; size];
    for &(_, first, second) in edges.iter() {
        let first_root = root(&mut parent, first);
        let second_root = root(&mut parent, second);
        if first_root != second_root {
            parent[first_root] = second_root;
            degree[first] += 1;
            degree[second] += 1;
        }
    }
    degree
}

fn root(parent: &mut [usize], mut vertex: usize) -> usize {
    while parent[vertex] != vertex {
        parent[vertex] = parent[parent[vertex]];
        vertex = parent[vertex];
    }
    vertex
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_weights_select_mst_leaves() {
        // The first three edges form 0-1-3-2, whose leaves are 0 and 2.
        let mut edges = [(1, 0, 1), (4, 0, 2), (3, 2, 3), (2, 1, 3)];
        assert_eq!(tree_degrees(4, &mut edges), [1, 2, 1, 2]);
    }
}
