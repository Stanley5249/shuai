use fastrand::Rng;

use crate::grid::Grid;
use crate::setup::{City, Setup, check_teams};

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

/// Generates a playable 1v1 map on spanning-tree terrain ([`connected_mountains`]).
///
/// Mountains are the leaves of a random spanning tree, leaving corridors, detours, and
/// chokepoints while mathematically guaranteeing every open tile forms a single connected
/// component. Generals are placed at least `12` steps apart in Manhattan distance, and
/// neutral cities replace up to `8` mountain leaves.
///
/// # Panics
/// Panics unless `teams` has exactly two players on different teams.
#[must_use]
pub fn spanning_tree_map(teams: &[u8], seed: u64) -> Setup {
    assert_eq!(teams.len(), 2, "spanning_tree_map only supports 1v1 duels");
    check_teams(teams).expect("the caller passes two distinct teams");
    let mut rng = Rng::with_seed(seed);
    for attempt in 0..10_000_u64 {
        let width = rng.usize(18..=22);
        let height = rng.usize(18..=22);
        let grid = Grid { width, height };
        let size = grid.size();
        let mountains_list =
            connected_mountains(grid, seed.wrapping_add(attempt.wrapping_mul(0x9E37_79B9)))
                .expect("18..=22 grids are valid");
        let mut is_mountain = vec![false; size];
        for &tile in &mountains_list {
            is_mountain[tile] = true;
        }
        let open: Vec<usize> = (0..size).filter(|&tile| !is_mountain[tile]).collect();
        if open.len() < 40 {
            continue;
        }
        let first = open[rng.usize(..open.len())];
        let Some(second) = (0..128)
            .map(|_| open[rng.usize(..open.len())])
            .find(|&tile| tile != first && grid.distance(first, tile) >= 12)
        else {
            continue;
        };
        let mut city_sites = mountains_list;
        rng.shuffle(&mut city_sites);
        let mut cities = Vec::with_capacity(8);
        for &tile in city_sites.iter().take(8) {
            is_mountain[tile] = false;
            cities.push(City {
                tile,
                army: rng.i32(40..=50),
            });
        }
        let mountains = (0..size).filter(|&tile| is_mountain[tile]).collect();
        return Setup {
            grid,
            generals: vec![first, second],
            teams: teams.to_vec(),
            mountains,
            cities,
            neutrals: Vec::new(),
            speed: 1.0,
        };
    }
    panic!("spanning_tree_map failed to place generals");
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
    use crate::game::Game;

    #[test]
    fn fixed_weights_select_mst_leaves() {
        // The first three edges form 0-1-3-2, whose leaves are 0 and 2.
        let mut edges = [(1, 0, 1), (4, 0, 2), (3, 2, 3), (2, 1, 3)];
        assert_eq!(tree_degrees(4, &mut edges), [1, 2, 1, 2]);
    }

    #[test]
    fn spanning_tree_map_generates_connected_playable_duels() {
        for seed in 0..20 {
            let setup = spanning_tree_map(&[1, 2], seed);
            assert_eq!(setup.generals.len(), 2);
            assert!(setup.grid.distance(setup.generals[0], setup.generals[1]) >= 12);
            assert_ne!(setup.mountains, [] as [usize; 0]);
            assert_eq!(spanning_tree_map(&[1, 2], seed), setup);
            Game::new(&setup).unwrap();
        }
    }
}
