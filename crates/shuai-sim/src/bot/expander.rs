use std::collections::VecDeque;

use crate::game::Attack;
use crate::view::{Terrain, View};

/// Moves the army that captures the most, or else walks toward land to capture.
///
/// It neither plans nor remembers, so it is the baseline that other bots should beat.
#[must_use]
pub fn expander(view: &View) -> Option<Attack> {
    capture(view).or_else(|| approach(view))
}

/// Returns the best move that takes a tile now.
fn capture(view: &View) -> Option<Attack> {
    let mut best = None;
    for start in movable(view) {
        for end in view.grid.neighbors(start) {
            if view.armies[start] - 1 <= view.armies[end] {
                continue;
            }
            let value = match view.terrain[end] {
                Terrain::Player(_) if view.is_mine(end) => continue,
                Terrain::Player(_) if view.generals.contains(&Some(end)) => 4,
                Terrain::Player(_) => 3,
                Terrain::Empty if view.cities.contains(&end) => 2,
                Terrain::Empty => 1,
                _ => continue,
            };
            let candidate = (value, view.armies[start], start, end);
            best = best.max(Some(candidate));
        }
    }
    best.map(|(_, _, start, end)| Attack {
        start,
        end,
        half: false,
    })
}

/// Moves the largest army toward the nearest open land that is not the viewer's.
fn approach(view: &View) -> Option<Attack> {
    let mut next = vec![None; view.grid.size()];
    let mut queue = VecDeque::new();
    for (tile, terrain) in view.terrain.iter().enumerate() {
        let open = matches!(terrain, Terrain::Empty | Terrain::Fog | Terrain::Player(_));
        if open && !view.is_mine(tile) && !view.cities.contains(&tile) {
            next[tile] = Some(tile);
            queue.push_back(tile);
        }
    }
    while let Some(tile) = queue.pop_front() {
        for neighbor in view.grid.neighbors(tile) {
            if view.is_mine(neighbor) && next[neighbor].is_none() {
                next[neighbor] = Some(tile);
                queue.push_back(neighbor);
            }
        }
    }
    let start = movable(view).max_by_key(|&tile| view.armies[tile])?;
    next[start].map(|end| Attack {
        start,
        end,
        half: false,
    })
}

fn movable(view: &View) -> impl Iterator<Item = usize> {
    (0..view.grid.size()).filter(|&tile| view.is_mine(tile) && view.armies[tile] > 1)
}
