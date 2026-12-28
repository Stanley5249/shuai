use std::collections::VecDeque;

use fastrand::Rng;
use shuai_sim::prelude::{City, Game, Grid, Setup, random_map};

/// Difficulty stages that bridge short tactical games to full 1v1 maps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Tier {
    /// Small boards (5x5..7x7) where random exploration quickly encounters combat and kills.
    Tactical = 0,
    /// Medium boards (8x8..13x13) with fog, cities, and 50-turn economy cycles.
    Medium = 1,
    /// Full generated 1v1 maps (`random_map`) matching evaluation conditions.
    Full = 2,
}

impl Tier {
    pub const ALL: [Self; 3] = [Self::Tactical, Self::Medium, Self::Full];

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Tactical => "tactical",
            Self::Medium => "medium",
            Self::Full => "full",
        }
    }

    #[must_use]
    pub fn max_turns(self) -> u32 {
        match self {
            Self::Tactical => 200,
            Self::Medium => 500,
            Self::Full => 1500,
        }
    }
}

/// Samples a tier according to training progress in `[0.0, 1.0]`.
///
/// Early rounds emphasize fast decisive tactical boards to bootstrap terminal reward signal;
/// later rounds shift to mostly full maps while keeping a small tactical refresher slice.
#[must_use]
pub fn sample_tier(progress: f32, rng: &mut Rng) -> Tier {
    let (tactical, medium) = if progress < 0.25 {
        (0.15, 0.25)
    } else if progress < 0.60 {
        (0.10, 0.15)
    } else {
        (0.05, 0.10)
    };
    let roll = rng.f32();
    if roll < tactical {
        Tier::Tactical
    } else if roll < tactical + medium {
        Tier::Medium
    } else {
        Tier::Full
    }
}

/// Builds a fresh 1v1 game for the given curriculum tier, returning the setup, warmup turns,
/// initialized game, general tiles, and turn limit.
#[must_use]
pub fn build_game(tier: Tier, rng: &mut Rng) -> (Setup, u32, Game, [usize; 2], u32) {
    let (setup, warmup) = match tier {
        Tier::Tactical => {
            let setup = small_map(rng, 5..=7, 2..=5, 0.10..=0.20, 0..=2, 8..=22);
            let warmup = if rng.f32() < 0.75 { rng.u32(4..=24) } else { 0 };
            (setup, warmup)
        }
        Tier::Medium => {
            let setup = small_map(rng, 8..=13, 5..=10, 0.15..=0.23, 2..=5, 20..=45);
            let warmup = if rng.f32() < 0.30 { rng.u32(2..=12) } else { 0 };
            (setup, warmup)
        }
        Tier::Full => {
            let mut setup = random_map(&[1, 2], rng.u64((1 << 32)..));
            // `random_map` places general 0 first and constrains general 1 away from it, pushing
            // general 1 slightly closer to edges; swap seats with 50% probability for symmetry.
            if rng.bool() {
                setup.generals.swap(0, 1);
            }
            (setup, 0)
        }
    };
    let mut game = Game::new(&setup).expect("curriculum maps are valid");
    for _ in 0..warmup {
        game.tick();
    }
    let homes = [setup.generals[0], setup.generals[1]];
    let turn_limit = game.turn() + tier.max_turns();
    (setup, warmup, game, homes, turn_limit)
}

fn small_map(
    rng: &mut Rng,
    side: std::ops::RangeInclusive<usize>,
    general_dist: std::ops::RangeInclusive<usize>,
    mountain_share: std::ops::RangeInclusive<f32>,
    cities_range: std::ops::RangeInclusive<usize>,
    city_army: std::ops::RangeInclusive<i32>,
) -> Setup {
    for _ in 0..10_000 {
        let width = rng.usize(side.clone());
        let height = rng.usize(side.clone());
        let grid = Grid { width, height };
        let tiles = grid.size();

        let home_a = rng.usize(0..tiles);
        let Some(home_b) = (0..64)
            .map(|_| rng.usize(0..tiles))
            .find(|&tile| tile != home_a && general_dist.contains(&grid.distance(home_a, tile)))
        else {
            continue;
        };

        let share =
            *mountain_share.start() + rng.f32() * (*mountain_share.end() - *mountain_share.start());
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "tile counts are small"
        )]
        let mountain_draws = (tiles as f32 * share).round() as usize;
        let mut blocked = vec![false; tiles];
        for _ in 0..mountain_draws {
            let tile = rng.usize(0..tiles);
            if tile != home_a && tile != home_b {
                blocked[tile] = true;
            }
        }

        let dist_a = bfs(grid, home_a, &blocked);
        if dist_a[home_b].is_none() {
            continue;
        }
        let dist_b = bfs(grid, home_b, &blocked);

        let want_cities = rng.usize(cities_range);
        let mut city_tiles = Vec::with_capacity(want_cities);
        if want_cities > 0 {
            let mut candidates: Vec<usize> = (0..tiles)
                .filter(|&tile| {
                    tile != home_a
                        && tile != home_b
                        && blocked[tile]
                        && dist_a[tile].is_some()
                        && dist_b[tile].is_some()
                })
                .collect();
            rng.shuffle(&mut candidates);
            for (index, &tile) in candidates.iter().enumerate() {
                if city_tiles.len() >= want_cities {
                    break;
                }
                if city_tiles.contains(&tile) {
                    continue;
                }
                let (da, db) = (dist_a[tile], dist_b[tile]);
                if da == db {
                    city_tiles.push(tile);
                } else if city_tiles.len() + 2 <= want_cities
                    && let Some(&twin) = candidates[index + 1..].iter().find(|&&other| {
                        dist_a[other] == db && dist_b[other] == da && !city_tiles.contains(&other)
                    })
                {
                    city_tiles.push(tile);
                    city_tiles.push(twin);
                }
            }
        }
        for &tile in &city_tiles {
            blocked[tile] = false;
        }
        let cities = city_tiles
            .into_iter()
            .map(|tile| City {
                tile,
                army: rng.i32(city_army.clone()),
            })
            .collect();
        let mountains = (0..tiles).filter(|&tile| blocked[tile]).collect();
        return Setup {
            grid,
            generals: vec![home_a, home_b],
            teams: vec![1, 2],
            mountains,
            cities,
            neutrals: Vec::new(),
            speed: 1.0,
        };
    }
    random_map(&[1, 2], rng.u64((1 << 32)..))
}

fn bfs(grid: Grid, start: usize, blocked: &[bool]) -> Vec<Option<usize>> {
    let mut distances = vec![None; grid.size()];
    let mut queue = VecDeque::new();
    distances[start] = Some(0);
    queue.push_back(start);
    while let Some(tile) = queue.pop_front() {
        if blocked[tile] {
            continue;
        }
        let next_dist = distances[tile].map(|d| d + 1);
        for neighbor in grid.neighbors(tile) {
            if distances[neighbor].is_none() {
                distances[neighbor] = next_dist;
                queue.push_back(neighbor);
            }
        }
    }
    distances
}

/// Average-Joe-style 5-stage generals-distance curriculum on realistic full-size boards.
///
/// Keeps real board geometry (17..23) and city/mountain density constant while smoothly expanding
/// the initial BFS distance between generals from immediate contact to full ladder distance.
pub const DISTANCE_STAGES: [(usize, usize, u32); 5] = [
    (2, 6, 300),
    (4, 8, 450),
    (6, 13, 700),
    (11, 17, 1000),
    (17, 28, 1500),
];

/// Returns the `(min_dist, max_dist, max_turns)` band for `progress in [0.0, 1.0]`.
#[must_use]
pub fn distance_stage(progress: f32) -> (usize, usize, u32) {
    let idx = if progress < 0.20 {
        0
    } else if progress < 0.40 {
        1
    } else if progress < 0.60 {
        2
    } else if progress < 0.80 {
        3
    } else {
        4
    };
    DISTANCE_STAGES[idx]
}

/// Builds a realistic-board game (from a replay `pool` if supplied, else `random_map`) whose
/// generals are repositioned to connected empty tiles at BFS distance within `[min_dist, max_dist]`.
#[must_use]
pub fn build_distance_game(
    pool: Option<&[Setup]>,
    progress: f32,
    rng: &mut Rng,
) -> (Setup, u32, Game, [usize; 2], u32, usize) {
    let (min_dist, max_dist, max_turns) = distance_stage(progress);
    let mut setup = match pool {
        Some(maps) if !maps.is_empty() => maps[rng.usize(..maps.len())].clone(),
        _ => random_map(&[1, 2], rng.u64((1 << 32)..)),
    };
    let grid = setup.grid;
    let tiles = grid.size();
    let mut blocked = vec![false; tiles];
    for &m in &setup.mountains {
        blocked[m] = true;
    }
    for c in &setup.cities {
        blocked[c.tile] = true;
    }
    let open: Vec<usize> = (0..tiles).filter(|&t| !blocked[t]).collect();
    if open.len() >= 2 {
        let mut best_pair: Option<(usize, usize)> = None;
        for _ in 0..24 {
            let a = open[rng.usize(..open.len())];
            let dists = bfs(grid, a, &blocked);
            let candidates: Vec<usize> = open
                .iter()
                .copied()
                .filter(|&b| {
                    b != a
                        && dists[b].is_some_and(|d| d >= min_dist && d <= max_dist)
                })
                .collect();
            if !candidates.is_empty() {
                let b = candidates[rng.usize(..candidates.len())];
                best_pair = Some((a, b));
                break;
            }
        }
        if let Some((a, b)) = best_pair {
            setup.generals = if rng.bool() { vec![a, b] } else { vec![b, a] };
            setup.neutrals.retain(|n| n.tile != a && n.tile != b);
        } else if rng.bool() {
            setup.generals.swap(0, 1);
        }
    } else if rng.bool() {
        setup.generals.swap(0, 1);
    }
    let warmup = if min_dist <= 6 { rng.u32(0..=8) } else { 0 };
    let mut game = Game::new(&setup).expect("distance curriculum map is valid");
    for _ in 0..warmup {
        game.tick();
    }
    let homes = [setup.generals[0], setup.generals[1]];
    let turn_limit = game.turn() + max_turns;
    (setup, warmup, game, homes, turn_limit, min_dist)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seat::Seat;

    #[test]
    fn distance_curriculum_places_generals_within_stage_band() {
        let mut rng = Rng::with_seed(99);
        for &progress in &[0.0, 0.25, 0.45, 0.65, 0.9] {
            let (min_d, max_d, _) = distance_stage(progress);
            let (setup, _, game, homes, _, reported_min) = build_distance_game(None, progress, &mut rng);
            assert_eq!(reported_min, min_d);
            assert_eq!(game.player_count(), 2);
            let mut blocked = vec![false; setup.grid.size()];
            for &m in &setup.mountains {
                blocked[m] = true;
            }
            for c in &setup.cities {
                blocked[c.tile] = true;
            }
            let d = bfs(setup.grid, homes[0], &blocked)[homes[1]].unwrap();
            assert!(
                (min_d..=max_d).contains(&d),
                "progress={progress} d={d} not in {min_d}..={max_d}"
            );
        }
    }

    #[test]
    fn curriculum_generates_valid_connected_games_for_every_tier() {
        let mut rng = Rng::with_seed(42);
        for tier in Tier::ALL {
            for _ in 0..100 {
                let (_, _, game, homes, limit) = build_game(tier, &mut rng);
                assert!(limit > game.turn());
                assert_eq!(game.player_count(), 2);
                assert_ne!(homes[0], homes[1]);
                let seat0 = Seat::new(&game, 0, &mut rng);
                let seat1 = Seat::new(&game, 1, &mut rng);
                assert_ne!(seat0.actions(), [] as [u16; 0]);
                assert_ne!(seat1.actions(), [] as [u16; 0]);
            }
        }
    }
}
