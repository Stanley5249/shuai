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

        let want_cities = rng.usize(cities_range.clone());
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seat::Seat;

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
