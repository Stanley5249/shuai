//! Random maps in the style of the live server's.

use std::collections::VecDeque;

use fastrand::Rng;

use crate::grid::Grid;
use crate::setup::{City, Setup, check_teams};

/// Enemy generals are farther apart than this, and more so with fewer than eight teams.
const ENEMY_DISTANCE: f64 = 9.0;
/// Allied generals are at least and at most this far apart.
const ALLY_DISTANCE: std::ops::RangeInclusive<usize> = 4..=8;
/// Each general has a city within this distance, in games of up to
/// [`CLOSE_CITY_PLAYERS`].
const CLOSE_CITY: usize = 6;
const CLOSE_CITY_PLAYERS: usize = 8;
/// How far to look around a general when judging how open its surroundings are.
const OPENNESS_DEPTH: usize = 15;
/// The least openness of one duelist's surroundings relative to the other's.
const DUEL_FAIRNESS: f64 = 0.9;

/// Generates a map with the same sizes, densities and spawn rules as a ladder game.
///
/// The map depends only on `teams` and `seed`. Cities replace mountains, so they may
/// block a way, but every general can reach the others without taking one. In a game of
/// two teams, most cities come in pairs that are equally far from both sides.
///
/// # Panics
/// Panics unless there are 2 to 16 players on at least two teams, or if a team is so
/// large that its generals never fit.
#[must_use]
pub fn random_map(teams: &[u8], seed: u64) -> Setup {
    check_teams(teams).expect("the caller passes teams that can play");
    let mut rng = Rng::with_seed(seed);
    (0..100_000)
        .find_map(|_| Generator::new(&mut rng, teams).generate())
        .expect("the teams fit on a map")
}

struct Generator<'a> {
    rng: &'a mut Rng,
    teams: &'a [u8],
    grid: Grid,
    /// Mountains, and the tiles where cities can go.
    blocked: Vec<bool>,
    city_count: usize,
    enemy_distance: usize,
}

impl<'a> Generator<'a> {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        reason = "a map has at most a few thousand tiles"
    )]
    fn new(rng: &'a mut Rng, teams: &'a [u8]) -> Self {
        let players = teams.len() as f64;
        let base = 16.0 + players.min(8.0) + 0.5 * (players - 6.0).max(0.0);
        let mut side = || (base + rng.f64().powi(2) * (4.0 + players / 2.0)).round() as usize;
        let grid = Grid {
            width: side(),
            height: side(),
        };
        let city_count = 5.0 + players * (2.0 + rng.f64());
        let mountains = grid.size() as f64 * (0.2 + 0.08 * rng.f64()) + city_count;
        let mut blocked = vec![false; grid.size()];
        // Tiles can repeat, as on the server, so there are fewer mountains than draws.
        for _ in 0..mountains.round() as usize {
            blocked[index_below(rng, grid.size())] = true;
        }
        let team_count = sorted_teams(teams).len() as f64;
        Self {
            rng,
            teams,
            grid,
            blocked,
            city_count: city_count.round() as usize,
            enemy_distance: (ENEMY_DISTANCE * (1.8 - 0.1 * team_count).max(1.0)) as usize,
        }
    }

    /// Returns `None` when this terrain does not suit the players.
    fn generate(mut self) -> Option<Setup> {
        let generals = self.place_generals()?;
        // Cities stand where mountains were, so they never cut a way.
        let distances = self.distances(&generals[..1]);
        if (generals.iter()).any(|&general| distances[general].is_none()) {
            return None;
        }
        let cities = self.place_cities(&generals)?;
        for city in &cities {
            self.blocked[city.tile] = false;
        }
        Some(Setup {
            grid: self.grid,
            generals,
            teams: self.teams.to_vec(),
            mountains: (0..self.grid.size())
                .filter(|&tile| self.blocked[tile])
                .collect(),
            cities,
            neutrals: Vec::new(),
            speed: 1.0,
        })
    }

    fn place_generals(&mut self) -> Option<Vec<usize>> {
        let mut generals: Vec<usize> = Vec::with_capacity(self.teams.len());
        for (player, &team) in self.teams.iter().enumerate() {
            let general = (0..200).find_map(|_| {
                let tile = index_below(self.rng, self.grid.size());
                let mut allies = 0;
                let mut close_allies = 0;
                let apart = generals
                    .iter()
                    .zip(self.teams)
                    .all(|(&other, &other_team)| {
                        let distance = self.grid.distance(tile, other);
                        if team == other_team {
                            allies += 1;
                            close_allies += usize::from(ALLY_DISTANCE.contains(&distance));
                            distance >= *ALLY_DISTANCE.start()
                        } else {
                            distance > self.enemy_distance
                        }
                    });
                let open = !self.blocked[tile]
                    && (self.grid.neighbors(tile)).any(|neighbor| !self.blocked[neighbor]);
                (open && apart && (allies == 0 || close_allies > 0)).then_some(tile)
            })?;
            debug_assert_eq!(generals.len(), player);
            generals.push(general);
        }
        if let [first, second] = generals[..] {
            let (first, second) = (self.openness(first), self.openness(second));
            if first.min(second) < DUEL_FAIRNESS * first.max(second) {
                return None;
            }
        }
        Some(generals)
    }

    /// Scores how much land is near a tile, where closer land counts for more.
    fn openness(&self, tile: usize) -> f64 {
        let mut rings = [0_u32; OPENNESS_DEPTH];
        for distance in self.distances(&[tile]).into_iter().flatten() {
            if let Some(ring) = rings.get_mut(distance) {
                *ring += 1;
            }
        }
        let mut weight = 1.0;
        (rings.iter().enumerate().skip(1)).fold(0.0, |score, (distance, &tiles)| {
            let ring = weight * f64::from(tiles);
            weight /= if distance < 7 { 1.18 } else { 1.1 };
            weight /= if distance < 5 { 1.6 } else { 1.0 };
            score + ring
        })
    }

    /// Returns the steps from the nearest source to each open or blocked tile it reaches.
    ///
    /// Ways end at blocked tiles instead of passing through them.
    fn distances(&self, sources: &[usize]) -> Vec<Option<usize>> {
        let mut distances = vec![None; self.grid.size()];
        let mut queue: VecDeque<usize> = sources.iter().copied().collect();
        for &source in sources {
            distances[source] = Some(0);
        }
        while let Some(tile) = queue.pop_front() {
            if self.blocked[tile] {
                continue;
            }
            for neighbor in self.grid.neighbors(tile) {
                if distances[neighbor].is_none() {
                    distances[neighbor] = distances[tile].map(|distance| distance + 1);
                    queue.push_back(neighbor);
                }
            }
        }
        distances
    }

    /// Turns some of the blocked tiles into cities, or returns `None` if a general has
    /// no city nearby.
    fn place_cities(&mut self, generals: &[usize]) -> Option<Vec<City>> {
        let mut sites: Vec<usize> = (0..self.grid.size())
            .filter(|&tile| self.blocked[tile])
            .collect();
        for last in 1..sites.len() {
            sites.swap(last, index_below(self.rng, last + 1));
        }
        let tiles = if let [first, second] = sorted_teams(self.teams)[..] {
            let distances = [first, second].map(|side| {
                let allies = generals.iter().zip(self.teams);
                let allies = allies.filter(|&(_, &team)| team == side);
                self.distances(&allies.map(|(&general, _)| general).collect::<Vec<_>>())
            });
            self.mirrored_sites(&sites, &distances)
        } else {
            sites.truncate(self.city_count);
            sites
        };
        let near = |general: usize| {
            (tiles.iter()).any(|&tile| self.grid.distance(tile, general) <= CLOSE_CITY)
        };
        if generals.len() <= CLOSE_CITY_PLAYERS && !generals.iter().all(|&general| near(general)) {
            return None;
        }
        Some(
            (tiles.into_iter())
                .map(|tile| City {
                    tile,
                    army: self.rng.i32(40..=50),
                })
                .collect(),
        )
    }

    /// Picks sites so that for each city near one side, another is as near to the other.
    fn mirrored_sites(&self, sites: &[usize], distances: &[Vec<Option<usize>>; 2]) -> Vec<usize> {
        let steps_from = |tile: usize| Some((distances[0][tile]?, distances[1][tile]?));
        let mut chosen: Vec<usize> = Vec::new();
        for (position, &site) in sites.iter().enumerate() {
            if chosen.len() >= self.city_count {
                break;
            }
            let Some((near, far)) = steps_from(site).filter(|_| !chosen.contains(&site)) else {
                continue;
            };
            if near == far {
                chosen.push(site);
                continue;
            }
            let twin = sites[position + 1..]
                .iter()
                .find(|&&twin| steps_from(twin) == Some((far, near)) && !chosen.contains(&twin));
            if let Some(&twin) = twin {
                chosen.extend([site, twin]);
            }
        }
        chosen
    }
}

/// Draws an index below `length`.
///
/// `Rng::usize` gives other numbers on 32-bit targets, so a seed would name another game in
/// WebAssembly.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the result is below a `usize`"
)]
pub(crate) fn index_below(rng: &mut Rng, length: usize) -> usize {
    rng.u64(..length as u64) as usize
}

fn sorted_teams(teams: &[u8]) -> Vec<u8> {
    let mut teams = teams.to_vec();
    teams.sort_unstable();
    teams.dedup();
    teams
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::Game;

    /// The web tests compare WebAssembly with the same file.
    #[test]
    fn a_seed_names_one_map_on_every_target() {
        let map = include_str!("../tests/fixtures/seed_7.txt");
        assert_eq!(
            random_map(&[1, 2], 7).to_string().trim_end(),
            map.trim_end()
        );
    }

    /// Another map for a seed would change every result that names it.
    #[test]
    fn a_change_of_the_generator_does_not_go_unnoticed() {
        let free_for_all: Vec<u8> = (0..9).collect();
        let sum = |teams: &[u8]| {
            let maps: String = (0..40)
                .map(|seed| random_map(teams, seed).to_string())
                .collect();
            (maps.bytes()).fold(0_u32, |sum, byte| {
                sum.wrapping_mul(31).wrapping_add(byte.into())
            })
        };
        let sums = [&[1, 2][..], &[2, 1, 1, 2, 2], &[1, 2, 2, 3], &free_for_all].map(sum);
        assert_eq!(
            sums,
            [2_504_551_276, 4_121_171_291, 3_027_234_862, 2_396_007_378]
        );
    }

    #[test]
    fn maps_can_start_a_game_and_repeat_by_seed() {
        let free_for_all: Vec<u8> = (0..16).collect();
        for teams in [
            &[0, 1][..],
            &[0, 0, 1, 1],
            &[0, 0, 0, 1, 1, 2],
            &free_for_all[..8],
            &free_for_all,
        ] {
            for seed in 0..20 {
                let map = random_map(teams, seed);
                assert_eq!(random_map(teams, seed), map);
                Game::new(&map).unwrap();
                for (player, &general) in map.generals.iter().enumerate() {
                    let distance = |other: &usize| map.grid.distance(general, *other);
                    let closest_enemy = (map.generals.iter().zip(teams))
                        .filter(|&(_, team)| *team != teams[player])
                        .map(|(other, _)| distance(other))
                        .min();
                    assert!(closest_enemy.unwrap() > 9, "seed {seed}");
                    let allies = (map.generals.iter().zip(teams).enumerate())
                        .filter(|&(other, (_, team))| other != player && *team == teams[player])
                        .map(|(_, (other, _))| distance(other));
                    let allies: Vec<usize> = allies.collect();
                    let is_close = allies.iter().any(|steps| (4..=8).contains(steps));
                    assert!(allies.iter().all(|&steps| steps >= 4), "seed {seed}");
                    assert!(is_close || allies.is_empty(), "seed {seed}");
                    let has_city = map.cities.iter().any(|city| distance(&city.tile) <= 6);
                    assert!(has_city || teams.len() > 8, "seed {seed}");
                }
            }
        }
    }
}
