use std::cmp::Ordering;
use std::collections::BinaryHeap;

use fastrand::Rng;
use shuai_sim::prelude::{Game, Terrain};

use crate::{Answer, CELLS, Frame, Observer};

/// Share of a patch's hidden army that stands on one tile, because players gather it.
const STACKED: f32 = 0.7;
/// How far the army of a patch strays from the estimate, as the spread of its logarithm.
const ARMY_SPREAD: f32 = 0.5;

/// Guesses at what the fog hides, to play positions forward.
///
/// The leaderboard gives the opponent's land and army exactly, and the network estimates where
/// they are. Each sample is one complete position that agrees with both.
pub struct Belief<'a> {
    observer: &'a Observer,
    /// The tiles that may hold the opponent's general, with cumulative chances.
    homes: Vec<(usize, f32)>,
    /// The log odds that the opponent owns each tile.
    owned: Vec<f32>,
    /// The estimated army of the opponent around each tile.
    army: Vec<f32>,
    /// True when `army` carries per-tile super-resolved densities rather than patch constants.
    per_tile_army: bool,
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "armies and land are small, and the estimates are not negative"
)]
impl<'a> Belief<'a> {
    /// Reads the estimates from the network's outputs for what `observer` sees.
    ///
    /// Returns `None` if no tile can hold the opponent's general.
    #[must_use]
    pub fn new(observer: &'a Observer, outputs: &[f32]) -> Option<Self> {
        let answer = Answer::new(outputs);
        let frame = observer.frame();
        let size = frame.grid().size();
        let mut hiding: Vec<usize> = (0..size)
            .filter(|&tile| observer.may_hide_general(tile))
            .collect();
        // Maps always join the generals without a city on the way.
        let is_joined = observer.joined_land();
        if hiding.iter().any(|&tile| is_joined[tile]) {
            hiding.retain(|&tile| is_joined[tile]);
        }
        let logit = |tile: usize| answer.general(frame.slot(tile));
        let most = (hiding.iter().map(|&tile| logit(tile)))
            .filter(|x| x.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        let homes: Vec<(usize, f32)> = (hiding.iter())
            .map(|&tile| {
                let raw = logit(tile);
                let w = if most.is_finite() && raw.is_finite() {
                    (raw - most).exp()
                } else if !most.is_finite() {
                    1.0
                } else {
                    0.0
                };
                sum += w;
                (tile, sum)
            })
            .collect();
        (!homes.is_empty()).then(|| Self {
            observer,
            homes,
            owned: (0..size)
                .map(|tile| answer.enemy_land(frame.slot(tile)))
                .collect(),
            army: (0..size)
                .map(|tile| {
                    (8.0 * answer.enemy_army_patch(frame.slot(tile) / CELLS))
                        .clamp(0.0, 9.0)
                        .exp_m1()
                })
                .collect(),
            per_tile_army: false,
        })
    }

    /// Combines multiple shifted/dihedral views into one super-resolved belief over hidden tiles.
    ///
    /// Averages softmax general probabilities, `enemy_land` logits, and per-tile `expm1`
    /// enemy-army densities across `frames` and their matching `outputs`.
    #[must_use]
    pub fn from_multi_view(
        observer: &'a Observer,
        frames: &[Frame],
        outputs: &[&[f32]],
    ) -> Option<Self> {
        if frames.is_empty() || frames.len() != outputs.len() {
            return None;
        }
        if frames.len() == 1 && frames[0] == *observer.frame() {
            return Self::new(observer, outputs[0]);
        }
        let size = observer.frame().grid().size();
        let mut hiding: Vec<usize> = (0..size)
            .filter(|&tile| observer.may_hide_general(tile))
            .collect();
        let is_joined = observer.joined_land();
        if hiding.iter().any(|&tile| is_joined[tile]) {
            hiding.retain(|&tile| is_joined[tile]);
        }
        if hiding.is_empty() {
            return None;
        }
        let inv_k = 1.0 / frames.len() as f32;
        let mut avg_home = vec![0.0_f32; hiding.len()];
        let mut avg_owned = vec![0.0_f32; size];
        let mut avg_army = vec![0.0_f32; size];
        for (frame, out) in frames.iter().zip(outputs) {
            let answer = Answer::new(out);
            let most = hiding
                .iter()
                .map(|&tile| answer.general(frame.slot(tile)))
                .filter(|x| x.is_finite())
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0_f32;
            let exps: Vec<f32> = hiding
                .iter()
                .map(|&tile| {
                    let raw = answer.general(frame.slot(tile));
                    let e = if most.is_finite() && raw.is_finite() {
                        (raw - most).exp()
                    } else if !most.is_finite() {
                        1.0
                    } else {
                        0.0
                    };
                    sum += e;
                    e
                })
                .collect();
            let norm = sum.max(1e-12);
            for (dst, e) in avg_home.iter_mut().zip(exps) {
                *dst += (e / norm) * inv_k;
            }
            for tile in 0..size {
                let slot = frame.slot(tile);
                avg_owned[tile] += answer.enemy_land(slot) * inv_k;
                let patch_army = (8.0 * answer.enemy_army_patch(slot / CELLS))
                    .clamp(0.0, 9.0)
                    .exp_m1();
                avg_army[tile] += patch_army * inv_k;
            }
        }
        let mut cum = 0.0_f32;
        let homes: Vec<(usize, f32)> = hiding
            .into_iter()
            .zip(avg_home)
            .map(|(tile, p)| {
                cum += p;
                (tile, cum)
            })
            .collect();
        Some(Self {
            observer,
            homes,
            owned: avg_owned,
            army: avg_army,
            per_tile_army: true,
        })
    }

    /// Draws a complete position, and what the opponent knows in it.
    ///
    /// # Panics
    /// Panics if the observer has never seen a leaderboard.
    #[must_use]
    pub fn sample(&self, rng: &mut Rng) -> (Game, Observer) {
        let observer = self.observer;
        let home = observer.enemy_home().unwrap_or_else(|| {
            let pick = rng.f32() * self.homes.last().expect("there are homes").1;
            let index = self.homes.partition_point(|&(_, sum)| sum < pick);
            self.homes[index.min(self.homes.len() - 1)].0
        });
        let position = observer.complete(home, |terrain, armies, cities| {
            self.fill(home, terrain, armies, cities, rng);
        });
        let game = Game::resume(position);
        let opponent = observer.opponent(&game);
        (game, opponent)
    }

    fn fill(
        &self,
        home: usize,
        terrain: &mut [Terrain],
        armies: &mut [i32],
        cities: &mut Vec<usize>,
        rng: &mut Rng,
    ) {
        let observer = self.observer;
        let grid = observer.frame().grid();
        let enemy = Terrain::Player(observer.enemy());
        let (army, land) = observer.enemy_score();
        let is_hidden = |tile: usize| !observer.is_visible(tile);
        let shown =
            || (0..terrain.len()).filter(|&tile| !is_hidden(tile) && terrain[tile] == enemy);
        let mut land = (land as usize).saturating_sub(shown().count());
        let mut extra = army - shown().map(|tile| i64::from(armies[tile])).sum::<i64>();

        // Cities come first, because fog only shows them as obstacles.
        let known = (0..terrain.len())
            .filter(|&tile| {
                observer.is_known_city(tile) && observer.remembered_terrain(tile) == enemy
            })
            .count() as f32;
        let mut noise = || -(-rng.f32().max(1e-9).ln()).ln();
        let keys: Vec<f32> = self.owned.iter().map(|odds| odds + noise()).collect();
        let missing = (observer.inferred_enemy_cities() - known).round().max(0.0) as usize;
        let mut obstacles: Vec<usize> = (0..terrain.len())
            .filter(|&tile| {
                is_hidden(tile)
                    && match observer.remembered_terrain(tile) {
                        Terrain::FogObstacle => true,
                        Terrain::Empty => observer.is_known_city(tile),
                        _ => false,
                    }
            })
            .collect();
        obstacles.sort_by(|&a, &b| keys[b].total_cmp(&keys[a]));

        let mut hidden = Vec::with_capacity(land);
        let mut is_taken = vec![false; terrain.len()];
        let mut take = |tile: usize, terrain: &mut [Terrain], land: &mut usize| {
            if *land > 0 && !is_taken[tile] {
                is_taken[tile] = true;
                terrain[tile] = enemy;
                hidden.push(tile);
                *land -= 1;
            }
        };
        if is_hidden(home) {
            take(home, terrain, &mut land);
        }
        for &city in obstacles.iter().take(missing) {
            if !cities.contains(&city) {
                cities.push(city);
            }
            take(city, terrain, &mut land);
        }
        let mut remembered: Vec<usize> = (0..terrain.len())
            .filter(|&tile| is_hidden(tile) && observer.remembered_terrain(tile) == enemy)
            .collect();
        remembered.sort_by(|&a, &b| keys[b].total_cmp(&keys[a]));
        for tile in remembered {
            take(tile, terrain, &mut land);
        }

        // The rest grows from what is known, so that it stays connected.
        let mut border = BinaryHeap::new();
        let mut is_queued = vec![false; terrain.len()];
        let mut reach = |tile: usize, terrain: &[Terrain], border: &mut BinaryHeap<Ranked>| {
            for next in grid.neighbors(tile) {
                if is_hidden(next)
                    && terrain[next] == Terrain::Empty
                    && !is_queued[next]
                    && !cities.contains(&next)
                {
                    is_queued[next] = true;
                    border.push(Ranked(keys[next], next));
                }
            }
        };
        for tile in 0..terrain.len() {
            if terrain[tile] == enemy {
                reach(tile, terrain, &mut border);
            }
        }
        while land > 0
            && let Some(Ranked(_, tile)) = border.pop()
        {
            take(tile, terrain, &mut land);
            reach(tile, terrain, &mut border);
        }
        // A home in a small pocket leaves land for elsewhere.
        if land > 0 {
            let mut rest: Vec<usize> = (0..terrain.len())
                .filter(|&tile| {
                    is_hidden(tile) && terrain[tile] == Terrain::Empty && !cities.contains(&tile)
                })
                .collect();
            rest.sort_by(|&a, &b| keys[b].total_cmp(&keys[a]));
            for tile in rest {
                take(tile, terrain, &mut land);
            }
        }

        for &tile in &hidden {
            armies[tile] = 1;
        }
        extra -= hidden.len() as i64;
        if extra > 0 && !hidden.is_empty() {
            self.place(home, extra as f32, &hidden, armies, rng);
        }
    }

    /// Spreads the opponent's `extra` army over its `hidden` land.
    fn place(&self, home: usize, extra: f32, hidden: &[usize], armies: &mut [i32], rng: &mut Rng) {
        let frame = self.observer.frame();
        let mut patches: Vec<(usize, Vec<usize>)> = Vec::new();
        // Chance orders the tiles within a patch.
        let mut sorted: Vec<(usize, u32, usize)> = (hidden.iter())
            .map(|&tile| (frame.slot(tile) / CELLS, rng.u32(..), tile))
            .collect();
        sorted.sort_unstable();
        for (_, _, tile) in sorted {
            let patch = frame.slot(tile) / CELLS;
            match patches.last_mut() {
                Some((last, tiles)) if *last == patch => tiles.push(tile),
                _ => patches.push((patch, vec![tile])),
            }
        }
        let weights: Vec<f32> = (patches.iter())
            .map(|(_, tiles)| {
                let normal = (-2.0 * rng.f32().max(1e-9).ln()).sqrt()
                    * (std::f32::consts::TAU * rng.f32()).cos();
                let est = if self.per_tile_army {
                    tiles.iter().map(|&t| self.army[t]).sum::<f32>() / tiles.len() as f32
                } else {
                    self.army[tiles[0]]
                };
                (est - tiles.len() as f32).max(0.05) * (ARMY_SPREAD * normal).exp()
            })
            .collect();
        let sum: f32 = weights.iter().sum();
        let mut left = extra;
        let mut largest = (0.0, hidden[0]);
        for ((_, tiles), weight) in patches.iter().zip(weights) {
            let portion = extra * weight / sum;
            let main = if tiles.contains(&home) {
                home
            } else if self.per_tile_army {
                *tiles
                    .iter()
                    .max_by(|&&a, &&b| self.army[a].total_cmp(&self.army[b]))
                    .unwrap_or(&tiles[0])
            } else {
                tiles[0]
            };
            let each = ((1.0 - STACKED) * portion / tiles.len() as f32).floor();
            for &tile in tiles {
                armies[tile] += each as i32;
            }
            let rest = (portion - each * tiles.len() as f32).floor().max(0.0);
            armies[main] += rest as i32;
            left -= portion.floor().min(each * tiles.len() as f32 + rest);
            if portion > largest.0 {
                largest = (portion, main);
            }
        }
        armies[largest.1] += left.max(0.0) as i32;
    }
}

/// A tile by its key.
struct Ranked(f32, usize);

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Ranked {}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}

#[cfg(test)]
mod tests {
    use shuai_sim::prelude::*;

    use super::*;
    use crate::{OUTPUTS, TOKENS};

    #[test]
    fn samples_agree_with_the_view_and_the_leaderboard() {
        for seed in 0..40 {
            let mut rng = Rng::with_seed(seed);
            let mut game = Game::new(&random_map(&[1, 2], seed)).unwrap();
            let view = game.view(0, false);
            let mut observers = [0, 1].map(|player| {
                Observer::new(&game.view(player, false), Frame::new(view.grid).unwrap()).unwrap()
            });
            for turn in 1..500 {
                for (player, observer) in observers.iter().enumerate() {
                    let actions: Vec<usize> = observer.actions().collect();
                    if !actions.is_empty() {
                        let action = actions[rng.u32(..) as usize % actions.len()];
                        let attack = observer.frame().attack(action).unwrap();
                        game.push_attack(player, attack, turn);
                    }
                }
                game.tick();
                if game.winning_team().is_some() {
                    break;
                }
                for (player, observer) in observers.iter_mut().enumerate() {
                    observer.update(&game.view(player, false));
                }
                if turn % 50 != 7 {
                    continue;
                }
                let outputs: Vec<f32> = (0..TOKENS * OUTPUTS).map(|_| rng.f32()).collect();
                for (player, observer) in observers.iter().enumerate() {
                    let truth = game.view(player, false);
                    let (guess, opponent) =
                        Belief::new(observer, &outputs).unwrap().sample(&mut rng);
                    let seen = guess.view(player, false);
                    for tile in (0..seen.terrain.len()).filter(|&tile| observer.is_visible(tile)) {
                        assert_eq!(seen.terrain[tile], truth.terrain[tile]);
                        assert_eq!(seen.armies[tile], truth.armies[tile]);
                    }
                    let score = |view: &View, player| {
                        let score = view.scores.iter().find(|one| one.player == player).unwrap();
                        (score.army, score.land)
                    };
                    for player in [0, 1] {
                        assert_eq!(
                            score(&seen, player),
                            score(&truth, player),
                            "seed {seed} turn {turn}"
                        );
                    }
                    assert!(opponent.is_seen(guess_home(&guess, 1 - player)));
                }
            }
        }
    }

    fn guess_home(game: &Game, player: usize) -> usize {
        game.view(player, false).generals[player].unwrap()
    }

    #[test]
    fn multi_view_belief_averages_across_viewpoints_and_matches_single_view() {
        let setup = random_map(&[1, 2], 19);
        let game = Game::new(&setup).unwrap();
        let view = game.view(0, false);
        let frame = Frame::new(view.grid).unwrap();
        let observer = Observer::new(&view, frame).unwrap();
        let mut rng = Rng::with_seed(19);
        let outputs: Vec<f32> = (0..TOKENS * OUTPUTS).map(|_| rng.f32() - 0.5).collect();

        let single = Belief::new(&observer, &outputs).unwrap();
        let multi1 = Belief::from_multi_view(
            &observer,
            &[observer.frame().clone()],
            &[outputs.as_slice()],
        )
        .unwrap();
        let mut rng1 = Rng::with_seed(77);
        let mut rng2 = Rng::with_seed(77);
        let (g1, _) = single.sample(&mut rng1);
        let (g2, _) = multi1.sample(&mut rng2);
        assert_eq!(g1.view(0, true).terrain, g2.view(0, true).terrain);
        assert_eq!(g1.view(0, true).armies, g2.view(0, true).armies);

        let f2 = Frame::random(view.grid, &mut rng);
        let outputs2: Vec<f32> = (0..TOKENS * OUTPUTS).map(|_| rng.f32() - 0.5).collect();
        let multi2 = Belief::from_multi_view(
            &observer,
            &[observer.frame().clone(), f2],
            &[outputs.as_slice(), outputs2.as_slice()],
        )
        .unwrap();
        let (g3, _) = multi2.sample(&mut Rng::with_seed(99));
        assert_eq!(g3.player_count(), 2);
    }
}
