//! Compares the planner in `shuai-sim` with CP-SAT.
#![expect(
    clippy::unwrap_used,
    reason = "Clippy does not see that these helpers are tests"
)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::num::NonZero;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use shuai_cpsat::{Board, Wave, allows, can_capture};
use shuai_sim::opening::{Opening, OpeningMove, ROUND, plan_opening};
use shuai_sim::prelude::*;

/// What the armies of a round are enough for, on any map.
const FULL: usize = (ROUND - 1) / 2;

struct Map {
    grid: Grid,
    general: usize,
    passable: Vec<bool>,
}

impl Map {
    /// Generates a map and keeps the `most` free tiles that are nearest to the general.
    fn generate(seed: u64, most: usize) -> Self {
        let setup = random_map(&[1, 2], seed);
        let view = Game::new(&setup).unwrap().view(0, false);
        let is_free = |tile: usize| {
            matches!(view.terrain[tile], Terrain::Empty | Terrain::Fog)
                && !view.cities.contains(&tile)
        };
        let (grid, general) = (setup.grid, setup.generals[0]);
        let mut passable = vec![false; grid.size()];
        let mut left = most;
        let mut queue = VecDeque::from([general]);
        while let Some(tile) = queue.pop_front() {
            for next in grid.neighbors(tile) {
                if left > 0 && next != general && is_free(next) && !passable[next] {
                    passable[next] = true;
                    left -= 1;
                    queue.push_back(next);
                }
            }
        }
        Self {
            grid,
            general,
            passable,
        }
    }

    fn board(&self) -> Board<'_> {
        Board {
            width: self.grid.width,
            passable: &self.passable,
            general: self.general,
            round: ROUND,
        }
    }

    fn plan(&self) -> Opening {
        let opening = plan_opening(self.grid, self.general, &self.passable, None, usize::MAX);
        assert!(opening.is_optimal);
        opening
    }
}

/// Tells which wave enters and captures which tile.
fn waves(general: usize, moves: &[OpeningMove]) -> Vec<Wave> {
    let mut waves: BTreeMap<usize, Wave> = BTreeMap::new();
    // The last wave on each tile, by the turn it left on.
    let mut owners = HashMap::new();
    for next in moves.iter().filter(|next| next.end != general) {
        let owner = if next.start == general {
            next.turn
        } else {
            owners[&next.start]
        };
        let before = owners.get(&next.end).copied();
        // Where armies meet, they belong to the later wave.
        if before.is_some_and(|before| before > owner) {
            continue;
        }
        owners.insert(next.end, owner);
        let wave = waves.entry(owner).or_default();
        if before.is_none() {
            wave.captured.push(next.end);
        }
        if !wave.entered.contains(&next.end) {
            wave.entered.push(next.end);
        }
    }
    let used = waves.into_values().filter(|wave| !wave.captured.is_empty());
    used.collect()
}

/// Checks every map on its own thread, as many at a time as the computer has cores.
fn for_each(seeds: impl IntoIterator<Item = u64>, check: impl Fn(u64) + Sync) {
    let seeds: Vec<u64> = seeds.into_iter().collect();
    let next = AtomicUsize::new(0);
    let workers = thread::available_parallelism().map_or(1, NonZero::get);
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                while let Some(&seed) = seeds.get(next.fetch_add(1, Ordering::Relaxed)) {
                    check(seed);
                }
            });
        }
    });
}

/// If the rules allow a plan, no limit that follows from them is below it.
fn assert_allowed(seed: u64, map: &Map, plan: &Opening) {
    let waves = waves(map.general, &plan.moves);
    let captures: usize = waves.iter().map(|wave| wave.captured.len()).sum();
    assert_eq!(captures, plan.captures, "map {seed}");
    assert!(allows(map.board(), &waves).unwrap(), "map {seed}");
}

#[test]
fn the_rules_allow_the_plans() {
    for_each(0..20, |seed| {
        let map = Map::generate(seed, usize::MAX);
        assert_allowed(seed, &map, &map.plan());
    });
}

/// Maps where obstacles near the general cost up to four captures, and where CP-SAT needs
/// a few seconds at most.
const CRAMPED_MAPS: [u64; 12] = [32, 68, 79, 170, 232, 249, 287, 333, 394, 402, 836, 870];

#[test]
fn no_opening_beats_the_plans() {
    for_each(CRAMPED_MAPS, |seed| {
        let map = Map::generate(seed, 40);
        let plan = map.plan();
        assert!(plan.captures < FULL, "map {seed}");
        assert_allowed(seed, &map, &plan);
        let more = can_capture(map.board(), plan.captures + 1, 60.0).unwrap();
        assert_eq!(more, Some(false), "map {seed} after {}", plan.captures);
    });
}

#[test]
#[ignore = "checking 1,000 maps takes several minutes"]
fn nothing_beats_the_plans_of_1000_maps() {
    let (confirmed, open) = (AtomicUsize::new(0), AtomicUsize::new(0));
    for_each(0..1000, |seed| {
        let map = Map::generate(seed, usize::MAX);
        let plan = map.plan();
        assert_allowed(seed, &map, &plan);
        if plan.captures < FULL {
            let more = can_capture(map.board(), plan.captures + 1, 5.0).unwrap();
            assert_ne!(more, Some(true), "map {seed} after {}", plan.captures);
            let count = if more.is_some() { &confirmed } else { &open };
            count.fetch_add(1, Ordering::Relaxed);
        }
    });
    let (confirmed, open) = (confirmed.into_inner(), open.into_inner());
    println!("CP-SAT allows all 1000 plans.");
    println!(
        "{} capture {FULL} tiles, and no map allows more.",
        1000 - confirmed - open
    );
    println!("CP-SAT confirms {confirmed} of the others, and gives up on {open}.");
}
