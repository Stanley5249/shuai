use std::collections::HashSet;
use std::fs;
use std::num::NonZero;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use super::{Opening, ROUND, plan_opening, plan_round};
use crate::generate;
use crate::prelude::*;

/// Enough for every map here.
const STEPS: usize = usize::MAX;

/// A map for two whose first player has the general to plan for.
struct Board {
    setup: Setup,
    passable: Vec<bool>,
}

impl Board {
    /// Reads a map with a general `G`, free tiles `.` and mountains `#`.
    fn new(map: &[String]) -> Self {
        let width = map[0].len();
        // The opponent sits behind a wall below the map.
        let wall = "#".repeat(width);
        let tiles: Vec<u8> = map
            .iter()
            .chain([&wall])
            .flat_map(|row| row.bytes())
            .collect();
        let grid = Grid {
            width,
            height: map.len() + 2,
        };
        let general = tiles.iter().position(|&tile| tile == b'G').unwrap();
        let mountains = (0..tiles.len())
            .filter(|&tile| tiles[tile] == b'#')
            .collect();
        Self {
            passable: (0..grid.size())
                .map(|tile| tiles.get(tile) == Some(&b'.'))
                .collect(),
            setup: Setup {
                grid,
                generals: vec![general, tiles.len()],
                teams: vec![1, 2],
                mountains,
                cities: vec![],
                neutrals: vec![],
                speed: 1.0,
            },
        }
    }

    fn general(&self) -> usize {
        self.setup.generals[0]
    }

    /// Plans an opening and plays it in the simulator, which has to agree about it.
    fn plan(&self, round: usize, weights: Option<&[u16]>) -> (Opening, Vec<usize>) {
        let (grid, general) = (self.setup.grid, self.general());
        let opening = plan_round(round, grid, general, &self.passable, weights, STEPS);
        let owned = play(&self.setup, &opening, round);
        assert_eq!(owned.len(), opening.captures);
        (opening, owned)
    }
}

/// Plays an opening by the rules of the game and returns the tiles that it captured.
fn play(setup: &Setup, opening: &Opening, round: usize) -> Vec<usize> {
    let mut game = Game::new(setup).unwrap();
    let mut moves = opening.moves.iter().peekable();
    for turn in 0..round {
        if let Some(&next) = moves.next_if(|next| next.turn == turn) {
            let attack = Attack {
                start: next.start,
                end: next.end,
                half: next.half,
            };
            game.push_attack(0, attack, 0);
        }
        game.tick();
    }
    assert_eq!(moves.next(), None, "a move comes too late");
    let view = game.view(0, false);
    (0..setup.grid.size())
        .filter(|&tile| tile != setup.generals[0] && view.is_mine(tile))
        .collect()
}

/// Returns the first player's general and the tiles that look free from there.
fn free_tiles(setup: &Setup) -> (usize, Vec<bool>) {
    let view = Game::new(setup).unwrap().view(0, false);
    let passable = (view.terrain.iter().enumerate())
        .map(|(tile, terrain)| {
            matches!(terrain, Terrain::Empty | Terrain::Fog) && !view.cities.contains(&tile)
        })
        .collect();
    (setup.generals[0], passable)
}

/// Finds the most captures and then the highest weight after each turn, by trying every
/// move of every army.
fn brute_force(board: &Board, weights: &[u16], rounds: usize) -> Vec<(usize, u64)> {
    let grid = board.setup.grid;
    let mut start = vec![0_u8; grid.size()];
    start[board.general()] = 1;
    let mut states = HashSet::from([start]);
    let mut best = vec![(0, 0)];
    for turn in 1..=rounds {
        let mut next = HashSet::new();
        for state in states {
            for start in 0..grid.size() {
                for moved in [state[start].saturating_sub(1), state[start] / 2] {
                    let ends = grid.neighbors(start).filter(|_| moved > 0);
                    for end in ends.filter(|&end| end == board.general() || board.passable[end]) {
                        let mut state = state.clone();
                        state[start] -= moved;
                        state[end] += moved;
                        next.insert(state);
                    }
                }
            }
            next.insert(state);
        }
        states = (next.into_iter())
            .map(|mut state| {
                state[board.general()] += u8::from(turn % 2 == 0);
                state
            })
            .collect();
        let values = states.iter().map(|state| {
            let owned = (0..grid.size()).filter(|&tile| tile != board.general() && state[tile] > 0);
            owned.fold((0, 0), |(count, value), tile| {
                (count + 1, value + u64::from(weights[tile]))
            })
        });
        best.push(values.max().unwrap());
    }
    best
}

#[test]
fn small_openings_are_as_good_as_brute_force() {
    let mut random = fastrand::Rng::with_seed(5);
    // Open maps and mazes, which have fewer states but longer ways.
    for (columns, free, rounds) in [(3, 0.7, 13), (5, 0.45, 17)].repeat(30) {
        let mut map: Vec<String> = (0..3)
            .map(|_| {
                (0..columns)
                    .map(|_| if random.f32() < free { '.' } else { '#' })
                    .collect()
            })
            .collect();
        map[generate::index_below(&mut random, 3)].replace_range(1..2, "G");
        let board = Board::new(&map);
        let weights: Vec<u16> = board.passable.iter().map(|_| random.u16(0..100)).collect();
        for (round, best) in brute_force(&board, &weights, rounds)
            .into_iter()
            .enumerate()
        {
            let (opening, owned) = board.plan(round, Some(&weights));
            let value = owned.iter().map(|&tile| u64::from(weights[tile])).sum();
            assert_eq!((owned.len(), value), best, "{map:#?} after {round} turns");
            assert!(opening.is_optimal, "{map:#?} after {round} turns");
        }
    }
}

/// Draws a corridor from the general that divides into two arms.
fn fork(trunk: usize, up: usize, down: usize) -> Board {
    let row = |start: &str, end: &str| format!("{start}{}{end}", "#".repeat(trunk));
    let mut map = vec![row("", "."); up];
    map.push(format!("G{}", ".".repeat(trunk)));
    map.extend(vec![row("", "."); down]);
    Board::new(&map)
}

#[test]
fn an_army_walks_back_when_it_cannot_divide_as_needed() {
    // The best plan here serves both arms with one army that turns around.
    let (opening, _) = fork(10, 3, 3).plan(ROUND, None);
    assert_eq!((opening.captures, opening.is_optimal), (16, true));

    // Eleven armies are ready after 22 turns and need 11 moves if they can divide into
    // 3 and 1. Half of 4 is 2, so the real rules need another turn.
    let (opening, _) = fork(7, 3, 1).plan(33, None);
    assert_eq!((opening.captures, opening.is_optimal), (10, true));
    let (opening, _) = fork(7, 3, 1).plan(34, None);
    assert_eq!((opening.captures, opening.is_optimal), (11, true));
}

#[test]
fn openings_on_generated_maps_play_as_planned() {
    let mut full = 0;
    for seed in 0..10 {
        let setup = random_map(&[1, 2], seed);
        let view = Game::new(&setup).unwrap().view(0, false);
        let quick = Opening::for_view(&view).unwrap();
        assert_eq!(
            play(&setup, &quick, ROUND).len(),
            quick.captures,
            "map {seed}"
        );
        assert_eq!(
            Opening::for_view(&view).unwrap(),
            quick,
            "map {seed} repeats"
        );
        full += usize::from(quick.captures == 24);

        let (general, passable) = free_tiles(&setup);
        let weights: Vec<u16> = (0..setup.grid.size())
            .map(|tile| {
                let (row, column) = (tile / setup.grid.width, tile % setup.grid.width);
                u16::try_from(row + column).unwrap()
            })
            .collect();
        let value = |opening: &Opening| {
            let owned = play(&setup, opening, ROUND).into_iter();
            owned.map(|tile| usize::from(weights[tile])).sum::<usize>()
        };
        let best = plan_opening(setup.grid, general, &passable, Some(&weights), 0);
        assert_eq!(best.captures, quick.captures, "map {seed}");
        assert!(value(&best) >= value(&quick), "map {seed}");
    }
    assert!(full >= 7, "only {full} of 10 maps have a full opening");
}

/// Some of the maps whose best openings take the longest to prove, out of 200,000.
const HARD_MAPS: [u64; 7] = [1007, 2371, 8038, 13535, 41251, 82149, 94761];

#[test]
fn openings_on_generated_maps_are_optimal() {
    let seeds: Vec<u64> = (0..1000).chain(HARD_MAPS).collect();
    let next = AtomicUsize::new(0);
    let workers = thread::available_parallelism().map_or(1, NonZero::get);
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                while let Some(&seed) = seeds.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let setup = random_map(&[1, 2], seed);
                    let (general, passable) = free_tiles(&setup);
                    let opening = plan_opening(setup.grid, general, &passable, None, STEPS);
                    assert!(opening.is_optimal, "map {seed}");
                    let owned = play(&setup, &opening, ROUND);
                    assert_eq!(owned.len(), opening.captures, "map {seed}");
                }
            });
        }
    });
}

/// Verus cannot read what serde derives for `Grid`. This makes it ignore the derived code instead
/// of trusting it, so a proof that needed that code would fail.
const DERIVES: &str = "#[cfg_attr(verus_only, verus_verify, verifier::external_derive)]";

/// `docs/architecture.md` names the functions outside the proof. They only give advice, so they
/// must not promise anything, and no proof may skip a step.
#[test]
fn the_proof_trusts_nothing_of_ours() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut left_out = 0;
    for path in rust_files(&folder) {
        let text = fs::read_to_string(&path).unwrap();
        let mut lines = text.lines().peekable();
        while let Some(line) = lines.next() {
            let place = format!("{}: {line}", path.display());
            if line == "#[cfg_attr(verus_only, verus_verify(external_body))]" {
                left_out += 1;
                let next = lines.peek().unwrap();
                assert!(!next.contains("verus_spec"), "{place} promises something");
            } else if line != DERIVES {
                for escape in [
                    "external",
                    "assume(",
                    "assume_specification",
                    "admit(",
                    "axiom fn",
                ] {
                    assert!(!line.contains(escape), "{place} has no proof");
                }
            }
        }
    }
    assert_eq!(left_out, 5);
}

/// Lists the source files in a folder, without this one.
fn rust_files(folder: &Path) -> Vec<PathBuf> {
    let mut files = vec![];
    for entry in fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files.extend(rust_files(&path));
        } else if !path.ends_with("opening/tests.rs") {
            files.push(path);
        }
    }
    files
}
