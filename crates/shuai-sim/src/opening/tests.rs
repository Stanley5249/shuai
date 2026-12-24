use std::collections::HashSet;

use super::land::{HOME, Land, NO_WAY};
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

        let general = setup.generals[0];
        let weights: Vec<u16> = (0..setup.grid.size())
            .map(|tile| {
                let (row, column) = (tile / setup.grid.width, tile % setup.grid.width);
                u16::try_from(row + column).unwrap()
            })
            .collect();
        let passable: Vec<bool> = (view.terrain.iter().enumerate())
            .map(|(tile, terrain)| {
                matches!(terrain, Terrain::Empty | Terrain::Fog) && !view.cities.contains(&tile)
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

#[test]
fn a_land_is_what_the_proofs_take_for_granted() {
    for seed in 0..100 {
        let setup = random_map(&[1, 2], seed);
        let general = setup.generals[0];
        let mut passable = vec![true; setup.grid.size()];
        for &tile in setup.mountains.iter().chain(&setup.generals) {
            passable[tile] = false;
        }
        let Land {
            tiles,
            sides,
            distances,
        } = Land::new(setup.grid, general, &passable);
        assert_eq!((tiles[HOME], distances[HOME]), (general, 0));
        assert!(distances.is_sorted() && distances[1] == 1, "map {seed}");
        assert_eq!((sides.len(), distances.len()), (tiles.len(), tiles.len()));
        for (from, ways) in sides.iter().enumerate() {
            let near: HashSet<usize> = (setup.grid.neighbors(tiles[from]))
                .filter(|&next| next != general && passable[next])
                .collect();
            let there: HashSet<usize> = ways.iter().map(|side| tiles[side.tile]).collect();
            assert_eq!(there, near, "map {seed}");
            assert!(ways.len() == there.len() && ways.len() <= NO_WAY);
            for side in ways {
                assert!(side.tile != HOME && distances[side.tile] <= distances[from] + 1);
                if from == HOME {
                    assert_eq!((side.back, distances[side.tile]), (NO_WAY, 1));
                } else {
                    assert_eq!(sides[side.tile][side.back].tile, from);
                }
            }
        }
    }
}
