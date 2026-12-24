use super::fighter::Fighter;
use super::memory::Memory;
use super::{create, expander};
use crate::opening::Opening;
use crate::prelude::*;

const EMPTY: Terrain = Terrain::Empty;
const FOG: Terrain = Terrain::Fog;
const MINE: Terrain = Terrain::Player(0);
const ENEMY: Terrain = Terrain::Player(1);

/// A view of one row of tiles, with the viewer's general on the first.
fn row(turn: u32, tiles: &[(Terrain, i32)]) -> View {
    View {
        player: 0,
        grid: Grid {
            width: tiles.len(),
            height: 1,
        },
        turn,
        armies: tiles.iter().map(|tile| tile.1).collect(),
        terrain: tiles.iter().map(|tile| tile.0).collect(),
        cities: Vec::new(),
        generals: vec![Some(0), None],
        scores: Vec::new(),
        attack_index: 0,
    }
}

#[test]
fn memory_keeps_and_grows_what_the_fog_hides() {
    let mut memory = Memory::new(&row(97, &[(MINE, 5), (EMPTY, 0), (FOG, 0)])).unwrap();
    memory.update(&row(98, &[(MINE, 5), (ENEMY, 3), (EMPTY, 0)]));
    memory.update(&row(99, &[(MINE, 5), (FOG, 0), (FOG, 0)]));
    assert_eq!(memory.terrain, [MINE, ENEMY, EMPTY]);
    assert_eq!(memory.armies, [5, 3, 0]);
    // All land grows on the turns that 50 divides.
    memory.update(&row(100, &[(MINE, 6), (FOG, 0), (FOG, 0)]));
    assert_eq!(memory.armies, [6, 4, 0]);
    // The opponent took what we owned and no longer see.
    memory.update(&row(101, &[(MINE, 6), (MINE, 2), (EMPTY, 0)]));
    memory.update(&row(102, &[(MINE, 7), (FOG, 0), (FOG, 0)]));
    assert_eq!(memory.terrain, [MINE, ENEMY, EMPTY]);
}

#[test]
fn memory_expects_the_enemy_home_near_its_land_and_far_from_ours() {
    let mut tiles = vec![(FOG, 0); 30];
    tiles[0] = (MINE, 5);
    let mut memory = Memory::new(&row(60, &tiles)).unwrap();
    assert_eq!(memory.likely_enemy_home(0), Some(29));
    tiles[15] = (ENEMY, 1);
    memory.update(&row(61, &tiles));
    assert_eq!(memory.likely_enemy_home(0), Some(16));

    let mut seen = row(62, &tiles);
    seen.terrain[20] = ENEMY;
    seen.generals[1] = Some(20);
    memory.update(&seen);
    tiles[15] = (FOG, 0);
    memory.update(&row(63, &tiles));
    assert_eq!(memory.likely_enemy_home(0), Some(20));
    // It recruits in the fog, unlike other land.
    memory.update(&row(67, &tiles));
    assert_eq!((memory.armies[15], memory.armies[20]), (1, 2));
}

#[test]
fn a_fighter_stops_an_army_that_would_take_its_general() {
    let decide = |tiles: &[(Terrain, i32)]| {
        let attack = Fighter::default().decide(&row(60, tiles)).unwrap();
        (attack.start, attack.end)
    };
    let strong = [(MINE, 4), (MINE, 12), (ENEMY, 8), (EMPTY, 0)];
    assert_eq!(decide(&strong), (1, 2));
    // The general's army has to join first, because 8 against 8 captures nothing.
    let weak = [(MINE, 4), (MINE, 9), (ENEMY, 8), (EMPTY, 0)];
    assert_eq!(decide(&weak), (0, 1));
    // Out of reach, so the army waits for it on the general.
    let far = [(MINE, 4), (MINE, 9), (EMPTY, 0), (ENEMY, 8)];
    assert_eq!(decide(&far), (1, 0));
}

#[test]
fn a_fighter_finishes_its_opening_despite_missed_ticks() {
    for seed in 0..10 {
        let mut game = Game::new(&random_map(&[0, 1], seed)).unwrap();
        let captures = Opening::for_view(&game.view(0, false)).unwrap().captures;
        let mut fighter = Fighter::default();
        for turn in 0..50 {
            // As on a server, where an attack that misses a tick stays queued.
            if turn != 30
                && let Some(attack) = fighter.decide(&game.view(0, false))
            {
                game.push_attack(0, attack, 0);
            }
            game.tick();
        }
        let land = game
            .scores()
            .iter()
            .find(|score| score.player == 0)
            .unwrap()
            .land;
        // A tick late, the last capture can miss the round.
        assert!(
            land as usize >= captures,
            "map {seed}: {land} of {captures}"
        );
    }
}

#[test]
fn a_fighter_starts_a_new_push_despite_a_missed_tick() {
    let mut tiles = vec![(FOG, 0); 40];
    tiles[..4].fill((MINE, 9));
    let decide = |fighter: &mut Fighter, turn| {
        let attack = fighter.decide(&row(turn, &tiles)).unwrap();
        (attack.start, attack.end)
    };
    let mut fighter = Fighter::default();
    // Late in a round the army leaves the front, but a new round collects one first.
    assert_eq!(decide(&mut fighter, 60), (0, 1));
    assert_eq!(decide(&mut fighter, 99), (3, 4));
    assert_eq!(decide(&mut fighter, 101), (0, 1));
}

#[test]
fn a_fighter_beats_the_expander() {
    let wins = (0..40)
        .filter(|&seed| {
            let mut bots: [Bot<'_>; 2] = [Box::new(expander), create("fighter").unwrap()];
            let game = play(&random_map(&[0, 1], seed), &mut bots, 1500).unwrap();
            game.winning_team() == Some(1)
        })
        .count();
    assert!(wins >= 38, "the fighter won only {wins} of 40 games");
}
