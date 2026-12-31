use shuai_sim::prelude::*;

use super::*;
use crate::{CELLS, CHANNELS, INPUTS, TOKENS};

#[test]
fn players_who_take_each_others_general_swap_homes() {
    let setup = random_map(&[1, 2], 3);
    let mut view = Game::new(&setup).unwrap().view(0, false);
    let mut observer = Observer::new(&view, Frame::new(setup.grid).unwrap()).unwrap();
    view.turn += 1;
    view.generals = vec![Some(setup.generals[1]), None];
    observer.update(&view);
    assert_eq!(observer.home, setup.generals[1]);
    assert_eq!(observer.enemy_home(), Some(setup.generals[0]));
}

#[test]
fn a_taken_general_decides_the_game() {
    let setup = random_map(&[1, 2], 3);
    let mut view = Game::new(&setup).unwrap().view(0, false);
    let mut observer = Observer::new(&view, Frame::new(setup.grid).unwrap()).unwrap();
    assert!(!observer.is_decided());
    for (owner, decided) in [(1, false), (0, true)] {
        view.turn += 1;
        view.generals[1] = Some(setup.generals[1]);
        view.terrain[setup.generals[1]] = Terrain::Player(owner);
        observer.update(&view);
        assert_eq!(observer.is_decided(), decided);
    }
    view.terrain[setup.generals[1]] = Terrain::Player(1);
    view.terrain[setup.generals[0]] = Terrain::Player(1);
    observer.update(&view);
    assert!(observer.is_decided());
}

#[test]
fn hidden_armies_do_not_change_what_a_player_reads() {
    let setup = random_map(&[1, 2], 3);
    let mut other = setup.clone();
    other.cities[0].army += 5;
    let read = |setup: &Setup| {
        let game = Game::new(setup).unwrap();
        assert!(!game.view(0, false).cities.contains(&setup.cities[0].tile));
        let view = game.view(0, false);
        let mut inputs = vec![0.0; TOKENS * INPUTS];
        let observer = Observer::new(&view, Frame::new(setup.grid).unwrap()).unwrap();
        observer.encode(&mut inputs);
        inputs
    };
    assert_eq!(read(&setup), read(&other));
}

#[test]
fn public_scores_and_tile_armies_distinguish_above_2000() {
    let setup = random_map(&[1, 2], 3);
    let game = Game::new(&setup).unwrap();
    let home = setup.generals[0];
    let encode = |tile_army: i32, enemy_army: i64, enemy_land: u32| {
        let mut view = game.view(0, false);
        view.armies[home] = tile_army;
        let enemy = view.scores.iter_mut().find(|s| s.player == 1).unwrap();
        enemy.army = enemy_army;
        enemy.land = enemy_land;
        let observer = Observer::new(&view, Frame::new(setup.grid).unwrap()).unwrap();
        let mut inputs = vec![0.0; TOKENS * INPUTS];
        observer.encode(&mut inputs);
        assert!(inputs.iter().all(|x| x.is_finite()));
        inputs
    };
    let by_score = [50, 1_000, 2_000, 2_500, 4_000, 10_000].map(|a| encode(10, a, 20));
    for pair in by_score.windows(2) {
        assert_ne!(pair[0], pair[1]);
    }
    let by_tile = [500, 2_000, 2_500, 5_000, 12_000].map(|a| encode(a, 500, 20));
    for pair in by_tile.windows(2) {
        assert_ne!(pair[0], pair[1]);
    }
    assert_ne!(encode(10, 4_000, 21), by_score[4]);
}

#[test]
fn directional_edges_encode_full_and_half_outcomes() {
    let setup: Setup = "A . B".parse().unwrap();
    let mut game = Game::new(&setup).unwrap();
    for _ in 0..20 {
        game.tick();
    }
    let mut view = game.view(0, false);
    view.armies[0] = 10;
    view.armies[1] = 6;
    view.terrain[1] = Terrain::Player(1);
    let frame = Frame::new(view.grid).unwrap();
    let observer = Observer::new(&view, frame.clone()).unwrap();
    let mut inputs = vec![0.0; TOKENS * INPUTS];
    observer.encode(&mut inputs);

    let slot = frame.slot(0);
    let start = slot / CELLS * INPUTS + slot % CELLS * CHANNELS;
    let cell = &inputs[start..start + CHANNELS];
    // Direction 3 is right (tile 0 -> tile 1): full move (9 vs 6 -> +3), half move (5 vs 6 -> -1).
    let right = 36 + 3 * 4;
    assert!(cell[right] > 0.5);
    assert!(cell[right + 1] > 0.0, "full move captures");
    assert!(cell[right + 2] < 0.0, "half move does not capture");
    // Direction 2 is left (off board): all zeros.
    let left = 36 + 2 * 4;
    assert_eq!(&cell[left..left + 4], &[0.0; 4]);
}

#[test]
fn observer_infers_enemy_city_count_from_even_turn_score_growth() {
    let setup: Setup = "A . . . . . . . . . B".parse().unwrap();
    let game = Game::new(&setup).unwrap();
    let mut view = game.view(0, false);
    let frame = Frame::new(view.grid).unwrap();
    let mut observer = Observer::new(&view, frame).unwrap();
    for turn in 1..=20 {
        view.turn = turn;
        if turn % 2 == 0 {
            // Simulate opponent owning general + 2 hidden cities (+3 army/even turn).
            for score in &mut view.scores {
                if score.player == 1 {
                    score.army += 3;
                }
            }
        }
        observer.update(&view);
    }
    assert!(
        observer.inferred_enemy_cities() > 1.8 && observer.inferred_enemy_cities() < 2.2,
        "inferred={}",
        observer.inferred_enemy_cities()
    );
}

#[test]
fn the_actions_are_the_moves_that_the_game_accepts() {
    let setup = random_map(&[1, 2], 5);
    let mut game = Game::new(&setup).unwrap();
    let mut rng = fastrand::Rng::with_seed(5);
    let frame = Frame::random(setup.grid, &mut rng);
    let mut observer = Observer::new(&game.view(0, false), frame).unwrap();
    let mut moved = 0;
    for _ in 0..300 {
        let actions = observer.actions();
        let action = actions.get(usize::from(rng.u16(..)) % actions.len().max(1));
        let attack = action.map(|&action| observer.frame().attack(action.into()).unwrap());
        if let Some(attack) = attack {
            game.push_attack(0, attack, 1);
            moved += 1;
        }
        game.tick();
        observer.moved(attack);
        observer.update(&game.view(0, false));
    }
    assert_eq!(game.moves().len(), moved);
    assert!(moved > 200);
}

#[test]
fn small_board_may_hide_general_does_not_mask_close_generals() {
    let setup: Setup = "A . . . .\n. . . . .\n. . . . B".parse().unwrap();
    let game = Game::new(&setup).unwrap();
    let view = game.view(0, false);
    let observer = Observer::new(&view, Frame::new(setup.grid).unwrap()).unwrap();
    assert!(observer.may_hide_general(setup.generals[1]));
}

#[test]
fn directional_edge_preserves_threat_on_movable_own_tile_and_fogged_city_defense() {
    let setup: Setup = "A . B . .".parse().unwrap();
    let game = Game::new(&setup).unwrap();
    let mut view = game.view(0, false);
    view.armies[0] = 5;
    view.terrain[1] = Terrain::Player(1);
    view.armies[1] = 20;
    let frame = Frame::new(view.grid).unwrap();
    let observer = Observer::new(&view, frame.clone()).unwrap();
    let mut inputs = vec![0.0; TOKENS * INPUTS];
    observer.encode(&mut inputs);
    let slot = frame.slot(0);
    let cell = &inputs[slot / CELLS * INPUTS + slot % CELLS * CHANNELS..];
    let right = 36 + 3 * 4;
    assert!(
        cell[right] < 0.0,
        "movable tile facing stronger enemy must keep -1.0 threat signal"
    );
}

#[test]
fn observation_schema_controls_globals_5_and_propagates_to_opponent() {
    let setup = random_map(&[1, 2], 7);
    let mut game = Game::new(&setup).unwrap();
    let frame = Frame::new(setup.grid).unwrap();
    let mut v2 = Observer::new(&game.view(0, false), frame.clone())
        .unwrap()
        .with_schema(ObservationSchema::LegacyTurnLog);
    let mut v3 = Observer::new(&game.view(0, false), frame.clone())
        .unwrap()
        .with_schema(ObservationSchema::SeatTiePriority);
    let mut v3_seat1 = Observer::new(&game.view(1, false), frame)
        .unwrap()
        .with_schema(ObservationSchema::SeatTiePriority);

    for turn in 0_u16..=4 {
        if turn > 0 {
            game.tick();
            v2.update(&game.view(0, false));
            v3.update(&game.view(0, false));
            v3_seat1.update(&game.view(1, false));
        }
        let (mut in_v2, mut in_v3, mut in_v3_1) = (
            vec![0.0; TOKENS * INPUTS],
            vec![0.0; TOKENS * INPUTS],
            vec![0.0; TOKENS * INPUTS],
        );
        v2.encode(&mut in_v2);
        v3.encode(&mut in_v3);
        v3_seat1.encode(&mut in_v3_1);

        let g5_v2 = in_v2[CELLS * CHANNELS + 5];
        let g5_v3 = in_v3[CELLS * CHANNELS + 5];
        let g5_v3_1 = in_v3_1[CELLS * CHANNELS + 5];
        let expected_turn_log = f32::from(turn).ln_1p() / 8.0;
        assert!((g5_v2 - expected_turn_log).abs() < 1e-6);
        assert_eq!(g5_v3, if turn % 2 == 0 { 1.0 } else { 0.0 });
        assert_eq!(g5_v3_1, if turn % 2 == 1 { 1.0 } else { 0.0 });
    }

    let opp = v2.with_min_general_distance(Some(2)).opponent(&game);
    assert_eq!(opp.schema(), ObservationSchema::LegacyTurnLog);
    assert_eq!(opp.min_general_distance, Some(2));
}

#[test]
fn duplicate_same_turn_update_does_not_corrupt_history() {
    let setup = random_map(&[1, 2], 11);
    let mut game = Game::new(&setup).unwrap();
    let frame = Frame::new(setup.grid).unwrap();
    let mut clean = Observer::new(&game.view(0, false), frame.clone()).unwrap();
    let mut dup = Observer::new(&game.view(0, false), frame).unwrap();
    // Simulate Rollout::new calling Seat::from_view(turn 0) followed by watch(turn 0).
    dup.update(&game.view(0, false));
    game.tick();
    clean.update(&game.view(0, false));
    dup.update(&game.view(0, false));
    let (mut a, mut b) = (vec![0.0; TOKENS * INPUTS], vec![0.0; TOKENS * INPUTS]);
    clean.encode(&mut a);
    dup.encode(&mut b);
    assert_eq!(a, b);
}

#[test]
fn joined_land_allows_owned_city_and_blocks_neutral_city() {
    let setup: Setup = "A 50 . . . . . . . . B".parse().unwrap();
    let game = Game::new(&setup).unwrap();
    let mut view = game.view(0, false);
    let frame = Frame::new(view.grid).unwrap();
    let neutral_obs = Observer::new(&view, frame.clone()).unwrap();
    let neutral_joined = neutral_obs.joined_land();
    assert!(
        !neutral_joined[2],
        "neutral city must block enemy land reachability"
    );

    // Now mark tile 1 as an owned enemy city.
    view.terrain[1] = Terrain::Player(1);
    view.armies[1] = 10;
    let owned_obs = Observer::new(&view, frame).unwrap();
    let owned_joined = owned_obs.joined_land();
    assert!(
        owned_joined[2],
        "owned city must not block land reachability"
    );
}

#[test]
fn min_general_distance_override_unmasks_close_curriculum_generals() {
    let grid = Grid {
        width: 17,
        height: 17,
    };
    let setup = Setup {
        grid,
        generals: vec![0, 3],
        teams: vec![1, 2],
        mountains: vec![],
        cities: vec![],
        neutrals: vec![],
        speed: 1.0,
    };
    let game = Game::new(&setup).unwrap();
    let view = game.view(0, false);
    let frame = Frame::new(view.grid).unwrap();
    let default_obs = Observer::new(&view, frame.clone()).unwrap();
    assert!(
        !default_obs.may_hide_general(setup.generals[1]),
        "default 17x17 board masks distance-3 general"
    );
    let close_obs = Observer::new(&view, frame)
        .unwrap()
        .with_min_general_distance(Some(2));
    assert!(
        close_obs.may_hide_general(setup.generals[1]),
        "explicit min_general_distance=2 must keep distance-3 general eligible"
    );
}
