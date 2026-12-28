//! Rules that no recorded game shows, on maps of one row.

use crate::game::{Attack, Defeat, Game, as_owner};
use crate::setup::Setup;
use crate::view::Terrain;

/// Starts a game where some players own more `land`, given as tile, owner and army.
fn game(map: &str, teams: &[u8], land: &[(usize, usize, i32)]) -> Game {
    let mut setup: Setup = map.parse().unwrap();
    setup.teams = teams.to_vec();
    let mut game = Game::new(&setup).unwrap();
    for &(tile, owner, army) in land {
        game.terrain[tile] = as_owner(owner);
        game.armies[tile] = army;
    }
    game.refresh_visibility();
    game
}

fn attack(game: &mut Game, player: usize, start: usize, end: usize) {
    let half = false;
    game.push_attack(player, Attack { start, end, half }, 1);
}

fn owners(game: &Game) -> Vec<Option<usize>> {
    (0..game.grid().size())
        .map(|tile| game.owner(tile))
        .collect()
}

fn movers(game: &Game) -> Vec<usize> {
    game.moves().iter().map(|step| step.player).collect()
}

#[test]
fn players_who_take_each_others_general_swap_their_land() {
    let land = [(0, 0, 9), (1, 1, 6), (2, 1, 5), (3, 2, 4)];
    let mut close = game("A B . C D", &[1, 2, 3, 4], &land);
    for (player, start, end) in [(0, 0, 1), (1, 1, 0), (2, 3, 4)] {
        attack(&mut close, player, start, end);
    }
    let defeat = Defeat {
        player: 3,
        killer: Some(2),
    };
    assert_eq!(close.tick(), [defeat]);
    assert_eq!(movers(&close), [0, 1, 2]);
    assert_eq!(owners(&close), [1, 0, 0, 2, 2].map(Some));
    assert_eq!(close.armies, [4, 7, 3, 1, 2]);
    assert_eq!(close.players[0].general, Some(1));

    let land = [(0, 0, 3), (1, 1, 6), (2, 0, 9), (3, 1, 2)];
    let mut apart = game("A . . B", &[1, 2], &land);
    attack(&mut apart, 0, 2, 3);
    attack(&mut apart, 1, 1, 0);
    assert_eq!(apart.tick(), []);
    assert_eq!(owners(&apart), [1, 0, 1, 0].map(Some));
    assert_eq!(apart.armies, [2, 1, 1, 6]);
}

#[test]
fn a_move_needs_the_army_that_earlier_moves_leave() {
    // Player 1 attacks tile 1 before player 0 leaves it for the empty tile or the ally.
    for (army, target, moves) in [(9, Terrain::Empty, 1), (4, as_owner(2), 2)] {
        let land = [(0, 1, army), (1, 0, 3), (2, 2, 5)];
        let mut game = game(". . . A B C", &[1, 2, 1], &land);
        game.terrain[2] = target;
        attack(&mut game, 0, 1, 2);
        attack(&mut game, 1, 0, 1);
        game.tick();
        assert_eq!(game.moves().len(), moves);
        assert_eq!((game.terrain[2], game.armies[2]), (target, 5));
    }
}

#[test]
fn only_an_ally_takes_a_tile_with_one_army() {
    for (army, owner, taker, moves) in [
        (1, 2, 0, vec![(0, 1)]),
        // These attacks do nothing, so the next one runs on the same turn.
        (0, 2, 2, vec![(2, 3)]),
        (1, 1, 1, vec![(2, 3)]),
        (1, 0, 0, vec![(2, 3)]),
    ] {
        let land = [(0, 0, army), (1, owner, 3), (2, 0, 5)];
        let mut game = game(". . A . B C", &[1, 2, 1], &land);
        attack(&mut game, 0, 0, 1);
        attack(&mut game, 0, 2, 3);
        game.tick();
        assert_eq!((game.owner(1), game.armies[1]), (Some(taker), 3));
        let ran: Vec<_> = (game.moves().iter())
            .map(|step| (step.start, step.end))
            .collect();
        assert_eq!(ran, moves);
    }
}

#[test]
fn a_game_that_stands_still_or_lasts_too_long_goes_to_the_largest_player() {
    for (moves, turns) in [(false, 3), (true, 52)] {
        let mut game = game("A . B C", &[1, 2, 3], &[(0, 0, 5), (2, 1, 9), (3, 2, 5)]);
        // A game may last 50,000 turns, and 2,000 without a move.
        game.speed = 0.001;
        while game.winning_team().is_none() {
            let turn = game.turn();
            if moves && turn.is_multiple_of(3) {
                let (start, end) = if game.armies[1] < 2 { (2, 1) } else { (1, 2) };
                attack(&mut game, 1, start, end);
            }
            let defeats = [0, 2].map(|player| Defeat {
                player,
                killer: None,
            });
            let is_over = turn + 1 == turns;
            assert_eq!(game.tick(), defeats[..if is_over { 2 } else { 0 }]);
        }
        assert_eq!(game.exits(), [(0, turns - 1), (2, turns - 1)]);
        assert_eq!((game.turn(), game.winning_team()), (turns, Some(2)));
    }
}

#[test]
fn land_goes_to_an_ally_or_counts_for_whoever_destroyed_most() {
    let four = [1, 2, 3, 4];
    for (teams, armies, heir, killer) in [
        (four, (10, 6), None, Some(2)),
        (four, (1, 2), None, Some(2)),
        (four, (4, 4), None, Some(1)),
        (four, (1, 1), None, None),
        (four, (6, 2), None, Some(1)),
        ([1, 2, 1, 1], (10, 1), Some(2), None),
    ] {
        let land = [(0, 1, armies.0), (1, 0, 3), (3, 0, 8), (4, 2, armies.1)];
        let mut game = game("B . A . C D", &teams, &land);
        attack(&mut game, 1, 0, 1);
        if teams == four {
            attack(&mut game, 2, 4, 3);
        }
        game.tick();
        attack(&mut game, 0, 2, 3);
        game.surrender(0);
        game.surrender(0);
        attack(&mut game, 0, 2, 3);
        assert_eq!(game.queue(0).count(), 0);
        assert_eq!(game.exits(), [(0, 1)]);
        while game.exits().len() < 2 {
            assert_eq!(game.owner(2), Some(0));
            game.tick();
        }
        assert_eq!((game.owner(2), game.owner(3)), (heir, heir));
        assert_eq!(game.cities, [2]);
        let gone = (game.scores().into_iter()).find(|score| score.player == 0);
        assert_eq!(gone.unwrap().release_progress, None);
        let killers: Vec<usize> = (0..4)
            .filter(|&player| game.players[player].has_kill)
            .collect();
        assert_eq!(killers, Vec::from_iter(killer));
    }
}

#[test]
fn fog_hides_the_fall_of_a_general_until_someone_sees_its_tile() {
    let mut game = game("40 B C . . . A", &[1, 2, 3], &[(1, 1, 9), (3, 0, 1)]);
    let look = |game: &mut Game, owner| {
        game.terrain[3] = owner;
        game.tick();
        let view = game.view(0, false);
        (view.terrain[0], view.terrain[2])
    };
    // Seeing the general before it falls tells nothing about its fall.
    assert_eq!(look(&mut game, as_owner(0)).1, as_owner(2));
    attack(&mut game, 1, 1, 2);
    let hidden = (Terrain::FogObstacle, Terrain::Fog);
    assert_eq!(look(&mut game, Terrain::Empty), hidden);
    assert_eq!(look(&mut game, as_owner(0)).1, as_owner(1));
    let known = (Terrain::FogObstacle, Terrain::FogObstacle);
    assert_eq!(look(&mut game, Terrain::Empty), known);
}

#[test]
fn combat_matches_pairwise_attrition() {
    for source in 2..=16 {
        for defender in 0..=16 {
            for half in [false, true] {
                let mut game = game("A . . B", &[1, 2], &[(1, 0, source), (2, 1, defender)]);
                game.push_attack(
                    0,
                    Attack {
                        start: 1,
                        end: 2,
                        half,
                    },
                    1,
                );
                game.tick();

                let sent = if half { source / 2 } else { source - 1 };
                let casualties = sent.min(defender);
                let remaining = sent + defender - 2 * casualties;
                assert_eq!(game.army(1), source - sent);
                assert_eq!(game.army(2), remaining);
                assert_eq!(game.owner(2), Some(usize::from(defender >= sent)));
            }
        }
    }
}

#[test]
fn production_stacks_on_farm_turns() {
    let mut game = game("A . 40 45 B", &[1, 2], &[(1, 0, 1), (2, 0, 1)]);
    for turn in 1..=100 {
        game.tick();
        let farm = turn / 50;
        let recruit = turn / 2;
        assert_eq!(game.army(0), 1 + farm + recruit);
        assert_eq!(game.army(1), 1 + farm);
        assert_eq!(game.army(2), 1 + farm + recruit);
        assert_eq!(game.army(3), 45);
    }
}

#[test]
fn equal_attacks_on_empty_land_alternate_priority() {
    for first in [0, 1] {
        let mut game = game("A . B", &[1, 2], &[(0, 0, 4), (2, 1, 4)]);
        if first == 1 {
            game.tick();
        }
        attack(&mut game, 0, 0, 1);
        attack(&mut game, 1, 2, 1);
        game.tick();
        assert_eq!(movers(&game), [first, 1 - first]);
        assert_eq!(game.owner(1), Some(first));
        assert_eq!(game.army(1), 0);
    }
}

#[test]
fn a_city_taken_before_turn_fifty_receives_both_increments() {
    let mut game = game("A 23 B", &[1, 2], &[]);
    for _ in 0..49 {
        game.tick();
    }
    assert_eq!(game.army(0), 25);
    attack(&mut game, 0, 0, 1);
    game.tick();
    assert_eq!(game.turn(), 50);
    assert_eq!(game.owner(1), Some(0));
    assert_eq!(game.army(1), 3);
    assert_eq!(game.army(0), 3);
}

#[test]
fn simultaneous_double_swap_handles_two_pairs_in_one_tick() {
    // Two disjoint general swaps in a 4-player game: 0<->1 and 2<->3.
    let land = [(0, 0, 10), (1, 1, 8), (3, 2, 12), (4, 3, 9)];
    let mut game = game("A B . C D", &[1, 2, 3, 4], &land);
    attack(&mut game, 0, 0, 1);
    attack(&mut game, 1, 1, 0);
    attack(&mut game, 2, 3, 4);
    attack(&mut game, 3, 4, 3);
    assert_eq!(game.tick(), []);
    assert_eq!(game.players[0].general, Some(1));
    assert_eq!(game.players[1].general, Some(0));
    assert_eq!(game.players[2].general, Some(4));
    assert_eq!(game.players[3].general, Some(3));
    assert_eq!(game.players[0].home, 1);
    assert_eq!(game.players[1].home, 0);
}

#[test]
fn fallen_swapped_general_stays_hidden_in_fog_until_observed() {
    // P0 and P1 swap generals at tiles 0 and 1; P2 (at tile 2) later captures P0's new general
    // at tile 1 while P3 (at tile 6) cannot see tile 1.
    let land = [(0, 0, 10), (1, 1, 8), (2, 2, 25), (6, 3, 5)];
    let mut game = game("A B C . . . D", &[1, 2, 3, 4], &land);
    attack(&mut game, 0, 0, 1);
    attack(&mut game, 1, 1, 0);
    game.tick();
    assert_eq!(game.players[0].general, Some(1));
    assert_eq!(game.players[0].home, 1);
    // P2 captures P0's new general at tile 1 out of P3's vision.
    attack(&mut game, 2, 2, 1);
    let defeats = game.tick();
    assert_eq!(
        defeats,
        [Defeat {
            player: 0,
            killer: Some(2)
        }]
    );
    // P3 has never seen tile 1 after it fell, so it must remain plain Fog, not FogObstacle.
    assert_eq!(game.view(3, false).terrain[1], Terrain::Fog);
}

#[test]
fn release_land_ignores_living_player_and_refreshes_visibility() {
    let mut game = game("A . . B C", &[1, 2, 3], &[(0, 0, 5), (3, 1, 5), (4, 2, 5)]);
    // Living player is a no-op.
    game.release_land(1);
    assert_eq!(game.players[1].general, Some(3));
    assert_eq!(game.owner(3), Some(1));
    // Dead player immediately updates visibility for everyone.
    game.surrender(1);
    game.release_land(1);
    assert_eq!(game.owner(3), None);
    assert_eq!(game.view(1, false).terrain[3], Terrain::Fog);
}

#[test]
fn extreme_speed_keeps_release_progress_finite_and_expires_land() {
    for speed in [0.001, 1e9] {
        let mut setup: Setup = "A . B C".parse().unwrap();
        setup.speed = speed;
        let mut game = Game::new(&setup).unwrap();
        game.surrender(1);
        for score in game.scores() {
            if let Some(progress) = score.release_progress {
                assert!(progress.is_finite(), "speed={speed} progress={progress}");
            }
        }
        if speed < 1.0 {
            game.tick();
            assert_eq!(
                game.owner(2),
                None,
                "low-speed surrendered land must expire"
            );
        }
    }
}

#[test]
fn timeout_preserves_winning_team_and_breaks_army_ties_by_land() {
    // Team 1 has two living players; P0 has the largest army, P1 is P0's teammate.
    let mut g = game("A B . C", &[1, 1, 2], &[(0, 0, 9), (1, 1, 2), (3, 2, 5)]);
    g.speed = 0.001;
    while g.winning_team().is_none() {
        g.tick();
    }
    assert_eq!(g.winning_team(), Some(1));
    assert!(!g.is_dead(0) && !g.is_dead(1));
    assert!(g.is_dead(2));

    // Equal army (10 vs 10): player 0 owns 2 tiles, player 1 owns 1 tile -> player 0 wins.
    let mut tie = game("A . B", &[1, 2], &[(0, 0, 5), (1, 0, 5), (2, 1, 10)]);
    tie.speed = 0.001;
    while tie.winning_team().is_none() {
        tie.tick();
    }
    assert_eq!(tie.winning_team(), Some(1));
}

#[test]
fn negative_city_army_is_rejected_and_halving_does_not_overflow() {
    let mut setup: Setup = "A 40 B".parse().unwrap();
    setup.cities[0].army = -5;
    assert_eq!(
        Game::new(&setup).unwrap_err(),
        crate::setup::SetupError::Army(-5)
    );

    let mut game = game("A . B", &[1, 2], &[(0, 0, i32::MAX)]);
    game.push_attack(
        0,
        Attack {
            start: 0,
            end: 1,
            half: true,
        },
        1,
    );
    game.tick();
    assert_eq!(game.owner(1), Some(0));
    assert_eq!(game.army(1), i32::MAX / 2);
}

#[test]
fn from_self_play_round_trips_timeout_and_leave_games() {
    // 1. Timeout game (speed 1.0 idle timeout at 2,001 ticks)
    let setup: Setup = "A . B".parse().unwrap();
    let mut g = Game::new(&setup).unwrap();
    g.armies[0] = 9;
    g.armies[2] = 3;
    while g.winning_team().is_none() {
        g.tick();
    }
    let json = serde_json::json!({
        "game_id": "timeout-1",
        "setup": setup,
        "end_tick": g.turn(),
        "winner": g.winning_team().map(|t| usize::from(t - 1)),
        "move_count": g.moves().len(),
        "moves": g.moves(),
        "exits": g.exits(),
    });
    let (replay, end_tick) =
        crate::replay::Replay::from_self_play(&serde_json::to_vec(&json).unwrap()).unwrap();
    assert_eq!(end_tick, g.turn());
    assert_eq!(replay.finish().turn(), g.turn());

    // 2. Leave without any later moves
    let setup2: Setup = "A . B".parse().unwrap();
    let mut g2 = Game::new(&setup2).unwrap();
    for _ in 0..6 {
        g2.tick();
    }
    g2.leave(1);
    g2.tick();
    let json2 = serde_json::json!({
        "game_id": "leave-1",
        "setup": setup2,
        "end_tick": g2.turn(),
        "winner": g2.winning_team().map(|t| usize::from(t - 1)),
        "move_count": g2.moves().len(),
        "moves": g2.moves(),
        "exits": g2.exits(),
    });
    let (_, end_tick2) =
        crate::replay::Replay::from_self_play(&serde_json::to_vec(&json2).unwrap()).unwrap();
    assert_eq!(end_tick2, g2.turn());
}

#[test]
fn arena_rejects_mismatched_bot_count() {
    let setup: Setup = "A . B".parse().unwrap();
    let mut one: [Box<dyn crate::bot::Bot>; 1] = [Box::new(|_: &crate::view::View| None)];
    crate::arena::play(&setup, &mut one, 10).unwrap_err();
}
