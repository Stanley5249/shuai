//! Runs [`Execution`] against the simulator over a slow connection, in virtual time.

use std::collections::VecDeque;

use fastrand::Rng;
use shuai_sim::opening::{Opening, OpeningMove, ROUND};
use shuai_sim::prelude::*;

use super::execution::{Execution, Progress, Step, Tile};

/// Milliseconds between ticks.
const TICK: u32 = 500;
/// What the network needs one way in live matches.
const USUAL: u32 = 110;

/// How one opening went.
struct Played {
    /// Whether the plan reported that every move is proved.
    is_complete: bool,
    /// The moves that the server ran.
    ran: Vec<OpeningMove>,
    /// Tiles owned at the end of the round, without the general.
    land: usize,
}

/// Plays an opening against `enemy`. An update or attack takes as long as
/// `down` or `up` says for the turn it is sent on, and never overtakes the one before it.
fn play(
    setup: &Setup,
    opening: &Opening,
    mut enemy: impl Bot,
    mut down: impl FnMut(usize) -> u32,
    mut up: impl FnMut(usize) -> u32,
) -> Played {
    let mut game = Game::new(setup).unwrap();
    let mut execution = Execution::new(&opening.moves);
    let mut end = None;
    let mut land = 0;
    let mut updates: VecDeque<(u32, View)> = VecDeque::new();
    let mut attacks: VecDeque<(u32, Attack, i64)> = VecDeque::new();
    let (mut last_update, mut last_attack) = (0, 0);
    for now in (1..=2 * u32::try_from(ROUND).unwrap()).map(|tick| tick * TICK) {
        while let Some((at, view)) = updates.pop_front_if(|(at, _)| *at < now) {
            let progress = Progress {
                turn: view.turn.into(),
                attack_index: Some(view.attack_index),
                tile: |tile: usize| Tile {
                    owned: view.terrain[tile] == Terrain::Player(0),
                    army: view.armies[tile].into(),
                },
            };
            if end.is_none()
                && let Err(deviation) = execution.observe(&progress)
            {
                end = Some(Step::Deviated(deviation));
            }
            while end.is_none() {
                match execution.next_step(&progress) {
                    Step::Attack(next) => {
                        last_attack = last_attack.max(at + up(view.turn as usize));
                        let attack = Attack {
                            start: next.from,
                            end: next.to,
                            half: next.half,
                        };
                        attacks.push_back((last_attack, attack, next.attack_index.into()));
                    }
                    Step::Wait(_) => break,
                    step => end = Some(step),
                }
            }
        }
        while let Some((_, attack, index)) = attacks.pop_front_if(|(at, ..)| *at < now) {
            game.push_attack(0, attack, index);
        }
        if let Some(attack) = enemy.decide(&game.view(1, false)) {
            game.push_attack(1, attack, now.into());
        }
        game.tick();
        last_update = last_update.max(now + down(game.turn() as usize));
        updates.push_back((last_update, game.view(0, false)));
        if game.turn() as usize == ROUND {
            let owned = (0..setup.grid.size()).filter(|&tile| game.owner(tile) == Some(0));
            land = owned.count().saturating_sub(1);
        }
    }
    let ran = (game.moves().iter())
        .filter(|ran| ran.player == 0)
        .map(|ran| OpeningMove {
            turn: ran.turn as usize,
            start: ran.start,
            end: ran.end,
            half: ran.half,
        })
        .collect();
    Played {
        is_complete: end == Some(Step::Complete),
        ran,
        land,
    }
}

/// Plans whose waves overlap, or leave the general on two turns in a row.
const TANGLED_MAPS: [u64; 5] = [82, 86, 98, 103, 142];

fn plans() -> Vec<(Setup, Opening)> {
    (0..20)
        .chain(TANGLED_MAPS)
        .map(|seed| {
            let setup = random_map(&[0, 1], seed);
            let view = Game::new(&setup).unwrap().view(0, false);
            let opening = Opening::for_view(&view).unwrap();
            (setup, opening)
        })
        .collect()
}

/// Returns how many turns after its plan each move ran, and checks that each ran at most
/// once. A late plan may skip a move over its own land, and a complete one took the rest.
fn ticks_late(opening: &Opening, played: &Played) -> Vec<usize> {
    assert!(played.is_complete, "the plan should finish");
    let mut planned = opening.moves.iter();
    (played.ran.iter())
        .map(|ran| {
            let planned = (planned.find(|next| (next.start, next.end) == (ran.start, ran.end)))
                .unwrap_or_else(|| panic!("{ran:?} is not the next move"));
            assert!(ran.turn >= planned.turn, "{ran:?} ran before {planned:?}");
            ran.turn - planned.turn
        })
        .collect()
}

/// Nothing can be queued ahead of a wave that had to wait for its armies, or behind a
/// departure from the same tile. Only an update that such a move leaves on may cost turns
/// and land.
#[test]
fn one_late_update_delays_no_move_with_one_before_it() {
    for (setup, opening) in plans() {
        let follows = |turn| {
            (opening.moves.windows(2)).any(|pair| {
                pair[1].turn == turn && pair[0].turn + 1 == turn && pair[0].start != pair[1].start
            })
        };
        for late_turn in 1..ROUND {
            let down = |turn| USUAL + if turn == late_turn { 600 } else { 0 };
            let played = play(&setup, &opening, |_: &View| None, down, |_| USUAL);
            let late = ticks_late(&opening, &played);
            let is_start = opening.moves.iter().any(|next| next.turn == late_turn);
            if !is_start || follows(late_turn) {
                assert_eq!(
                    late,
                    vec![0; opening.moves.len()],
                    "late update {late_turn}"
                );
                assert_eq!(played.land, opening.captures);
            } else {
                assert!(
                    played.land + 2 >= opening.captures,
                    "late update {late_turn}"
                );
            }
        }
    }
}

/// The connection freezes for three seconds and then delivers everything at once.
#[test]
fn a_burst_of_old_updates_does_not_stop_the_plan() {
    for (setup, opening) in plans() {
        for freeze in (10..ROUND).step_by(5) {
            let delay = |turn: usize| match turn.checked_sub(freeze) {
                Some(since @ 0..6) => USUAL + (6 - u32::try_from(since).unwrap()) * TICK,
                _ => USUAL,
            };
            let played = play(&setup, &opening, |_: &View| None, delay, delay);
            ticks_late(&opening, &played);
        }
    }
}

#[test]
fn moves_run_once_and_in_order_over_a_jittery_connection() {
    for (seed, (setup, opening)) in (0..).zip(plans()) {
        let mut random = Rng::with_seed(seed);
        for _ in 0..50 {
            let mut other = random.fork();
            let played = play(
                &setup,
                &opening,
                |_: &View| None,
                |_| USUAL + random.u32(0..800),
                |_| USUAL + other.u32(0..800),
            );
            ticks_late(&opening, &played);
        }
    }
}

/// After a move fails, at most the one already queued behind it still runs. The plan
/// never repeats a move, and never reports land that the enemy kept.
#[test]
fn an_enemy_next_door_stops_the_plan_without_a_replay() {
    let mut stopped = 0;
    for (seed, (mut setup, opening)) in (0..).zip(plans()) {
        let mut random = Rng::with_seed(seed);
        setup.generals[1] = opening.moves[3].end;
        let attacker = |view: &View| {
            let me = Terrain::Player(u8::try_from(view.player).unwrap());
            (0..view.grid.size())
                .filter(|&tile| view.terrain[tile] == me && view.armies[tile] > 1)
                .max_by_key(|&tile| view.armies[tile])
                .and_then(|start| {
                    view.grid
                        .neighbors(start)
                        .find(|&end| {
                            !matches!(
                                view.terrain[end],
                                Terrain::Mountain | Terrain::Fog | Terrain::FogObstacle
                            ) && view.terrain[end] != me
                                && !view.cities.contains(&end)
                        })
                        .map(|end| Attack {
                            start,
                            end,
                            half: false,
                        })
                })
        };
        let played = play(
            &setup,
            &opening,
            attacker,
            |_| USUAL + random.u32(0..400),
            |_| USUAL,
        );
        let mut planned = opening.moves.iter();
        for ran in &played.ran {
            assert!(
                planned.any(|next| (next.start, next.end) == (ran.start, ran.end)),
                "map {seed} repeats {ran:?}"
            );
        }
        if !played.is_complete {
            stopped += 1;
        }
    }
    assert!(stopped >= 15, "only {stopped} of 20 plans met the enemy");
}
