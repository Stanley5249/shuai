//! Compares ways to guess the hidden position in the same games, without a search.

use std::error::Error;

use fastrand::Rng;
use serde_json::json;
use shuai_net::Network;

use super::{Searcher, Settings, Side, Turn, World, overlap};
use crate::ppo::Start;
use crate::practice::tick_with_moves;

/// Ticks between two looks at the guesses.
const INTERVAL: u32 = 8;
/// Guesses to compare with the truth at each look.
const LOOKS: usize = 16;

struct Tracked {
    map: u64,
    truth: World,
    limit: u32,
    /// For each player, one side for each way to guess. The first one moves.
    sides: [Vec<Side>; 2],
}

/// Plays the policy against itself and prints how well each of the `settings` guesses.
pub fn track(
    python: &str,
    network: &Network,
    seed: u64,
    games: usize,
    last_turn: u32,
    settings: &[Settings],
) -> Result<(), Box<dyn Error>> {
    let mut searcher = Searcher::start(python, network)?;
    let mut running: Vec<Tracked> = (seed..seed + games as u64)
        .map(|map| {
            let start = Start::new(map, 1.0, 0.0);
            let sides = [0, 1].map(|player| {
                let side = |(index, &one): (usize, &Settings)| {
                    let quiet = Settings { games: 0, ..one };
                    let rng = Rng::with_seed(1000 * map + index as u64);
                    Side::new(start.seats[player].clone(), quiet, None, rng)
                };
                settings.iter().enumerate().map(side).collect()
            });
            Tracked {
                map,
                limit: start.limit.min(last_turn),
                truth: World {
                    game: start.game,
                    seats: start.seats,
                },
                sides,
            }
        })
        .collect();
    while !running.is_empty() {
        let mut turns: Vec<Turn<'_>> = Vec::new();
        for one in &mut running {
            for side in one.sides.iter_mut().flatten() {
                turns.push(Turn {
                    view: one.truth.game.view(side.seat.player, false),
                    side,
                    truth: None,
                });
            }
        }
        let moves = searcher.decide(&mut turns)?;
        for (one, moves) in running.iter_mut().zip(moves.chunks(2 * settings.len())) {
            let turn = one.truth.game.turn();
            if turn.is_multiple_of(INTERVAL) {
                for (index, side) in (one.sides.iter_mut())
                    .flat_map(|sides| sides.iter_mut().enumerate())
                    .filter(|(_, side)| !side.seat.observer.is_decided())
                {
                    let player = side.seat.player;
                    let enemy = 1 - player;
                    let home = one.truth.game.view(enemy, false).generals[enemy];
                    let worlds = side.worlds(&side.outputs.clone(), LOOKS, None);
                    let found = (worlds.iter())
                        .filter(|world| world.game.view(enemy, false).generals[enemy] == home)
                        .count();
                    let shared: f32 = (worlds.iter())
                        .map(|world| overlap(&world.game, &one.truth.game, enemy))
                        .sum();
                    println!(
                        "{}",
                        json!({"map": one.map, "player": player, "turn": turn, "way": index,
                            "worlds": worlds.len(), "found": found, "overlap": shared,
                            "met": side.seat.first_contact.is_some(),
                            "sees_home": side.seat.observer.enemy_home().is_some()})
                    );
                }
            }
            let executed = tick_with_moves(&mut one.truth.game, [moves[0], moves[settings.len()]]);
            for (player, sides) in one.sides.iter_mut().enumerate() {
                for side in sides {
                    side.seat.observer.moved(executed[player]);
                    side.seat.update(&one.truth.game);
                }
            }
        }
        running.retain(|one| {
            one.truth.game.winning_team().is_none() && one.truth.game.turn() < one.limit
        });
    }
    Ok(())
}
