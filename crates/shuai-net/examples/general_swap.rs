//! Checks the double capture in `JowFbdvuM` and scores one decision against a fixed raid.

use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;

use clap::Parser;
use shuai_net::{Network, Shuai};
use shuai_sim::prelude::*;

/// Score one decision of a network against a fixed raid.
#[derive(Parser)]
struct Args {
    /// The weights to score.
    weights: PathBuf,
    /// The original `JowFbdvuM.gior`, to check the simulator against it.
    replay: Option<PathBuf>,
}

fn full(start: usize, end: usize) -> Attack {
    Attack {
        start,
        end,
        half: false,
    }
}

fn choices(view: &View) -> Vec<Option<Attack>> {
    let mut moves = vec![None];
    for start in 0..view.grid.size() {
        if view.is_mine(start) && view.armies[start] > 1 {
            for end in view.grid.neighbors(start) {
                if view.terrain[end] != Terrain::Mountain {
                    for half in [false, true] {
                        moves.push(Some(Attack { start, end, half }));
                    }
                }
            }
        }
    }
    moves
}

fn branch(game: &Game, player: usize, raid: Option<Attack>, response: Option<Attack>) -> Game {
    let mut next = game.clone();
    if let Some(step) = raid {
        next.push_attack(1 - player, step, 1);
    }
    if let Some(step) = response {
        next.push_attack(player, step, 1);
    }
    next.tick();
    next
}

fn score(game: &Game, player: usize) -> (i64, u32) {
    let score = game
        .scores()
        .into_iter()
        .find(|s| s.player == player)
        .expect("player is on the leaderboard");
    (score.army, score.land)
}

fn check_replay(replay: &Replay) {
    assert_eq!(replay.id, "JowFbdvuM");
    let mut playback = replay.play();
    for _ in 0..137 {
        playback.tick();
    }
    let game = playback.game();
    assert_eq!(game.turn(), 137);
    assert_eq!([score(game, 0), score(game, 1)], [(70, 32), (67, 38)]);
    let raids = [full(289, 310), full(91, 70)];
    for player in 0..2 {
        let options = choices(&game.view(player, false));
        let safe: Vec<_> = options
            .iter()
            .copied()
            .filter(|&step| !branch(game, player, Some(raids[1 - player]), step).is_dead(player))
            .collect();
        let mut expected = vec![Some(raids[player])];
        if player == 0 {
            expected.push(Some(Attack {
                half: true,
                ..raids[player]
            }));
        }
        assert_eq!(safe, expected);
        println!(
            "replay seat {player}: {}/{} survive {safe:?}",
            safe.len(),
            options.len()
        );
    }
    playback.tick();
    let after = playback.game();
    assert_eq!(after.moves(), &replay.moves[..after.moves().len()]);
    assert_eq!(after.view(0, true).generals, [Some(310), Some(70)]);
    assert_eq!([after.army(310), after.army(70)], [20, 8]);
    assert_eq!([score(after, 0), score(after, 1)], [(57, 38), (39, 32)]);
}

fn fixture(player: u8, turn: u32, reserve: i32) -> Game {
    let us = Terrain::Player(player);
    let them = Terrain::Player(1 - player);
    Game::resume(Position {
        grid: Grid {
            width: 7,
            height: 1,
        },
        turn,
        terrain: vec![us, us, them, Terrain::Empty, us, them, them],
        armies: vec![12, 10, 18, 0, 30, 10, reserve],
        generals: if player == 0 { [1, 5] } else { [5, 1] },
        cities: vec![],
    })
}

fn forces_win(game: &Game, player: usize) -> bool {
    let replies = choices(&game.view(1 - player, false));
    choices(&game.view(player, false)).into_iter().any(|step| {
        replies
            .iter()
            .all(|&reply| branch(game, player, reply, step).is_dead(1 - player))
    })
}

fn evaluate(network: &Arc<Network>) {
    for reserve in [1, 60] {
        let mut hits = [0; 2];
        for seat in [0, 1] {
            let player = usize::from(seat);
            for turn in [136, 137] {
                let game = fixture(seat, turn, reserve);
                let view = game.view(player, false);
                let outcome = |step| {
                    let next = branch(&game, player, Some(full(2, 1)), step);
                    (
                        !next.is_dead(player),
                        !next.is_dead(player) && forces_win(&next, player),
                        score(&next, player).0 - score(&next, 1 - player).0,
                    )
                };
                let best = choices(&view)
                    .into_iter()
                    .map(outcome)
                    .max()
                    .expect("pass is always legal");
                let swap = outcome(Some(full(4, 5)));
                let defend = outcome(Some(full(0, 1)));
                assert!(swap.0 && defend.0);
                assert!(!swap.1);
                assert_eq!(defend.1, reserve == 1);
                assert_eq!(best, swap.max(defend));
                assert_eq!(swap > defend, reserve == 60);
                for (i, mut bot) in [
                    Shuai::raw(network.clone(), network.schema()),
                    Shuai::planned(network.clone(), network.schema()),
                ]
                .into_iter()
                .enumerate()
                {
                    let step = bot.decide(&view);
                    let result = outcome(step);
                    hits[i] += usize::from(result == best);
                    println!(
                        "reserve={reserve} seat={seat} tick={turn} {} {step:?} survives={} forces_win={} lead={} swap={} defend={}",
                        ["raw", "planned"][i],
                        result.0,
                        result.1,
                        result.2,
                        swap.2,
                        defend.2
                    );
                }
            }
        }
        println!(
            "reserve={reserve} best response: raw={}/4 planned={}/4",
            hits[0], hits[1]
        );
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    if let Some(path) = args.replay {
        check_replay(&Replay::decode(&std::fs::read(path)?)?);
    }
    evaluate(&Arc::new(Network::decode(&std::fs::read(args.weights)?)?));
    Ok(())
}
