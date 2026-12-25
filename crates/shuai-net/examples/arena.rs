//! Plays two bots against each other and reports who wins.
//!
//! ```text
//! just arena fighter expander [games]
//! SHUAI_NETWORK=networks/shuai.safetensors just arena shuai fighter
//! ```
//!
//! Each map is played twice with the bots on swapped sides, so an unfair map helps both.
//! The games that the first bot did not win come with the address that repeats them in the
//! lab.

use std::error::Error;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use shuai_net::{Network, Shuai};
use shuai_sim::prelude::*;

const LAB: &str = "http://127.0.0.1:8080";
const MAX_TURNS: u32 = 2000;
const LISTED: usize = 10;

struct Outcome {
    number: u64,
    /// Which of the two bots won, or `None` for a game without a winner in time.
    winner: Option<usize>,
    turns: u32,
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [first, second, options @ ..] = arguments.as_slice() else {
        return Err("name two bots".into());
    };
    let names = [first.as_str(), second.as_str()];
    let mut roster = Roster::default();
    if let Ok(path) = std::env::var("SHUAI_NETWORK") {
        Shuai::join(
            &mut roster,
            Arc::new(Network::decode(&std::fs::read(path)?)?),
        );
    }
    for name in names {
        if roster.create(name).is_none() {
            return Err(format!("there is no bot named {name}, only {roster:?}").into());
        }
    }
    let games: u64 = options.first().map_or(Ok(200), |games| games.parse())?;

    let started = Instant::now();
    let next_game = AtomicU64::new(0);
    let threads = std::thread::available_parallelism()?.get().div_ceil(2);
    let mut outcomes: Vec<Outcome> = std::thread::scope(|scope| {
        let play_some = || {
            std::iter::repeat_with(|| next_game.fetch_add(1, Ordering::Relaxed))
                .take_while(|number| *number < games)
                .map(|number| play_one(&roster, names, number))
                .collect::<Vec<_>>()
        };
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(play_some)).collect();
        (workers.into_iter())
            .flat_map(|worker| worker.join().expect("a match does not panic"))
            .collect()
    });
    outcomes.sort_unstable_by_key(|outcome| outcome.number);

    let count = |winner| (outcomes.iter().filter(|outcome| outcome.winner == winner)).count();
    println!(
        "{first} {} - {} {second}, {} draws",
        count(Some(0)),
        count(Some(1)),
        count(None)
    );
    let turns: u64 = outcomes
        .iter()
        .map(|outcome| u64::from(outcome.turns))
        .sum();
    let seconds = started.elapsed().as_secs_f64();
    println!("{games} games, {turns} turns in {seconds:.1} s");
    let missed = (outcomes.iter()).filter(|outcome| outcome.winner != Some(0));
    for outcome in missed.take(LISTED) {
        let (players, seed) = pairing(names, outcome.number);
        println!(
            "{} turns: {LAB}/?player={}&player={}&seed={seed}",
            outcome.turns, players[0], players[1]
        );
    }
    Ok(())
}

/// Returns the bots in playing order and the seed of a game's map.
fn pairing(mut names: [&str; 2], number: u64) -> ([&str; 2], u64) {
    if number % 2 == 1 {
        names.reverse();
    }
    (names, number / 2)
}

fn play_one(roster: &Roster, names: [&str; 2], number: u64) -> Outcome {
    let (players, seed) = pairing(names, number);
    // The lab numbers teams from 1, and a map depends on the teams.
    let setup = random_map(&[1, 2], seed);
    let mut bots = players.map(|name| roster.create(name).expect("main checked the names"));
    let game = play(&setup, &mut bots, MAX_TURNS).expect("generated maps are valid");
    let winner = game.winning_team().map(|team| {
        let side = usize::from(team - 1);
        if number % 2 == 1 { 1 - side } else { side }
    });
    Outcome {
        number,
        winner,
        turns: game.turn(),
    }
}
