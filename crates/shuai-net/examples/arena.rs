//! Plays two Shuai checkpoints against each other and reports who wins.
//!
//! ```text
//! just arena networks/a.safetensors networks/b.safetensors [games]
//! ```
//!
//! Prefix a path with `raw:` to evaluate the network alone without the opening planner or
//! tactical checks. Each map is played twice with swapped sides, so an unfair map helps both.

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
    /// Which of the two checkpoints won, or `None` for a game without a winner in time.
    winner: Option<usize>,
    turns: u32,
}

struct Entry {
    network: Arc<Network>,
    raw: bool,
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [first, second, options @ ..] = arguments.as_slice() else {
        return Err("pass two weight files: just arena <first> <second> [games]".into());
    };
    let entries = [parse_entry(first)?, parse_entry(second)?];
    let games: u64 = options.first().map_or(Ok(200), |games| games.parse())?;

    let started = Instant::now();
    let next_game = AtomicU64::new(0);
    let threads = std::thread::available_parallelism()?.get().div_ceil(2);
    let mut outcomes: Vec<Outcome> = std::thread::scope(|scope| {
        let play_some = || {
            std::iter::repeat_with(|| next_game.fetch_add(1, Ordering::Relaxed))
                .take_while(|number| *number < games)
                .map(|number| play_one(&entries, number))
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
        let seed = outcome.number / 2;
        println!(
            "{} turns: {LAB}/?player=shuai&player=shuai&seed={seed}",
            outcome.turns
        );
    }
    Ok(())
}

fn parse_entry(spec: &str) -> Result<Entry, Box<dyn Error>> {
    let (raw, path) = match spec.strip_prefix("raw:") {
        Some(path) => (true, path),
        None => (false, spec),
    };
    Ok(Entry {
        network: Arc::new(Network::decode(&std::fs::read(path)?)?),
        raw,
    })
}

fn play_one(entries: &[Entry; 2], number: u64) -> Outcome {
    let seed = number / 2;
    let swapped = number % 2 == 1;
    let order = if swapped { [1, 0] } else { [0, 1] };
    // The lab numbers teams from 1, and a map depends on the teams.
    let setup = random_map(&[1, 2], seed);
    let mut bots: [Box<dyn Bot>; 2] = order.map(|index| {
        let entry = &entries[index];
        let bot = if entry.raw {
            Shuai::raw(Arc::clone(&entry.network))
        } else {
            Shuai::new(Arc::clone(&entry.network))
        };
        Box::new(bot) as Box<dyn Bot>
    });
    let game = play(&setup, &mut bots, MAX_TURNS).expect("generated maps are valid");
    let winner = game.winning_team().map(|team| {
        let side = usize::from(team - 1);
        if swapped { 1 - side } else { side }
    });
    Outcome {
        number,
        winner,
        turns: game.turn(),
    }
}
