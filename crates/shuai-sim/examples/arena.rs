//! Plays two bots against each other and reports who wins.
//!
//! ```text
//! cargo run --release -p shuai-sim --example arena -- expander idle [games] [replay directory]
//! ```
//!
//! Each map is played twice with the bots on swapped sides, so an unfair map helps both.

use std::error::Error;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use shuai_sim::bot;
use shuai_sim::prelude::*;

const MAX_TURNS: u32 = 2000;

fn create(name: &str) -> Option<Bot<'static>> {
    Some(match name {
        "idle" => Box::new(|_| None),
        "expander" => Box::new(bot::expander),
        _ => return None,
    })
}

#[derive(Default)]
struct Tally {
    wins: [u32; 2],
    draws: u32,
    turns: u64,
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [first, second, options @ ..] = arguments.as_slice() else {
        return Err("name two bots".into());
    };
    let names = [first.as_str(), second.as_str()];
    for name in names {
        let _bot = create(name).ok_or_else(|| format!("there is no bot named {name}"))?;
    }
    let games: u64 = options.first().map_or(Ok(200), |games| games.parse())?;
    let directory = options.get(1).map(PathBuf::from);
    if let Some(directory) = &directory {
        std::fs::create_dir_all(directory)?;
    }

    let started = Instant::now();
    let next_game = AtomicU64::new(0);
    let threads = std::thread::available_parallelism()?.get().div_ceil(2);
    let tallies: Vec<Tally> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut tally = Tally::default();
                    loop {
                        let number = next_game.fetch_add(1, Ordering::Relaxed);
                        if number >= games {
                            return tally;
                        }
                        play_one(names, number, directory.as_ref(), &mut tally);
                    }
                })
            })
            .collect();
        (workers.into_iter())
            .map(|worker| worker.join().expect("a match does not panic"))
            .collect()
    });

    let mut total = Tally::default();
    for tally in tallies {
        for (total, wins) in total.wins.iter_mut().zip(tally.wins) {
            *total += wins;
        }
        total.draws += tally.draws;
        total.turns += tally.turns;
    }
    let seconds = started.elapsed().as_secs_f64();
    println!(
        "{first} {} - {} {second}, {} draws",
        total.wins[0], total.wins[1], total.draws
    );
    println!("{games} games, {} turns in {seconds:.1} s", total.turns);
    Ok(())
}

fn play_one(names: [&str; 2], number: u64, directory: Option<&PathBuf>, tally: &mut Tally) {
    let swapped = number % 2 == 1;
    let setup = random_map(&[0, 1], number / 2);
    let mut players = names;
    if swapped {
        players.reverse();
    }
    let mut bots = players.map(|name| create(name).expect("main checked the names"));
    let game = play(&setup, &mut bots, MAX_TURNS).expect("generated maps are valid");
    match game.winning_team() {
        Some(team) => tally.wins[usize::from((team == 1) != swapped)] += 1,
        None => tally.draws += 1,
    }
    tally.turns += u64::from(game.turn());
    if let Some(directory) = directory {
        let id = format!("{}-{}-{number}", players[0], players[1]);
        let path = directory.join(format!("{id}.gior"));
        let replay = Replay::record(id, players.map(str::to_owned).to_vec(), setup, &game);
        if let Err(error) = std::fs::write(&path, replay.encode()) {
            eprintln!("cannot save {}: {error}", path.display());
        }
    }
}
