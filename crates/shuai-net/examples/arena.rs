//! Plays two Shuai checkpoints against each other and reports who wins.
//!
//! ```text
//! just arena networks/a.safetensors networks/b.safetensors [games]
//! ```
//!
//! Use `search:` for beam search or `hybrid:` to add tactics and the opening planner.
//! Prefix a path with `raw:` to evaluate the network alone without the opening planner or
//! tactical checks. Each map is played twice with swapped sides, so an unfair map helps both.

use std::error::Error;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime};

use shuai_net::{Network, SearchConfig, Shuai};
use shuai_sim::prelude::*;

const LAB: &str = "http://127.0.0.1:8080";
const MAX_TURNS: u32 = 2000;
const LISTED: usize = 10;

struct Outcome {
    number: u64,
    /// Which of the two checkpoints won, or `None` for a game without a winner in time.
    winner: Option<usize>,
    turns: u32,
    replay: Option<Replay>,
}

struct Entry {
    network: Arc<Network>,
    build: fn(Arc<Network>) -> Shuai,
    config: SearchConfig,
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [first, second, options @ ..] = arguments.as_slice() else {
        return Err("pass two weight files: just arena <first> <second> [games]".into());
    };
    let entries = [parse_entry(first)?, parse_entry(second)?];
    let games: u64 = options.first().map_or(Ok(200), |games| games.parse())?;

    let run = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)?
        .as_nanos();
    let started = Instant::now();
    let next_game = AtomicU64::new(0);
    let threads = std::thread::available_parallelism()?.get().div_ceil(2);
    let mut outcomes: Vec<Outcome> = std::thread::scope(|scope| {
        let play_some = || {
            // Only the first LISTED misses from a worker can be in the first LISTED overall.
            let mut remaining = LISTED;
            std::iter::repeat_with(|| next_game.fetch_add(1, Ordering::Relaxed))
                .take_while(|number| *number < games)
                .map(|number| {
                    let outcome = play_one(&entries, number, remaining > 0);
                    if outcome.replay.is_some() {
                        remaining -= 1;
                    }
                    outcome
                })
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
    let folder =
        std::env::var_os("REPLAYS").map_or_else(|| PathBuf::from("replays"), PathBuf::from);
    for (number, turns, mut replay) in outcomes
        .into_iter()
        .filter_map(|one| Some((one.number, one.turns, one.replay?)))
        .take(LISTED)
    {
        replay.id = format!("arena-{run}-{number}");
        fs::create_dir_all(&folder)?;
        let path = folder.join(format!("{}.gior", replay.id));
        fs::File::create_new(path)?.write_all(&replay.encode())?;
        println!("{turns} turns: {LAB}/?replay={}", replay.id);
    }
    Ok(())
}

fn parse_entry(spec: &str) -> Result<Entry, Box<dyn Error>> {
    let mut config = SearchConfig::default();
    let (build, path): (fn(Arc<Network>) -> Shuai, &str) = match spec.split_once(':') {
        Some((prefix, path)) => {
            let (mode, opts) = match prefix.split_once('[') {
                Some((m, rest)) => (m, rest.strip_suffix(']')),
                None => (prefix, None),
            };
            if let Some(opts) = opts {
                for item in opts.split(',').filter(|s| !s.is_empty()) {
                    let (k, v) = item
                        .split_once('=')
                        .ok_or_else(|| format!("bad search option: {item}"))?;
                    match k {
                        "sims" => config.simulations = v.parse()?,
                        "batch" => config.batch_size = v.parse::<usize>()?.max(1),
                        "cpuct" => config.c_puct = v.parse()?,
                        "static" => config.static_eval_weight = v.parse::<f32>()?.clamp(0.0, 1.0),
                        _ => return Err(format!("unknown search option: {k}").into()),
                    }
                }
            }
            match mode {
                "raw" => (Shuai::raw, path),
                "search" => (Shuai::search, path),
                "hybrid" => (Shuai::hybrid, path),
                _ => (Shuai::new, spec),
            }
        }
        None => (Shuai::new, spec),
    };
    Ok(Entry {
        network: Arc::new(Network::decode(&std::fs::read(path)?)?),
        build,
        config,
    })
}

fn play_one(entries: &[Entry; 2], number: u64, record: bool) -> Outcome {
    let seed = number / 2;
    let swapped = number % 2 == 1;
    let order = if swapped { [1, 0] } else { [0, 1] };
    // The lab numbers teams from 1, and a map depends on the teams.
    let setup = random_map(&[1, 2], seed);
    let mut bots: [Box<dyn Bot>; 2] = order.map(|index| {
        let entry = &entries[index];
        let bot = (entry.build)(Arc::clone(&entry.network)).with_search_config(entry.config);
        Box::new(bot) as Box<dyn Bot>
    });
    let game = play(&setup, &mut bots, MAX_TURNS).expect("generated maps are valid");
    let winner = game.winning_team().map(|team| {
        let side = usize::from(team - 1);
        if swapped { 1 - side } else { side }
    });
    let replay = (record && winner != Some(0)).then(|| {
        let names = order.map(|index| ["First", "Second"][index].to_owned());
        Replay::record(String::new(), names.into(), setup, &game)
    });
    Outcome {
        replay,
        number,
        winner,
        turns: game.turn(),
    }
}
