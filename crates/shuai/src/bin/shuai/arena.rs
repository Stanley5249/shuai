//! Paired games between two bots at full speed, without a server.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use miette::{IntoDiagnostic, Result, WrapErr, miette};
use shuai_sim::prelude::{Attack, Bot, Game, Replay, Terrain, View, random_map};

use crate::bot::{Player, Policy, Spec};
use crate::device::Device;
use crate::{DEFAULT_PORT, replays};

const MAX_TURNS: u32 = 2000;
/// How many lost or drawn games to keep for the page.
const LISTED: usize = 10;

#[derive(Debug, clap::Args)]
pub struct Args {
    /// The bot whose wins count.
    first: Spec,
    second: Spec,
    /// How many games to play. Both bots play each map from both sides.
    #[arg(long, default_value_t = 200)]
    games: u64,
    /// The seed of the first map.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, value_enum, default_value_t = Device::Cpu)]
    device: Device,
    /// How many games to play at the same time.
    #[arg(long)]
    threads: Option<usize>,
    /// A new CSV file with a row for each game.
    #[arg(long)]
    results: Option<PathBuf>,
    /// A folder for the replay of every game, instead of the first losses in `replays`.
    #[arg(long)]
    replays: Option<PathBuf>,
    /// Keep no replays.
    #[arg(long, conflicts_with = "replays")]
    no_replays: bool,
}

/// One finished game.
struct Outcome {
    number: u64,
    /// Which of the two bots won, or `None` for a game without a winner in time.
    winner: Option<usize>,
    replay: Replay,
    turns: u32,
    sides: [Side; 2],
}

/// How one bot did in a game.
#[derive(Default)]
struct Side {
    /// Its land and army after 50 turns, if the game took that long.
    early: Option<[f64; 2]>,
    /// Its army, cities and the share of its army in one stack after 300 turns.
    late: Option<[f64; 3]>,
    /// The time of each decision in milliseconds.
    decisions: Vec<f64>,
}

pub fn run(args: &Args) -> Result<()> {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let specs = [args.first.clone(), args.second.clone()];
    let asks_card = |spec: &Spec| matches!(spec.policy, Policy::Rollout | Policy::Served);
    let threads = args.threads.unwrap_or(match args.device {
        // Each decision fills a batch of the card by itself.
        _ if specs.iter().any(asks_card) => 8,
        Device::Cpu => cores,
        Device::Tt => 64,
    });
    let threads = threads
        .min(usize::try_from(args.games).unwrap_or(usize::MAX))
        .max(1);
    let mut results = (args.results.as_ref())
        .map(|path| File::create_new(path).into_diagnostic())
        .transpose()
        .wrap_err("the results need a new file")?;
    let players = Player::load(&specs, args.device, threads)?;

    let clock = Instant::now();
    let next = AtomicU64::new(0);
    let mut outcomes = std::thread::scope(|scope| -> Result<Vec<Outcome>> {
        let play_some = || {
            std::iter::from_fn(|| {
                let number = next.fetch_add(1, Ordering::Relaxed);
                (number < args.games).then(|| play(&players, args.seed, number))
            })
            .collect::<Result<Vec<_>>>()
        };
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(play_some)).collect();
        let mut outcomes = Vec::new();
        for worker in workers {
            let played = worker.join().map_err(|_| miette!("a game stopped early"))?;
            outcomes.extend(played?);
        }
        Ok(outcomes)
    })?;
    let seconds = clock.elapsed().as_secs_f64();
    outcomes.sort_unstable_by_key(|outcome| outcome.number);

    if let Some(file) = &mut results {
        writeln!(file, "seed,seat,result,ticks").into_diagnostic()?;
        for game in &outcomes {
            let result = ["W", "L", "D"][game.winner.unwrap_or(2)];
            let (seed, seat) = (args.seed + game.number / 2, game.number % 2);
            writeln!(file, "{seed},{seat},{result},{}", game.turns).into_diagnostic()?;
        }
    }
    let count = |winner| {
        (outcomes.iter())
            .filter(|game| game.winner == winner)
            .count()
    };
    let [wins, losses, draws] = [Some(0), Some(1), None].map(count);
    println!(
        "{} {wins} - {losses} {}, {draws} draws",
        args.first, args.second
    );
    println!(
        "{} games in {seconds:.1} s with {threads} at a time",
        args.games
    );
    for (index, name) in ["first", "second"].into_iter().enumerate() {
        summarize(name, outcomes.iter().map(|outcome| &outcome.sides[index]));
    }
    if !args.no_replays {
        keep(outcomes, args.replays.as_deref())?;
    }
    Ok(())
}

/// Saves every game in a folder, or else some that the first bot did not win for the page.
fn keep(outcomes: Vec<Outcome>, folder: Option<&Path>) -> Result<()> {
    let now = (SystemTime::now().duration_since(UNIX_EPOCH)).into_diagnostic()?;
    let run = now.as_secs();
    let page = replays();
    fs::create_dir_all(folder.unwrap_or(&page)).into_diagnostic()?;
    let listed = if folder.is_some() { usize::MAX } else { LISTED };
    let kept = (outcomes.into_iter())
        .filter(|outcome| folder.is_some() || outcome.winner != Some(0))
        .take(listed);
    for mut outcome in kept {
        let path = if let Some(folder) = folder {
            folder.join(format!("{:05}.gior", outcome.number))
        } else {
            let id = format!("arena-{run}-{}", outcome.number);
            println!(
                "{} turns: http://127.0.0.1:{DEFAULT_PORT}/replays/{id}",
                outcome.turns
            );
            outcome.replay.id = id;
            page.join(&outcome.replay.id).with_extension("gior")
        };
        let mut file = File::create_new(path).into_diagnostic()?;
        file.write_all(&outcome.replay.encode()).into_diagnostic()?;
    }
    Ok(())
}

fn play(players: &[Player], first_seed: u64, number: u64) -> Result<Outcome> {
    // Both seats of a map belong to one pair.
    let order = if number.is_multiple_of(2) {
        [0, 1]
    } else {
        [1, 0]
    };
    let setup = random_map(&[1, 2], first_seed + number / 2);
    let mut game = Game::new(&setup).into_diagnostic()?;
    let mut bots = Vec::new();
    for index in order {
        bots.push(players[index].start(|_| {})?);
    }
    let mut sides = [Side::default(), Side::default()];
    while game.winning_team().is_none() && game.turn() < MAX_TURNS {
        for (seat, bot) in bots.iter_mut().enumerate() {
            let side = &mut sides[order[seat]];
            if let Some(attack) = decide(bot.as_mut(), &game.view(seat, false), side) {
                game.push_attack(seat, attack, game.turn().into());
            }
        }
        game.tick();
        for (seat, &index) in order.iter().enumerate() {
            sides[index].measure(&game, seat);
        }
    }
    let winner = game.winning_team().map(|team| order[usize::from(team) - 1]);
    let names = order.map(|index| ["First", "Second"][index].to_owned());
    Ok(Outcome {
        number,
        winner,
        turns: game.turn(),
        replay: Replay::record(String::new(), names.into(), setup, &game),
        sides,
    })
}

fn decide(bot: &mut dyn Bot, view: &View, side: &mut Side) -> Option<Attack> {
    let clock = Instant::now();
    let attack = bot.decide(view);
    side.decisions.push(clock.elapsed().as_secs_f64() * 1000.0);
    attack
}

impl Side {
    #[expect(clippy::cast_precision_loss, reason = "armies are small")]
    fn measure(&mut self, game: &Game, seat: usize) {
        if !matches!(game.turn(), 50 | 300) {
            return;
        }
        let view = game.view(seat, true);
        let me = Terrain::Player(u8::try_from(seat).expect("there are two seats"));
        let mine = |tile: &usize| view.terrain[*tile] == me;
        let armies = |tile: usize| f64::from(view.armies[tile]);
        let land: Vec<usize> = (0..view.grid.size()).filter(mine).collect();
        let army: f64 = land.iter().map(|&tile| armies(tile)).sum();
        if game.turn() == 50 {
            self.early = Some([land.len() as f64, army]);
            return;
        }
        let away = land
            .iter()
            .filter(|&&tile| Some(tile) != view.generals[seat]);
        let stack = away.map(|&tile| armies(tile) - 1.0).fold(0.0, f64::max);
        let cities = view.cities.iter().filter(|tile| mine(tile)).count();
        self.late = Some([army, cities as f64, stack / army.max(1.0)]);
    }
}

#[expect(clippy::cast_precision_loss, reason = "the counts are small")]
fn summarize<'a>(name: &str, sides: impl Iterator<Item = &'a Side>) {
    fn mean<const N: usize>(rows: &[[f64; N]]) -> [f64; N] {
        let count = rows.len().max(1) as f64;
        std::array::from_fn(|column| rows.iter().map(|row| row[column]).sum::<f64>() / count)
    }
    let (mut early, mut late, mut decisions) = (Vec::new(), Vec::new(), Vec::new());
    for side in sides {
        early.extend(side.early);
        late.extend(side.late);
        decisions.extend(&side.decisions);
    }
    decisions.sort_unstable_by(f64::total_cmp);
    let [land, army] = mean(&early);
    let [late_army, cities, stack] = mean(&late);
    let part = |percent: usize| {
        decisions
            .get(decisions.len() * percent / 100)
            .unwrap_or(&0.0)
    };
    println!(
        "{name}: turn 50 land {land:.1}, army {army:.1} | turn 300 army {late_army:.1}, cities \
         {cities:.2}, stack {:.1}% | decisions p50 {:.1} ms, p95 {:.1} ms, p99 {:.1} ms",
        100.0 * stack,
        part(50),
        part(95),
        part(99),
    );
}
