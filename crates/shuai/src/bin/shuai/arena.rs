//! Paired games between two bots at full speed, without a server.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use clap::ValueEnum;
use miette::{IntoDiagnostic, Result, miette};
use shuai_sim::ladder::{self, Sample};
use shuai_sim::prelude::{
    Attack, Bot, Game, Replay, Setup, Terrain, View, random_map, spanning_tree_map,
};

use crate::DEFAULT_PORT;
use crate::bot::Player;
use crate::device::{ComputeArgs, Device};
use crate::runs::{self, Kind, Metric, Run, Schedule, print_paired_summary};
use crate::spec::{Policy, Spec};

const MAX_TURNS: u32 = 2000;
/// How many lost or drawn games to keep for the page.
const LISTED: usize = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum TerrainKind {
    Ladder,
    SpanningTree,
}

impl TerrainKind {
    const fn name(self) -> &'static str {
        match self {
            Self::Ladder => "ladder",
            Self::SpanningTree => "spanning-tree",
        }
    }
}

#[derive(Debug, clap::Args)]
pub struct Args {
    /// The bot whose wins count.
    first: Spec,
    #[arg(required = true)]
    opponents: Vec<Spec>,
    /// How many games to play against each opponent. Both bots play each map from both sides.
    #[arg(long, default_value_t = 200)]
    games: u64,
    /// The seed of the first map.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Optional JSON pool of real replay maps (e.g. `dev_maps.json`). Fails if fewer pairs than requested.
    #[arg(long)]
    pool: Option<PathBuf>,
    /// Map generator when `--pool` is omitted (`ladder` or `spanning-tree`).
    #[arg(long, value_enum, default_value_t = TerrainKind::Ladder)]
    terrain: TerrainKind,
    #[command(flatten)]
    compute: ComputeArgs,
    /// How many games to play at the same time.
    #[arg(long)]
    threads: Option<usize>,
    /// Also keep the replay of every game in the folder of the run.
    #[arg(long)]
    all_replays: bool,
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

enum MapSource {
    Pool(Vec<Setup>),
    Generated(TerrainKind),
}

impl MapSource {
    fn setup(&self, first_seed: u64, pair: u64) -> Setup {
        match self {
            Self::Pool(maps) => maps[usize::try_from(pair).expect("pair index fits usize")].clone(),
            Self::Generated(TerrainKind::Ladder) => random_map(&[1, 2], first_seed + pair),
            Self::Generated(TerrainKind::SpanningTree) => {
                spanning_tree_map(&[1, 2], first_seed + pair)
            }
        }
    }
}

pub fn run(args: &Args) -> Result<()> {
    if args.games == 0 {
        return Err(miette!("--games must be at least 1"));
    }
    let (source, pool_sample) = if let Some(pool_path) = &args.pool {
        if !args.games.is_multiple_of(2) {
            return Err(miette!(
                "--pool requires an even number of --games for paired seats"
            ));
        }
        let pairs = usize::try_from(args.games / 2).into_diagnostic()?;
        let seed =
            u32::try_from(args.seed).map_err(|_| miette!("--seed must fit u32 with --pool"))?;
        let bytes = fs::read(pool_path).into_diagnostic()?;
        let sample: Sample = ladder::sample(&bytes, seed, pairs)
            .map_err(|error| miette!("cannot sample pool {}: {error}", pool_path.display()))?;
        let setups: Vec<Setup> = sample
            .maps
            .iter()
            .map(|m| m.text.parse::<Setup>().into_diagnostic())
            .collect::<Result<_>>()?;
        (MapSource::Pool(setups), Some(sample))
    } else {
        (MapSource::Generated(args.terrain), None)
    };
    let mut specs = vec![args.first.clone()];
    specs.extend(args.opponents.iter().cloned());
    for spec in &mut specs {
        spec.freeze()?;
    }
    let searches = |spec: &Spec| matches!(spec.policy, Policy::Rollout | Policy::Served);
    let compute = args.compute.or(Device::DEFAULT);
    let threads = args.threads.unwrap_or(if specs.iter().any(searches) {
        // Each decision fills a batch by itself.
        8
    } else if compute.device.is_processor() {
        compute.threads
    } else {
        64
    });
    let threads = threads
        .min(usize::try_from(args.games).unwrap_or(usize::MAX))
        .max(1);
    let players = Player::load(&specs, compute, threads, false)?;
    let names: Vec<_> = specs.iter().map(Spec::username).collect();
    let run = Run::create(
        Kind::Arena,
        &format!("arena-{}", names.join("-")),
        specs.iter().map(ToString::to_string).collect(),
        runs::inputs(&specs, compute.device)?,
        Schedule {
            device: Some(compute.device.name().to_owned()),
            seed: Some(args.seed),
            games: Some(args.games),
            pool: pool_sample.as_ref().map(|sample| sample.sha256.clone()),
            terrain: pool_sample
                .is_none()
                .then(|| args.terrain.name().to_owned()),
        },
    )?;
    if let Some(sample) = &pool_sample {
        run.write("sample.json", sample)?;
    }
    for opponent in 1..specs.len() {
        let contenders = [&players[0], &players[opponent]];
        let clock = Instant::now();
        let mut outcomes = compete(args, &source, contenders, threads)?;
        let seconds = clock.elapsed().as_secs_f64();
        outcomes.sort_unstable_by_key(|outcome| outcome.number);
        report(&run, args, contenders, &mut outcomes)?;
        println!(
            "{} games in {seconds:.1} s with {threads} at a time",
            args.games
        );
    }
    Ok(())
}

/// Plays every game against one opponent.
fn compete(
    args: &Args,
    source: &MapSource,
    contenders: [&Player; 2],
    threads: usize,
) -> Result<Vec<Outcome>> {
    let next = AtomicU64::new(0);
    std::thread::scope(|scope| {
        let play_some = || {
            std::iter::from_fn(|| {
                let number = next.fetch_add(1, Ordering::Relaxed);
                (number < args.games).then(|| play(contenders, source, args.seed, number))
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
    })
}

/// Prints and records how the games went. The page lists some that the first bot did not win.
fn report(
    run: &Run,
    args: &Args,
    contenders: [&Player; 2],
    outcomes: &mut [Outcome],
) -> Result<()> {
    let [first, second] = contenders.map(|player| player.spec.to_string());
    let page = runs::replays()?;
    let all = run.folder.join("replays");
    fs::create_dir_all(&page).into_diagnostic()?;
    if args.all_replays {
        fs::create_dir_all(&all).into_diagnostic()?;
    }
    let mut games = Vec::new();
    let mut counts = [0, 0, 0];
    let mut listed = 0;
    for game in outcomes.iter_mut() {
        let outcome = match game.winner {
            Some(0) => runs::Outcome::Win,
            Some(_) => runs::Outcome::Loss,
            None => runs::Outcome::Draw,
        };
        counts[game.winner.unwrap_or(2)] += 1;
        let is_listed = outcome != runs::Outcome::Win && listed < LISTED;
        let is_kept = is_listed || args.all_replays;
        if is_kept {
            game.replay.id = format!("arena-{:08x}", fastrand::u32(..));
            let name = format!("{}.gior", game.replay.id);
            let file = game.replay.encode();
            if args.all_replays {
                fs::write(all.join(&name), &file).into_diagnostic()?;
            }
            if is_listed {
                listed += 1;
                fs::write(page.join(&name), &file).into_diagnostic()?;
                let id = &game.replay.id;
                println!(
                    "{outcome:?} in {} turns: http://127.0.0.1:{DEFAULT_PORT}/replays/{id}",
                    game.turns
                );
            }
        }
        games.push(runs::Game {
            opponent: second.clone(),
            seed: Some(args.seed + game.number / 2),
            seat: Some(usize::from(!game.number.is_multiple_of(2))),
            outcome,
            turns: Some(game.turns),
            replay: is_kept.then(|| game.replay.id.clone()),
            error: None,
        });
    }
    run.add_games(&games)?;
    let [wins, losses, draws] = counts;
    println!("{first} {wins} - {losses} {second}, {draws} draws");
    let pairs = outcomes.len() / 2;
    if pairs > 0 {
        let (mut pair_wins, mut pair_losses) = (vec![0_u32; pairs], vec![0_u32; pairs]);
        for game in outcomes.iter().take(2 * pairs) {
            let idx = usize::try_from(game.number / 2).unwrap_or(0);
            if idx < pairs {
                match game.winner {
                    Some(0) => pair_wins[idx] += 1,
                    Some(_) => pair_losses[idx] += 1,
                    None => {}
                }
            }
        }
        let total_paired = f64::from(u32::try_from(2 * pairs).unwrap_or(1));
        print_paired_summary(&pair_wins, &pair_losses, total_paired);
    }
    let mut metrics = Vec::new();
    for (index, (contender, opponent)) in [(&first, &second), (&second, &first)]
        .into_iter()
        .enumerate()
    {
        let sides = outcomes.iter().map(|outcome| &outcome.sides[index]);
        let mut line = Vec::new();
        for (name, value) in summarize(sides) {
            line.push(format!("{name} {value:.1}"));
            metrics.push(
                serde_json::to_string(&Metric {
                    contender,
                    opponent,
                    name,
                    value,
                })
                .into_diagnostic()?,
            );
        }
        println!("{contender}: {}", line.join(", "));
    }
    shuai_store::metrics::publish(
        &run.folder
            .join("metrics")
            .join(format!("{:016x}.parquet", fastrand::u64(..))),
        metrics,
    )
}

fn play(
    players: [&Player; 2],
    source: &MapSource,
    first_seed: u64,
    number: u64,
) -> Result<Outcome> {
    // Both seats of a map belong to one pair.
    let order = if number.is_multiple_of(2) {
        [0, 1]
    } else {
        [1, 0]
    };
    let setup = source.setup(first_seed, number / 2);
    let mut game = Game::new(&setup).into_diagnostic()?;
    let mut bots = Vec::new();
    for index in order {
        bots.push(players[index].start(|_, _| {})?);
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
    let names = order.map(|index| players[index].spec.username());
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
fn summarize<'a>(sides: impl Iterator<Item = &'a Side>) -> [(&'static str, f64); 8] {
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
    let part = |percent: usize| *(decisions.get(decisions.len() * percent / 100)).unwrap_or(&0.0);
    [
        ("turn_50_land", land),
        ("turn_50_army", army),
        ("turn_300_army", late_army),
        ("turn_300_cities", cities),
        ("turn_300_stack_percent", 100.0 * stack),
        ("decision_p50_ms", part(50)),
        ("decision_p95_ms", part(95)),
        ("decision_p99_ms", part(99)),
    ]
}
