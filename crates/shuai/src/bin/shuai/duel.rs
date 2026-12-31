//! Formal games between separate processes on a private server.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use miette::{IntoDiagnostic, Result, WrapErr, miette};
use shuai_server::{Config, Duel, Server, Timing};
use shuai_sim::pool::{self, Sample};
use shuai_sim::prelude::{Setup, random_map};
use tokio::process::{Child, Command};
use tokio::sync::{Semaphore, oneshot};
use tokio::task::JoinSet;

use crate::device::{Compute, ComputeArgs, Device};
use crate::runs::{self, Finish, Game, Input, Kind, Outcome, Run, Schedule, print_paired_summary};
use crate::spec::{Policy, Spec};

const MAX_TURNS: u32 = 2000;
/// How long the processes may take to start, on top of the longest game.
const START_TIMEOUT: Duration = Duration::from_secs(90);
/// Development uses the seeds below, so no formal map was seen before.
const FIRST_SEED: u32 = 1 << 31;

#[derive(Debug, clap::Args)]
pub struct Args {
    /// A bot, or `program:<path>` for another client. The results are from its perspective.
    first: Contender,
    second: Contender,
    /// The seed of the first map, from 2^31.
    #[arg(long, value_parser = clap::value_parser!(u32).range(i64::from(FIRST_SEED)..))]
    seed: u32,
    /// How many maps to play. Both sides play each map from both seats.
    #[arg(long, default_value_t = 1)]
    pairs: u32,
    /// The frozen pool of maps from the ladder. Generated maps are for development only.
    #[arg(long)]
    pool: Option<PathBuf>,
    /// How many games to play at the same time.
    #[arg(long, default_value_t = 1)]
    jobs: usize,
    #[command(flatten)]
    compute: ComputeArgs,
}

/// Who plays a side.
#[derive(Debug, Clone)]
enum Contender {
    Bot(Spec),
    Program(PathBuf),
}

impl FromStr for Contender {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        Ok(match text.strip_prefix("program:") {
            Some(path) => Self::Program(path.into()),
            None => Self::Bot(text.parse()?),
        })
    }
}

impl fmt::Display for Contender {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Program(path) => write!(f, "program:{}", path.display()),
            Self::Bot(spec) => spec.fmt(f),
        }
    }
}

impl Contender {
    /// Hashes the files whose change would make the run invalid.
    fn files(&self, device: Device) -> Result<Vec<Input>> {
        match self {
            Self::Program(path) => runs::hash([path.clone()]),
            Self::Bot(spec) => runs::inputs(std::slice::from_ref(spec), device),
        }
    }

    /// Tells whether another process decides the moves, with a model that nobody recorded.
    fn is_unknown(&self) -> bool {
        matches!(self, Self::Bot(spec) if spec.policy == Policy::Served)
    }

    /// Returns a short name for the folder of the run.
    fn name(&self) -> String {
        match self {
            Self::Program(path) => (path.file_stem().unwrap_or_default())
                .to_string_lossy()
                .into_owned(),
            Self::Bot(spec) => spec.username(),
        }
    }

    /// Starts a new process that joins the room.
    fn start(&self, url: &str, room: &str, user: &str, compute: Compute) -> Result<Child> {
        let mut command = match self {
            Self::Program(path) => Command::new(fs::canonicalize(path).into_diagnostic()?),
            Self::Bot(spec) => {
                let mut command = Command::new(std::env::current_exe().into_diagnostic()?);
                command.args(["play", "custom", &spec.to_string()]);
                command.args(["--server", url, "--room", room]);
                command.args(["--device", compute.device.name()]);
                command.args(["--cpu-threads", &compute.threads.to_string()]);
                command
            }
        };
        #[cfg(unix)]
        command.process_group(0);
        command
            .env("GENERALS_IO_ENDPOINT", url)
            .env("GENERALS_IO_ROOM", room)
            .env("GENERALS_IO_USER_ID", user)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .into_diagnostic()
            .wrap_err_with(|| format!("cannot start {self}"))
    }
}

fn hash([first, second]: &[Contender; 2], device: Device) -> Result<Vec<Input>> {
    let mut files = first.files(device)?;
    files.extend(second.files(device)?);
    Ok(files)
}

/// Prints the score of the first contender. A run with an invalid game has none.
fn report(games: &[(usize, Outcome)], pairs: usize) -> Result<()> {
    let mut counts = [0_u32; 3];
    let (mut wins, mut losses) = (vec![0; pairs], vec![0; pairs]);
    for &(pair, outcome) in games {
        match outcome {
            Outcome::Win => {
                counts[0] += 1;
                wins[pair] += 1;
            }
            Outcome::Loss => {
                counts[1] += 1;
                losses[pair] += 1;
            }
            Outcome::Draw => counts[2] += 1,
            Outcome::Invalid => return Err(miette!("the run has an invalid game, so no score")),
        }
    }
    let [won, lost, drawn] = counts;
    let total = f64::from(won + lost + drawn);
    println!("Wins {won}, losses {lost}, draws {drawn}, map pairs {pairs}");
    println!(
        "Win rate {:.1}%, non-loss rate {:.1}%",
        100.0 * f64::from(won) / total,
        100.0 * f64::from(won + drawn) / total
    );
    print_paired_summary(&wins, &losses, total);
    Ok(())
}

pub async fn run(args: Args) -> Result<()> {
    let last = args.seed.checked_add(args.pairs);
    if args.pairs == 0 || last.is_none() {
        return Err(miette!("the seeds of all pairs must stay below 2^32"));
    }
    let mut contenders = [args.first, args.second];
    for player in &mut contenders {
        if let Contender::Bot(spec) = player {
            spec.freeze()?;
        }
    }
    let pool = (args.pool.as_ref())
        .map(|path| fs::read(path).into_diagnostic())
        .transpose()?;
    let sample = (pool.as_ref())
        .map(|pool| pool::sample(pool, args.seed, args.pairs as usize))
        .transpose()
        .map_err(|error| miette!("the pool cannot be used: {error}"))?;
    if sample.is_none() {
        eprintln!("Generated maps are for development only.");
    }
    let compute = args.compute.or(Device::DEFAULT);
    let files = hash(&contenders, compute.device)?;
    if sample.is_some() && contenders.iter().any(Contender::is_unknown) {
        return Err(miette!(
            "a formal duel records what plays, and `served:` hides it, so use `rollout:`"
        ));
    }
    let run = Run::create(
        Kind::Duel,
        &format!("duel-{}-{}", contenders[0].name(), contenders[1].name()),
        contenders.iter().map(ToString::to_string).collect(),
        files.clone(),
        Schedule {
            device: Some(compute.device.name().to_owned()),
            seed: Some(args.seed.into()),
            games: Some(2 * u64::from(args.pairs)),
            pool: sample.as_ref().map(|sample: &Sample| sample.sha256.clone()),
            terrain: sample.is_none().then(|| "random".to_owned()),
        },
    )?;
    if let (Some(pool), Some(sample)) = (pool, &sample) {
        fs::write(run.folder.join("pool.json"), pool).into_diagnostic()?;
        run.write("sample.json", sample)?;
    }
    let run = Arc::new(run);

    let jobs = Arc::new(Semaphore::new(args.jobs.max(1)));
    let mut games = JoinSet::new();
    for number in 0..args.pairs {
        let seed = args.seed + number;
        let setup = match &sample {
            Some(sample) => (sample.maps[number as usize].text.parse()).into_diagnostic()?,
            None => random_map(&[1, 2], seed.into()),
        };
        for seat in [0, 1] {
            let (jobs, run) = (Arc::clone(&jobs), Arc::clone(&run));
            let setup = setup.clone();
            let contenders = contenders.clone();
            games.spawn(async move {
                let permit = jobs.acquire_owned().await.into_diagnostic()?;
                let played = play(&contenders, seat, setup, &run.folder, compute).await;
                let game = record(&contenders[1], seed, seat, played);
                println!(
                    "seed {seed}, seat {seat}: {:?} {}",
                    game.outcome,
                    game.error.as_deref().unwrap_or("")
                );
                drop(permit);
                let result = (number as usize, game.outcome);
                tokio::task::spawn_blocking(move || run.add_game(&game))
                    .await
                    .into_diagnostic()??;
                Ok::<_, miette::Report>(result)
            });
        }
    }
    let mut results = Vec::new();
    while let Some(game) = games.join_next().await {
        results.push(game.into_diagnostic()??);
    }
    let inputs_changed = hash(&contenders, compute.device)? != files;
    run.finish(&Finish { inputs_changed })?;
    if inputs_changed {
        return Err(miette!("a program or its model changed during the run"));
    }
    report(&results, args.pairs as usize)
}

fn record(
    opponent: &Contender,
    seed: u32,
    seat: usize,
    played: Result<shuai_server::Outcome>,
) -> Game {
    let mut game = Game {
        opponent: opponent.to_string(),
        seed: Some(seed.into()),
        seat: Some(seat),
        outcome: Outcome::Invalid,
        turns: None,
        replay: None,
        error: None,
    };
    match played {
        Ok(played) if played.moves.contains(&0) => {
            game.turns = Some(played.turns);
            game.replay = Some(played.replay.clone());
            game.error = Some(format!("a player never moved in {}", played.replay));
        }
        Ok(played) => {
            game.outcome = match played.winner {
                Some(winner) if winner == seat => Outcome::Win,
                Some(_) => Outcome::Loss,
                None => Outcome::Draw,
            };
            game.turns = Some(played.turns);
            game.replay = Some(played.replay);
        }
        Err(error) => game.error = Some(error.to_string()),
    }
    game
}

/// Plays one game with new processes on its own server.
async fn play(
    contenders: &[Contender; 2],
    seat: usize,
    setup: Setup,
    folder: &Path,
    compute: Compute,
) -> Result<shuai_server::Outcome> {
    let timing = Timing::default();
    let limit = START_TIMEOUT + timing.pre_game + timing.turn * MAX_TURNS;
    let room = secret();
    let players = [secret(), secret()];
    let (result, outcome) = oneshot::channel();
    let duel = Duel {
        room: room.clone(),
        players: players.clone(),
        setup,
        max_turns: MAX_TURNS,
        result,
    };
    let config = Config {
        site: folder.to_owned(),
        replays: folder.join("replays"),
        seed: None,
        timing,
        bots: None,
        duel: Some(duel),
    };
    let server = Server::bind(0, config).await.into_diagnostic()?;
    let url = server.url().into_diagnostic()?;
    let mut children = Vec::new();
    for (player, user) in players.iter().enumerate() {
        // The first contender takes `seat`, and the second one the other seat.
        let contender = &contenders[usize::from(player != seat)];
        children.push(Group(contender.start(&url, &room, user, compute)?));
    }
    let [first, second] = &mut children[..] else {
        unreachable!("a duel has two players");
    };
    let result = tokio::select! {
        biased;
        outcome = outcome => match outcome {
            Ok(outcome) => outcome.map_err(|error| miette!("{error}")),
            Err(_) => Err(miette!("the server stopped before the result")),
        },
        _ = server.run() => Err(miette!("the server stopped")),
        status = first.0.wait() => Err(miette!("player 1 stopped before the result: {status:?}")),
        status = second.0.wait() => Err(miette!("player 2 stopped before the result: {status:?}")),
        () = tokio::time::sleep(limit) => Err(miette!("the game took too long")),
        _ = tokio::signal::ctrl_c() => Err(miette!("interrupted")),
    };
    for child in &mut children {
        child.stop().await;
    }
    let outcome = result?;
    let replay = folder.join(format!("replays/{}.gior", outcome.replay));
    if !replay.is_file() {
        return Err(miette!("the server did not save {}", replay.display()));
    }
    Ok(outcome)
}

/// Returns an ID that nobody else can guess.
fn secret() -> String {
    format!("{:032x}", fastrand::u128(..))
}

/// A process with everything it started. Some bots leave workers behind.
struct Group(Child);

impl Group {
    fn kill_group(&self) {
        #[cfg(unix)]
        if let Some(id) = self.0.id().and_then(|id| i32::try_from(id).ok()) {
            #[expect(unsafe_code, reason = "the standard library cannot stop a group")]
            // SAFETY: The call takes no pointers, and the group belongs to this child.
            unsafe {
                libc::kill(-id, libc::SIGKILL)
            };
        }
    }

    async fn stop(&mut self) {
        self.kill_group();
        // It may have stopped by itself.
        let _ = self.0.kill().await;
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        self.kill_group();
    }
}
