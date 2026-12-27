//! Formal games between separate processes on a private server, with an audit.

mod audit;

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use miette::{IntoDiagnostic, Result, WrapErr, miette};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use shuai_server::{Config, Duel, Outcome, Server, Timing};
use shuai_sim::ladder::{self, Sample};
use shuai_sim::prelude::{Setup, random_map};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, Semaphore, oneshot};
use tokio::task::JoinSet;

use crate::bot::Spec;
use crate::device::Device;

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
    /// A new folder for the run.
    folder: PathBuf,
    /// The seed of the first map, from 2^31.
    #[arg(long, value_parser = clap::value_parser!(u32).range(i64::from(FIRST_SEED)..))]
    seed: u32,
    /// How many maps to play. Both sides play each map from both seats.
    #[arg(long, default_value_t = 1)]
    pairs: u32,
    /// The frozen pool of ladder maps. Generated maps are for development only.
    #[arg(long)]
    pool: Option<PathBuf>,
    /// How many games to play at the same time.
    #[arg(long, default_value_t = 1)]
    jobs: usize,
    #[arg(long, value_enum, default_value_t = Device::Cpu)]
    device: Device,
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

impl Contender {
    /// Returns the files whose change would make the run invalid.
    fn files(&self) -> Result<Vec<PathBuf>> {
        Ok(match self {
            Self::Program(path) => vec![path.clone()],
            Self::Bot(spec) => {
                let program = std::env::current_exe().into_diagnostic()?;
                [Some(program), spec.weights().map(Path::to_owned)]
                    .into_iter()
                    .flatten()
                    .collect()
            }
        })
    }

    /// Starts a new process that joins the room.
    fn start(&self, url: &str, room: &str, user: &str, device: Device) -> Result<Child> {
        let mut command = match self {
            Self::Program(path) => Command::new(fs::canonicalize(path).into_diagnostic()?),
            Self::Bot(spec) => {
                let mut command = Command::new(std::env::current_exe().into_diagnostic()?);
                command.args(["join", &spec.to_string(), "--at", url, "--room", room]);
                command.args(["--device", device.name()]);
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
            .wrap_err_with(|| format!("cannot start {self:?}"))
    }
}

/// What a run was, in `run.json`.
#[derive(Debug, Serialize, Deserialize)]
struct Run {
    contenders: [String; 2],
    /// The SHA-256 of each file that the run used.
    files: Vec<(PathBuf, String)>,
    device: String,
    seed: u32,
    pairs: u32,
    /// The SHA-256 of the pool.
    pool: Option<String>,
}

/// One line of `games.jsonl`.
#[derive(Debug, Serialize, Deserialize)]
struct Record {
    seed: u32,
    /// Where the first contender sat.
    seat: usize,
    replay: String,
    turns: u32,
    winner: Option<usize>,
    /// `win`, `loss` or `draw` for the first contender, or `invalid`.
    outcome: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn hash(contenders: &[Contender; 2]) -> Result<Vec<(PathBuf, String)>> {
    let mut hashes = Vec::new();
    for contender in contenders {
        for path in contender.files()? {
            let file = fs::read(&path)
                .into_diagnostic()
                .wrap_err_with(|| format!("cannot read {}", path.display()))?;
            hashes.push((path, format!("{:x}", Sha256::digest(file))));
        }
    }
    Ok(hashes)
}

/// Checks a finished run again and prints its score.
pub fn audit(folder: &Path) -> Result<()> {
    audit::run(folder).map_err(|error| miette!("the audit failed: {error}"))
}

pub async fn run(args: Args) -> Result<()> {
    let last = args.seed.checked_add(args.pairs);
    if args.pairs == 0 || last.is_none() {
        return Err(miette!("the seeds of all pairs must stay below 2^32"));
    }
    let contenders = [args.first, args.second];
    let files = hash(&contenders)?;
    fs::create_dir(&args.folder)
        .into_diagnostic()
        .wrap_err("a run needs a new folder")?;
    let sample = (args.pool.as_ref())
        .map(|pool| -> Result<Sample> {
            let pool = fs::read(pool).into_diagnostic()?;
            fs::write(args.folder.join("pool.json"), &pool).into_diagnostic()?;
            let sample = ladder::sample(&pool, args.seed, args.pairs as usize)
                .map_err(|error| miette!("the pool cannot be used: {error}"))?;
            write_json(&args.folder.join("sample.json"), &sample)?;
            Ok(sample)
        })
        .transpose()?;
    if sample.is_none() {
        eprintln!("Generated maps are for development only.");
    }
    let run = Run {
        contenders: [0, 1].map(|side| format!("{:?}", contenders[side])),
        files,
        device: args.device.name().to_owned(),
        seed: args.seed,
        pairs: args.pairs,
        pool: sample.as_ref().map(|sample| sample.sha256.clone()),
    };
    write_json(&args.folder.join("run.json"), &run)?;
    let log = args.folder.join("games.jsonl");
    let log = (OpenOptions::new().create_new(true).append(true).open(log)).into_diagnostic()?;
    let log = Arc::new(Mutex::new(log));

    let jobs = Arc::new(Semaphore::new(args.jobs.max(1)));
    let mut games = JoinSet::new();
    for number in 0..args.pairs {
        let seed = args.seed + number;
        let setup = match &sample {
            Some(sample) => (sample.maps[number as usize].text.parse()).into_diagnostic()?,
            None => random_map(&[1, 2], seed.into()),
        };
        for seat in [0, 1] {
            let (jobs, log) = (Arc::clone(&jobs), Arc::clone(&log));
            let (setup, folder) = (setup.clone(), args.folder.clone());
            let contenders = contenders.clone();
            games.spawn(async move {
                let _job = jobs.acquire_owned().await.into_diagnostic()?;
                let played = play(contenders, seat, setup, folder, args.device).await;
                let line = serde_json::to_string(&record(seed, seat, played)).into_diagnostic()?;
                println!("{line}");
                writeln!(log.lock().await, "{line}").into_diagnostic()
            });
        }
    }
    while let Some(game) = games.join_next().await {
        game.into_diagnostic()??;
    }
    if hash(&contenders)? != run.files {
        return Err(miette!("a program or its weights changed during the run"));
    }
    audit(&args.folder)
}

fn record(seed: u32, seat: usize, played: Result<Outcome>) -> Record {
    let played = played.and_then(|outcome| {
        if outcome.attacks.contains(&0) {
            return Err(miette!("a player never moved in {}", outcome.replay));
        }
        Ok(outcome)
    });
    match played {
        Ok(outcome) => Record {
            seed,
            seat,
            outcome: match outcome.winner {
                Some(winner) if winner == seat => "win",
                Some(_) => "loss",
                None => "draw",
            }
            .to_owned(),
            replay: outcome.replay,
            turns: outcome.turns,
            winner: outcome.winner,
            error: None,
        },
        Err(error) => Record {
            seed,
            seat,
            replay: String::new(),
            turns: 0,
            winner: None,
            outcome: "invalid".to_owned(),
            error: Some(error.to_string()),
        },
    }
}

/// Plays one game with new processes on its own server.
async fn play(
    contenders: [Contender; 2],
    seat: usize,
    setup: Setup,
    folder: PathBuf,
    device: Device,
) -> Result<Outcome> {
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
        site: folder.clone(),
        replays: folder,
        seed: None,
        timing,
        duel: Some(duel),
    };
    let server = Server::bind(0, config).await.into_diagnostic()?;
    let url = server.url().into_diagnostic()?;
    let mut children = Vec::new();
    for (player, user) in players.iter().enumerate() {
        // The first contender takes `seat`, and the second one the other seat.
        let contender = &contenders[usize::from(player != seat)];
        children.push(Group(contender.start(&url, &room, user, device)?));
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
    result
}

/// Returns an ID that nobody else can guess.
fn secret() -> String {
    format!("{:032x}", fastrand::u128(..))
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let file = File::create_new(path).into_diagnostic()?;
    serde_json::to_writer(file, value).into_diagnostic()
}

/// A process with everything it started. Some bots leave workers behind.
struct Group(Child);

impl Group {
    async fn stop(&mut self) {
        #[cfg(unix)]
        if let Some(id) = self.0.id().and_then(|id| i32::try_from(id).ok()) {
            // SAFETY: The call takes no pointers, and the group belongs to this child.
            unsafe { libc::kill(-id, libc::SIGKILL) };
        }
        // It may have stopped by itself.
        let _ = self.0.kill().await;
    }
}
