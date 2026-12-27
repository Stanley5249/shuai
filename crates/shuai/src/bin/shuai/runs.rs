//! The folder of each run: what played, on which code, and how every game ended.
//!
//! `scripts/catalog.sql` queries all of them.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use miette::{IntoDiagnostic, Result, WrapErr};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::device::Device;
use crate::spec::Spec;

/// What a run was, in `run.json`.
#[derive(Debug, Serialize, Deserialize)]
pub struct Info {
    pub run_id: String,
    pub kind: Kind,
    pub started_unix_s: i64,
    pub revision: Option<String>,
    /// Whether the checkout had changes that the revision lacks.
    pub dirty: Option<bool>,
    /// Who played. Results are from the perspective of the first one.
    pub contenders: Vec<String>,
    /// Every file that decided how they played, with its SHA-256.
    pub files: Vec<Input>,
    #[serde(flatten)]
    pub schedule: Schedule,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// Games at full speed, for development.
    Arena,
    /// Formal games between processes.
    Duel,
    /// Matches at generals.io.
    Play,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Input {
    pub path: PathBuf,
    pub sha256: String,
}

/// Which games to play. A match at generals.io has none of these.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Schedule {
    pub device: Option<String>,
    /// The seed of the first map.
    pub seed: Option<u64>,
    /// The number of games against each opponent.
    pub games: Option<u64>,
    /// The SHA-256 of the frozen pool of maps.
    pub pool: Option<String>,
}

/// One line of `games.jsonl`.
#[derive(Debug, Serialize, Deserialize)]
pub struct Game {
    pub opponent: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Where the first contender sat.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seat: Option<usize>,
    pub outcome: Outcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turns: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay: Option<String>,
    /// Why the game is invalid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// How a game ended for the first contender.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Outcome {
    Win,
    Loss,
    Draw,
    /// Something failed, so the game says nothing about the bots.
    Invalid,
}

/// One line of `metrics.jsonl`.
#[derive(Debug, Serialize)]
pub struct Metric<'a> {
    pub contender: &'a str,
    pub opponent: &'a str,
    pub name: &'a str,
    pub value: f64,
}

/// What a duel writes to `finish.json` after its last game.
#[derive(Debug, Serialize, Deserialize)]
pub struct Finish {
    /// Whether a file of `Info::files` was another one at the end, so that nobody can tell which
    /// games it played.
    pub inputs_changed: bool,
}

/// A new folder of a run.
pub struct Run {
    pub folder: PathBuf,
}

impl Run {
    /// Creates the folder. `name` tells people what ran.
    pub fn create(
        kind: Kind,
        name: &str,
        contenders: Vec<String>,
        files: Vec<Input>,
        schedule: Schedule,
    ) -> Result<Self> {
        let now = jiff::Zoned::now();
        let git = |args: &[&str]| {
            let mut git = Command::new("git");
            let output = git.current_dir(env!("CARGO_MANIFEST_DIR")).args(args);
            let output = output.output().ok().filter(|it| it.status.success())?;
            Some(String::from_utf8_lossy(&output.stdout).trim().to_owned())
        };
        let info = Info {
            run_id: format!("{:016x}", fastrand::u64(..)),
            kind,
            started_unix_s: now.timestamp().as_second(),
            revision: git(&["rev-parse", "HEAD"]),
            dirty: git(&["status", "--porcelain"]).map(|status| !status.is_empty()),
            contenders,
            files,
            schedule,
        };
        let is_safe = |letter: char| letter.is_ascii_alphanumeric() || "-_.".contains(letter);
        let name = name.replace(|letter| !is_safe(letter), "-");
        let runs = shuai_store::directory()?.join("runs");
        fs::create_dir_all(&runs).into_diagnostic()?;
        let folder = runs.join(format!("{}-{name}", now.strftime("%Y-%m-%d-%H%M%S")));
        fs::create_dir(&folder)
            .into_diagnostic()
            .wrap_err_with(|| format!("a run needs the new folder {}", folder.display()))?;
        let run = Self { folder };
        run.write("run.json", &info)?;
        println!("Recording {}", run.folder.display());
        Ok(run)
    }

    /// Writes a new JSON file.
    pub fn write(&self, name: &str, value: &impl Serialize) -> Result<()> {
        let file = File::create_new(self.folder.join(name)).into_diagnostic()?;
        serde_json::to_writer(file, value).into_diagnostic()
    }

    /// Adds a line to `games.jsonl`.
    pub fn add_game(&self, game: &Game) -> Result<()> {
        self.append("games.jsonl", game)
    }

    /// Adds a line to `metrics.jsonl`.
    pub fn add_metric(&self, metric: &Metric) -> Result<()> {
        self.append("metrics.jsonl", metric)
    }

    fn append(&self, name: &str, line: &impl Serialize) -> Result<()> {
        let mut text = serde_json::to_string(line).into_diagnostic()?;
        text.push('\n');
        let path = self.folder.join(name);
        let file = OpenOptions::new().create(true).append(true).open(path);
        (file.and_then(|mut file| file.write_all(text.as_bytes()))).into_diagnostic()
    }
}

/// Hashes this program and the files of its bots.
pub fn inputs(specs: &[Spec], device: Device) -> Result<Vec<Input>> {
    let mut paths = vec![std::env::current_exe().into_diagnostic()?];
    for spec in specs {
        paths.extend(spec.files(device)?);
    }
    hash(paths)
}

/// Hashes files, so that a reader can tell exactly what played.
pub fn hash(paths: impl IntoIterator<Item = PathBuf>) -> Result<Vec<Input>> {
    (paths.into_iter())
        .map(|path| {
            let file = fs::read(&path)
                .into_diagnostic()
                .wrap_err_with(|| format!("cannot read {}", path.display()))?;
            let sha256 = format!("{:x}", Sha256::digest(file));
            Ok(Input { path, sha256 })
        })
        .collect()
}

/// Returns the folder of the games that the page lists.
pub fn replays() -> Result<PathBuf> {
    Ok(shuai_store::directory()?.join("replays"))
}

/// Reads `run.json`, the games and `finish.json` of a finished duel.
pub fn read(folder: &Path) -> Result<(Info, Vec<Game>, Finish)> {
    let read = |name| {
        let path = folder.join(name);
        let text = fs::read_to_string(&path).into_diagnostic();
        text.wrap_err_with(|| format!("cannot read {}", path.display()))
    };
    let info = serde_json::from_str(&read("run.json")?).into_diagnostic()?;
    let games = (read("games.jsonl")?.lines())
        .map(serde_json::from_str)
        .collect::<Result<_, _>>();
    let finish = read("finish.json").wrap_err("the run did not finish")?;
    let finish = serde_json::from_str(&finish).into_diagnostic()?;
    Ok((info, games.into_diagnostic()?, finish))
}
