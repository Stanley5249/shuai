//! The folder of each run: what played, on which code, and how every game ended.
//!
//! `scripts/catalog.sql` queries all of them.

use shuai_store::research::{self, Record};
use std::fs::{self, File};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicI64, Ordering};

use miette::{IntoDiagnostic, Result, WrapErr, miette};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::device::Device;
use crate::spec::Spec;

/// The schedule and inputs of a run.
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
    /// Terrain generator name when generated maps are used (`random` or `spanning-tree`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terrain: Option<String>,
}

/// One result.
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

/// One measurement.
#[derive(Debug, Serialize)]
pub struct Metric<'a> {
    pub contender: &'a str,
    pub opponent: &'a str,
    pub name: &'a str,
    pub value: f64,
}

/// The final input check of a duel.
#[derive(Debug, Serialize, Deserialize)]
pub struct Finish {
    /// Whether a file of `Info::files` was another one at the end, so that nobody can tell which
    /// games it played.
    pub inputs_changed: bool,
}

/// A new folder of a run.
pub struct Run {
    pub folder: PathBuf,
    next: AtomicI64,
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
        let now = jiff::ZonedDateTime::now();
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
        let runs = shuai_store::layout::runs()?;
        fs::create_dir_all(&runs).into_diagnostic()?;
        let folder = create_folder(
            &runs,
            &format!("{}-{name}", now.strftime("%Y-%m-%d-%H%M%S")),
        )?;
        let run = Self {
            folder: folder.canonicalize().into_diagnostic()?,
            next: AtomicI64::new(0),
        };
        research::write(
            &shuai_store::directory()?,
            &[Record::Run {
                folder: run.folder.display().to_string(),
                manifest: serde_json::to_string(&info).into_diagnostic()?,
            }],
        )?;
        println!("Recording {}", run.folder.display());
        Ok(run)
    }

    /// Writes a new JSON file.
    pub fn write(&self, name: &str, value: &impl Serialize) -> Result<()> {
        let file = File::create_new(self.folder.join(name)).into_diagnostic()?;
        serde_json::to_writer(file, value).into_diagnostic()
    }

    pub fn add_game(&self, game: &Game) -> Result<()> {
        self.add_games(std::slice::from_ref(game))
    }

    pub fn add_games(&self, games: &[Game]) -> Result<()> {
        let mut rows = Vec::with_capacity(games.len());
        for game in games {
            rows.push(Record::Game {
                folder: self.folder.display().to_string(),
                number: self.next.fetch_add(1, Ordering::Relaxed),
                details: serde_json::to_string(game).into_diagnostic()?,
            });
        }
        research::record(&shuai_store::directory()?, &rows)
    }

    pub fn finish(&self, finish: &Finish) -> Result<()> {
        research::write(
            &shuai_store::directory()?,
            &[Record::Finish {
                folder: self.folder.display().to_string(),
                details: serde_json::to_string(finish).into_diagnostic()?,
            }],
        )
    }
}

/// Creates a folder that no other run has. Runs of the same bots may start in the same second.
fn create_folder(runs: &Path, name: &str) -> Result<PathBuf> {
    for copy in 1_u32.. {
        let folder = match copy {
            1 => runs.join(name),
            _ => runs.join(format!("{name}-{copy}")),
        };
        match fs::create_dir(&folder) {
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            made => {
                return (made.into_diagnostic())
                    .wrap_err_with(|| format!("cannot create the run folder {}", folder.display()))
                    .map(|()| folder);
            }
        }
    }
    Err(miette!("too many runs are named {name}"))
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
            let sha256 = hex::encode(Sha256::digest(file));
            Ok(Input { path, sha256 })
        })
        .collect()
}

/// Returns the folder of the games that the page lists.
pub fn replays() -> Result<PathBuf> {
    shuai_store::layout::replays()
}

/// Reads the schedule and every result of a finished duel.
pub fn read(folder: &Path) -> Result<(Info, Vec<Game>, Finish)> {
    let path = folder.canonicalize().into_diagnostic()?;
    let (info, rows, finish) = research::read(&shuai_store::directory()?, &path.to_string_lossy())?;
    let info = info.ok_or_else(|| miette!("unknown run {}", folder.display()))?;
    let finish = finish.ok_or_else(|| miette!("the run did not finish"))?;
    Ok((
        serde_json::from_str(&info).into_diagnostic()?,
        rows.iter()
            .map(|s| serde_json::from_str(s))
            .collect::<Result<_, _>>()
            .into_diagnostic()?,
        serde_json::from_str(&finish).into_diagnostic()?,
    ))
}

/// Paired bootstrap 95% confidence interval on total wins across paired maps (`pair_wins[i]` in `0..=2`).
#[must_use]
pub fn paired_bootstrap_ci(pair_wins: &[u32]) -> (u32, u32) {
    if pair_wins.is_empty() {
        return (0, 0);
    }
    let mut rng = fastrand::Rng::with_seed(0);
    let count = u32::try_from(pair_wins.len()).expect("pair count fits the seed range");
    let mut totals: Vec<u32> = (0..10_000)
        .map(|_| {
            (0..pair_wins.len())
                .map(|_| pair_wins[rng.u32(..count) as usize])
                .sum()
        })
        .collect();
    totals.sort_unstable();
    (totals[249], totals[9749])
}

/// Exact two-sided binomial sign-test p-value on decisive asymmetric pairs (`wins_2_0` vs `losses_0_2`).
#[must_use]
#[expect(clippy::cast_precision_loss, reason = "pair counts fit f64 exactly")]
pub fn exact_sign_test_p(wins_2_0: u32, losses_0_2: u32) -> f64 {
    let n = usize::try_from(wins_2_0 + losses_0_2).unwrap_or(0);
    if n == 0 {
        return 1.0;
    }
    let k = usize::try_from(wins_2_0.min(losses_0_2)).unwrap_or(0);
    let mut log_fact = vec![0.0_f64; n + 1];
    for i in 1..=n {
        log_fact[i] = log_fact[i - 1] + (i as f64).ln();
    }
    let n_ln2 = (n as f64) * std::f64::consts::LN_2;
    let mut tail = 0.0_f64;
    for i in 0..=k {
        let log_p = log_fact[n] - log_fact[i] - log_fact[n - i] - n_ln2;
        tail += log_p.exp();
    }
    (2.0 * tail).min(1.0)
}

/// Prints paired outcome breakdown, exact two-sided sign-test p-value, and 95% paired bootstrap CI.
pub fn print_paired_summary(pair_wins: &[u32], pair_losses: &[u32], total_games: f64) {
    let (mut swept_win, mut split, mut swept_loss) = (0_u32, 0_u32, 0_u32);
    for (&w, &l) in pair_wins.iter().zip(pair_losses) {
        match w.cmp(&l) {
            std::cmp::Ordering::Greater => swept_win += 1,
            std::cmp::Ordering::Less => swept_loss += 1,
            std::cmp::Ordering::Equal => split += 1,
        }
    }
    let p_value = exact_sign_test_p(swept_win, swept_loss);
    println!(
        "Paired outcomes: {swept_win} won-pair, {split} split/tied, {swept_loss} lost-pair (sign-test p={p_value:.4})"
    );
    if pair_wins.len() >= 8 {
        let (lo, hi) = paired_bootstrap_ci(pair_wins);
        println!(
            "Paired bootstrap 95% win interval: {:.1}% to {:.1}%",
            100.0 * f64::from(lo) / total_games,
            100.0 * f64::from(hi) / total_games
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_of_the_same_second_get_their_own_folders() {
        let runs = tempfile::tempdir().unwrap();
        let names = [(); 3].map(|()| create_folder(runs.path(), "run").unwrap());
        let names = names.map(|path| path.file_name().unwrap().to_owned());
        assert_eq!(names, ["run", "run-2", "run-3"]);
        create_folder(&runs.path().join("missing"), "run").unwrap_err();
    }

    #[test]
    fn paired_bootstrap_keeps_both_seats_together() {
        assert_eq!(paired_bootstrap_ci(&[1; 100]), (100, 100));
        assert_eq!(paired_bootstrap_ci(&[2; 10]), (20, 20));
    }

    #[test]
    fn exact_sign_test_matches_known_binomial_p_values() {
        assert!((exact_sign_test_p(0, 0) - 1.0).abs() < 1e-12);
        assert!((exact_sign_test_p(5, 5) - 1.0).abs() < 1e-12);
        // 10-0 -> 2 * 2^-10 = 2 / 1024
        assert!((exact_sign_test_p(10, 0) - (2.0 / 1024.0)).abs() < 1e-12);
        // Symmetry
        assert!((exact_sign_test_p(9, 1) - exact_sign_test_p(1, 9)).abs() < 1e-12);
    }
}
