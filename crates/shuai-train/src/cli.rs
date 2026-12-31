//! The command line. It only reads arguments and hands typed values to the rest of the crate.

use std::error::Error;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use clap::{Args, Parser, Subcommand, ValueEnum};
use shuai_net::Shape;

use crate::managed::{self, Options};
use crate::networks::{load_answers, parse_shape};
use crate::positions::{self, Wanted};
use crate::rollout::{self, Question};
use crate::{ppo, recording};

/// Train the Shuai network, and run it on the Tenstorrent card.
///
/// A <MODEL> is a file, or the name or SHA-256 prefix of an archived model.
#[derive(Debug, Parser)]
#[command(version)]
pub struct Cli {
    /// The command that runs Python with TTNN. By default, the `tt` environment of the project.
    #[arg(long, env = "SHUAI_PYTHON", global = true)]
    python: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Start a training run, and print its ID.
    Start(Start),
    /// Continue an interrupted run with its original settings.
    Resume {
        id: String,
        /// Print how long each part of a round takes.
        #[arg(long)]
        profile: bool,
    },
    /// Compare two searches, or two networks, on the card.
    Rollout {
        model: PathBuf,
        seed: u64,
        /// Maps to play from both seats.
        pairs: usize,
        /// The search, such as `games=64,depth=16`.
        #[arg(long, default_value = "", hide_default_value = true, value_parser = search)]
        settings: shuai_search::Settings,
        /// The search of the opponent.
        #[arg(long, default_value = "", hide_default_value = true, value_parser = search)]
        opponent_settings: shuai_search::Settings,
        /// The network of the opponent. By default, the same one.
        #[arg(long, value_name = "MODEL")]
        opponent: Option<PathBuf>,
        /// Stop each game after this many updates, to compare how the sides grow.
        #[arg(long, default_value_t = u32::MAX, hide_default_value = true)]
        turns: u32,
    },
    /// Judge fixed searches on the same positions, without matches.
    Trial {
        question: TrialQuestion,
        model: PathBuf,
        seed: u64,
        games: usize,
        /// The positions of each player.
        positions: usize,
    },
    /// Decide for live games over TCP.
    Serve {
        model: PathBuf,
        /// Where to listen, such as `127.0.0.1:0` for any free port.
        address: String,
        /// The search, such as `games=64,depth=16`.
        #[arg(long, default_value = "", hide_default_value = true, value_parser = search)]
        settings: shuai_search::Settings,
    },
    /// Build and score pools of recorded positions.
    #[command(subcommand)]
    Positions(Positions),
    /// Turn a replay from the arena into the format of generals.io.
    ExportReplay { game: PathBuf, output: PathBuf },
}

#[derive(Debug, Args)]
struct Start {
    seed: u64,
    rounds: NonZeroUsize,
    /// The first weights. By default, they are random.
    #[arg(value_name = "MODEL")]
    first: Option<PathBuf>,
    /// How PPO learns, such as `rate=1e-4,entropy=0.001`.
    #[arg(long, value_name = "KEY=VALUE,...", default_value = "", hide_default_value = true, value_parser = learning)]
    ppo: ppo::Settings,
    /// The size of a random network: baseline, medium, small, tiny or `width,layers,heads,hidden`.
    #[arg(long, default_value = "baseline", value_parser = parse_shape, conflicts_with = "first")]
    shape: Shape,
    /// Mix neighboring tokens in a random network, instead of learning their places.
    #[arg(long, conflicts_with = "first")]
    geovit: bool,
    /// Add layers that imagine the next position. They need `dreams` in --ppo.
    #[arg(long, value_name = "LAYERS", default_value_t = 0)]
    dynamics: usize,
    /// A folder of frozen networks that play against the policy.
    #[arg(long, value_name = "FOLDER")]
    league: Option<PathBuf>,
    /// A pool of positions for `positions` in --ppo.
    #[arg(long, value_name = "FILE")]
    positions: Option<PathBuf>,
    /// A pool of maps for the starts. By default, the generator makes them.
    #[arg(long, value_name = "FILE")]
    maps: Option<PathBuf>,
    /// The updates between two samples of the gradients, or 0 for none.
    #[arg(long, value_name = "UPDATES", default_value_t = 64)]
    gradient_interval: usize,
    /// Print how long each part of a round takes.
    #[arg(long)]
    profile: bool,
}

#[derive(Debug, Subcommand)]
enum Positions {
    /// Write what both players own over the course of each replay.
    Scan {
        replays: PathBuf,
        output: PathBuf,
        /// The updates between two rows.
        every: u32,
    },
    /// Draw positions from replays, and keep those that both sides can still win.
    Pool {
        maps: PathBuf,
        replays: PathBuf,
        model: PathBuf,
        output: PathBuf,
        seed: u64,
        /// The most positions of each replay.
        each: usize,
        /// The games that judge each position.
        games: usize,
        /// Pools with maps to leave out.
        #[arg(long, value_name = "MAPS")]
        avoid: Vec<PathBuf>,
    },
    /// Play each position from both seats against a baseline.
    Score {
        positions: PathBuf,
        model: PathBuf,
        baseline: PathBuf,
        repeats: usize,
        seed: u64,
    },
    /// Judge the trade of each position.
    Trade {
        positions: PathBuf,
        model: PathBuf,
        /// The games of each plan.
        games: usize,
        seed: u64,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum TrialQuestion {
    /// Whether a longer list of moves needs more games.
    Width,
    /// Whether longer games need more of them.
    Depth,
    /// Whether more games help when their mean counts for more.
    Games,
}

fn learning(text: &str) -> Result<ppo::Settings, String> {
    ppo::Settings::parse(text).map_err(|error| error.to_string())
}

fn search(text: &str) -> Result<shuai_search::Settings, String> {
    shuai_search::Settings::parse(text).map_err(|error| error.to_string())
}

/// Finds the Python that `pixi install -e tt` puts in the project.
fn bundled_python() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.pixi/envs/tt/bin/python");
    if path.is_file() {
        path.display().to_string()
    } else {
        "python".to_owned()
    }
}

impl Cli {
    pub fn run(self) -> Result<(), Box<dyn Error>> {
        let python = &self.python.unwrap_or_else(bundled_python);
        match self.command {
            Command::Start(start) => start.run(python),
            Command::Resume { id, profile } => managed::resume(python, &id, profile),
            Command::Rollout {
                model,
                seed,
                pairs,
                settings,
                opponent_settings,
                opponent,
                turns,
            } => rollout::measure(
                python,
                &load_answers(&model)?,
                seed,
                pairs,
                [settings, opponent_settings],
                opponent.as_deref().map(load_answers).transpose()?.as_ref(),
                turns,
            ),
            Command::Trial {
                question,
                model,
                seed,
                games,
                positions,
            } => {
                let question = match question {
                    TrialQuestion::Width => Question::Width,
                    TrialQuestion::Depth => Question::Depth,
                    TrialQuestion::Games => Question::Games,
                };
                let network = load_answers(&model)?;
                rollout::try_selectors(python, &network, seed, games, positions, question)
            }
            Command::Serve {
                model,
                address,
                settings,
            } => rollout::serve(python, &load_answers(&model)?, &address, settings),
            Command::Positions(command) => command.run(python),
            Command::ExportReplay { game, output } => recording::export(&game, &output),
        }
    }
}

impl Start {
    fn run(self, python: &str) -> Result<(), Box<dyn Error>> {
        let shape = Shape {
            spatial: self.geovit,
            ..self.shape
        };
        if shape.spatial && !shape.hidden.is_multiple_of(192) {
            return Err("--geovit needs a hidden multiple of 192".into());
        }
        let options = Options {
            ppo: self.ppo,
            shape,
            dynamics: self.dynamics,
            gradient_interval: self.gradient_interval,
            league: self.league,
            positions: self.positions,
            maps: self.maps,
        };
        managed::start(
            python,
            self.seed,
            self.rounds,
            self.first.as_deref(),
            options,
            self.profile,
        )
    }
}

impl Positions {
    fn run(self, python: &str) -> Result<(), Box<dyn Error>> {
        match self {
            Self::Scan {
                replays,
                output,
                every,
            } => positions::scan(&replays, &output, every),
            Self::Pool {
                maps,
                replays,
                model,
                output,
                seed,
                each,
                games,
                avoid,
            } => {
                let wanted = Wanted { seed, each, games };
                let network = load_answers(&model)?;
                positions::collect(&maps, &avoid, &replays, python, &network, &output, &wanted)
            }
            Self::Score {
                positions,
                model,
                baseline,
                repeats,
                seed,
            } => {
                let networks = [&load_answers(&model)?, &load_answers(&baseline)?];
                positions::score(
                    python,
                    &positions::load(&positions)?,
                    networks,
                    repeats,
                    seed,
                )
            }
            Self::Trade {
                positions,
                model,
                games,
                seed,
            } => {
                let network = load_answers(&model)?;
                positions::trade(python, &positions::load(&positions)?, &network, games, seed)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::*;

    #[test]
    fn the_arguments_fit_together() {
        Cli::command().debug_assert();
        for bad in [
            &["start", "1", "2", "model", "--shape", "tiny"][..],
            &["start", "1", "2", "--ppo", "rates=1"],
            &["start", "1", "0"],
        ] {
            let line = ["shuai-train"].iter().chain(bad);
            assert!(
                Cli::try_parse_from(line).is_err(),
                "expected an error for {bad:?}"
            );
        }
    }
}
