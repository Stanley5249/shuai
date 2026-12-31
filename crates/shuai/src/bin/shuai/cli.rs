//! The command line. It only reads arguments and hands typed values to the rest of the crate.

mod play;
mod records;

use std::num::{NonZeroU64, NonZeroUsize};
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};
use miette::{IntoDiagnostic, Result};
use shuai::prelude::*;
use shuai_store::{Setting, Store};
use tokio::runtime::Runtime;
use tokio_util::sync::CancellationToken;

use crate::arena::{self, Arena, TerrainKind};
use crate::device::{Compute, Device};
use crate::duel::{self, Contender, Duel, FIRST_SEED};
use crate::host::{self, DEFAULT_PORT, Here};
use crate::spec::Spec;
use crate::{account, seats, settings};

/// Play, watch and compare generals.io bots.
///
/// A <BOT> is `policy[key=value,...]:model`, such as `V4800`, `planned:V4800` or
/// `rollout[games=64,depth=16]:other/model.safetensors`. A bare name or SHA-256 prefix identifies
/// an archived model. The policies are raw (the default), planned, rollout
/// and served.
#[derive(Debug, Parser)]
#[command(version)]
pub struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Manage the archived models.
    #[command(subcommand)]
    Model(records::Model),
    /// Inspect and migrate research records.
    #[command(subcommand)]
    Storage(records::Storage),
    /// Let bots play, by default against you on this computer. The modes are those of generals.io.
    Play(play::PlayArgs),
    /// Run the local server and its page, where you choose who plays.
    Serve {
        #[command(flatten)]
        here: HereArgs,
        #[command(flatten)]
        compute: ComputeArgs,
    },
    /// Compare a bot with others on paired maps at full speed, without a server.
    Arena(ArenaArgs),
    /// Play formal games between separate processes.
    Duel(DuelArgs),
    /// Manage the generals.io accounts of the bots.
    #[command(subcommand)]
    Account(AccountCommand),
    /// Show the defaults, or change one: the account, bot, device or room.
    Config {
        /// The default to show. All by default.
        setting: Option<Setting>,
        /// The new value.
        #[arg(requires = "setting")]
        value: Option<String>,
    },
    /// Print the folder of the accounts, models, runs and replays.
    Directory,
}

/// Where the server of this computer listens.
#[derive(Debug, Args)]
struct HereArgs {
    /// The port of the server on this computer.
    #[arg(long, default_value_t = DEFAULT_PORT)]
    port: u16,
    /// Play every game on the map of this seed.
    #[arg(long)]
    seed: Option<u64>,
}

impl From<HereArgs> for Here {
    fn from(HereArgs { port, seed }: HereArgs) -> Self {
        Self { port, seed }
    }
}

/// What a bot may use of this computer.
#[derive(Debug, Clone, Copy, Args)]
struct ComputeArgs {
    /// Where the networks run.
    #[arg(long, value_enum, global = true)]
    device: Option<Device>,
    /// How many threads of the processor the networks and short games share. All by default.
    #[arg(long, global = true)]
    cpu_threads: Option<NonZeroUsize>,
}

impl ComputeArgs {
    /// Fills in the reference device, which makes comparisons repeatable.
    fn or_reference(self) -> Compute {
        Compute::new(self.device.unwrap_or(Device::DEFAULT), self.cpu_threads)
    }

    /// Fills in the device of the settings.
    async fn or_setting(self) -> Result<Compute> {
        let device = match self.device {
            Some(device) => device,
            None => settings::device().await?,
        };
        Ok(Compute::new(device, self.cpu_threads))
    }
}

#[derive(Debug, Args)]
struct ArenaArgs {
    /// The bot whose wins count.
    first: Spec,
    /// The bots that it plays against, one after another.
    #[arg(required = true)]
    opponents: Vec<Spec>,
    /// How many games to play against each opponent. Both bots play each map from both sides.
    #[arg(long, default_value = "200")]
    games: NonZeroU64,
    /// The seed of the first map.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// A JSON pool of maps from real replays, such as `dev_maps.json`.
    #[arg(long)]
    pool: Option<PathBuf>,
    /// The kind of generated map, without a pool.
    #[arg(long, value_enum, default_value_t = TerrainKind::Random)]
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

impl From<ArenaArgs> for Arena {
    fn from(args: ArenaArgs) -> Self {
        Self {
            first: args.first,
            opponents: args.opponents,
            games: args.games.get(),
            seed: args.seed,
            pool: args.pool,
            terrain: args.terrain,
            compute: args.compute.or_reference(),
            threads: args.threads,
            all_replays: args.all_replays,
        }
    }
}

#[derive(Debug, Args)]
struct DuelArgs {
    /// A bot, or `program:<path>` for another client. The results are from its perspective.
    first: Contender,
    /// The opponent, in the same form.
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

impl From<DuelArgs> for Duel {
    fn from(args: DuelArgs) -> Self {
        Self {
            contenders: [args.first, args.second],
            seed: args.seed,
            pairs: args.pairs,
            pool: args.pool,
            jobs: args.jobs,
            compute: args.compute.or_reference(),
        }
    }
}

#[derive(Debug, Subcommand)]
enum AccountCommand {
    /// List the accounts, and the names that are not registered yet.
    List,
    /// Save a name to register later.
    Add { name: String },
    /// Register a saved name at generals.io. A username is permanent.
    Register { name: String },
    /// Ask generals.io which name it has for each account.
    Check,
    /// Write every account and setting to a file or a pipe, including the user IDs.
    Export,
    /// Add the accounts and the missing settings of an export from standard input.
    Import,
}

impl AccountCommand {
    async fn run(self) -> Result<()> {
        match self {
            Self::List => account::list().await,
            Self::Add { name } => Store::open().await?.add_account(&name).await,
            Self::Register { name } => account::register(&name).await,
            Self::Check => account::check().await,
            Self::Export => account::export().await,
            Self::Import => account::import().await,
        }
    }
}

impl Cli {
    pub fn run(self) -> Result<()> {
        match self.command {
            Command::Model(command) => command.run(),
            Command::Storage(command) => command.run(),
            Command::Arena(args) => arena::run(&args.into()),
            Command::Duel(args) => wait(duel::run(args.into())),
            Command::Account(command) => wait(command.run()),
            Command::Play(args) => wait(async { args.run(&until_ctrl_c()).await }),
            Command::Serve { here, compute } => wait(async {
                let bots = seats::offer(None, compute.or_setting().await?).await?;
                host::run(&here.into(), bots, &until_ctrl_c()).await
            }),
            Command::Config {
                setting: Some(setting),
                value: Some(value),
            } => wait(settings::change(setting, &value)),
            Command::Config { setting, .. } => wait(settings::show(setting)),
            Command::Directory => {
                println!("{}", shuai_store::directory()?.display());
                Ok(())
            }
        }
    }
}

/// Runs work that waits for a server or the store.
fn wait(work: impl Future<Output = Result<()>>) -> Result<()> {
    Runtime::new().into_diagnostic()?.block_on(work)
}

fn until_ctrl_c() -> CancellationToken {
    let shutdown = CancellationToken::new();
    tokio::spawn(cancel_on_ctrl_c(shutdown.clone()));
    shutdown
}
