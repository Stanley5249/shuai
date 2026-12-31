//! Loads bots and lets them play.

mod remote;

use std::path::PathBuf;
use std::sync::Arc;

use miette::{IntoDiagnostic, Result, WrapErr, miette};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use shuai_net::{Evaluator, Network, Shuai};
use shuai_search::{Client, Insight, Local, Rollout, Searcher, Settings, requests};
use shuai_sim::prelude::{Attack, Bot, View};

use crate::bot::remote::{Process, Remote};
use crate::device::Compute;
use crate::spec::{Policy, Spec};

/// How many moves the page shows.
const LISTED_MOVES: usize = 5;

/// A bot whose model is loaded, which can play many games.
pub struct Player {
    pub spec: Spec,
    source: Source,
}

enum Source {
    Network {
        loaded: Loaded,
        views: usize,
        sharpness: Option<f32>,
    },
    Rollout {
        loaded: Loaded,
        client: Client,
        settings: Settings,
    },
    Server {
        address: String,
        /// Stops with the player, if the player started it.
        _process: Option<Process>,
    },
}

#[derive(Clone)]
struct Loaded {
    network: Arc<Network>,
    /// The first one answers for single boards.
    evaluators: Vec<Arc<dyn Evaluator>>,
}

impl Player {
    /// Loads bots that share the hardware, and prints what will play. A rollout only watches
    /// the time if the game `has_clock`.
    pub fn load(
        specs: &[Spec],
        compute: Compute,
        games: usize,
        has_clock: bool,
    ) -> Result<Vec<Self>> {
        let device = compute.device;
        let is_remote = |spec: &Spec| match spec.policy {
            Policy::Served => true,
            Policy::Rollout => device.needs_trainer(),
            _ => false,
        };
        let mut networks: Vec<(PathBuf, Arc<Network>)> = Vec::new();
        for spec in specs {
            let Some(path) = spec.model()? else {
                println!("{spec}");
                continue;
            };
            let file = std::fs::read(&path)
                .into_diagnostic()
                .wrap_err_with(|| format!("cannot read the model in {}", path.display()))?;
            let hash = hex::encode(Sha256::digest(&file));
            println!("{spec} (sha256 {}, on {})", &hash[..12], device.name());
            if spec.policy == Policy::Rollout {
                println!("It rolls out with {}", spec.rollout(has_clock)?);
            }
            if !is_remote(spec) && networks.iter().all(|(known, _)| *known != path) {
                let network = Network::decode(&file)
                    .into_diagnostic()
                    .wrap_err_with(|| format!("{} does not fit this program", path.display()))?;
                networks.push((path, Arc::new(network)));
            }
        }
        let card_rollouts = specs
            .iter()
            .filter(|spec| spec.policy == Policy::Rollout && device.needs_trainer());
        let card_rollouts = card_rollouts.count();
        if card_rollouts > 0 && card_rollouts + networks.len() > 1 {
            return Err(miette!(
                "`rollout` on {} needs the whole card, so no other bot can use it. Start the bots in two commands with `shuai play custom`, each with its own `--device`",
                device.name()
            ));
        }
        let rolls_out = specs.iter().any(|spec| spec.policy == Policy::Rollout);
        let evaluators = compute.open(&networks, games, rolls_out)?;
        (specs.iter())
            .map(|spec| {
                let source = if spec.policy == Policy::Served {
                    Source::Server {
                        address: spec.source().to_owned(),
                        _process: None,
                    }
                } else if is_remote(spec) {
                    let (process, address) = Process::start(spec, has_clock)?;
                    Source::Server {
                        address,
                        _process: Some(process),
                    }
                } else {
                    let model = spec.model()?;
                    let place = (networks.iter())
                        .position(|(path, _)| Some(path) == model.as_ref())
                        .expect("every network was loaded");
                    let loaded = Loaded {
                        network: Arc::clone(&networks[place].1),
                        evaluators: evaluators[place].clone(),
                    };
                    if spec.policy == Policy::Rollout {
                        Source::Rollout {
                            client: rollouts(&loaded, compute.simulators()),
                            settings: spec.rollout(has_clock)?,
                            loaded,
                        }
                    } else {
                        let (views, sharpness) = spec.play()?;
                        Source::Network {
                            loaded,
                            views,
                            sharpness,
                        }
                    }
                };
                Ok(Self {
                    spec: spec.clone(),
                    source,
                })
            })
            .collect()
    }

    /// Starts a bot for one game. It reports what it thinks, with the turn, after each decision.
    pub fn start(&self, report: impl FnMut(u32, Value) + Send + 'static) -> Result<Box<dyn Bot>> {
        Ok(match &self.source {
            Source::Network {
                loaded,
                views,
                sharpness,
            } => {
                let build = match self.spec.policy {
                    Policy::Raw => Shuai::raw,
                    _ => Shuai::planned,
                };
                Box::new(Reporting {
                    bot: build(Arc::clone(&loaded.evaluators[0]), loaded.network.schema())
                        .with_views(*views)
                        .with_sharpness(*sharpness),
                    report,
                })
            }
            Source::Rollout {
                loaded,
                client,
                settings,
            } => Box::new(RollingOut {
                client: client.clone(),
                settings: *settings,
                schema: loaded.network.schema(),
                game: Game::New,
                planned: Reporting {
                    bot: Shuai::planned(Arc::clone(&loaded.evaluators[0]), loaded.network.schema()),
                    report,
                },
            }),
            Source::Server { address, .. } => Box::new(Remote::connect(address, report)?),
        })
    }
}

/// Starts the thread that plays the short games for every game of a player.
fn rollouts(loaded: &Loaded, threads: usize) -> Client {
    let (client, waiting) = requests();
    let evaluators = loaded.evaluators.clone();
    std::thread::spawn(move || {
        let backend = Local::new(&evaluators, threads);
        if let Err(error) = (Searcher { backend }).serve(&waiting) {
            tracing::error!(%error, "the rollouts stopped");
        }
    });
    client
}

/// Passes on the thoughts or the plan of each decision.
struct Reporting<F> {
    bot: Shuai,
    report: F,
}

impl<F: FnMut(u32, Value) + Send> Bot for Reporting<F> {
    fn decide(&mut self, view: &View) -> Option<Attack> {
        let attack = self.bot.decide(view);
        if let Some(thoughts) = self.bot.thoughts() {
            let moves: Vec<_> = (thoughts.moves.iter().take(LISTED_MOVES))
                .map(|(attack, chance)| json!({ "attack": attack, "chance": chance }))
                .collect();
            (self.report)(
                view.turn,
                json!({"win": thoughts.win, "general": thoughts.general, "moves": moves}),
            );
        } else if let Some(plan) = self.bot.plan() {
            (self.report)(view.turn, json!(Insight::from(plan.clone())));
        }
        attack
    }

    fn watch(&mut self, view: &View, played: Option<Attack>) {
        self.bot.watch(view, played);
    }
}

enum Game {
    New,
    Rollout(Box<Rollout>),
    /// The map is too large.
    TooLarge,
}

/// Decides with short games, or plays the network's own moves on maps that are too large.
struct RollingOut<F> {
    client: Client,
    settings: Settings,
    schema: shuai_net::ObservationSchema,
    game: Game,
    planned: Reporting<F>,
}

impl<F> RollingOut<F> {
    fn rollout(&mut self, view: &View) -> Option<&mut Rollout> {
        if matches!(self.game, Game::New) {
            self.game = match Rollout::new(self.client.clone(), view, self.settings, self.schema) {
                Some(rollout) => Game::Rollout(Box::new(rollout)),
                None => Game::TooLarge,
            };
            if matches!(self.game, Game::TooLarge) {
                tracing::warn!("the map is too large for `rollout`, so the network plays alone");
            }
        }
        match &mut self.game {
            Game::Rollout(rollout) => Some(rollout),
            _ => None,
        }
    }
}

impl<F: FnMut(u32, Value) + Send> Bot for RollingOut<F> {
    fn decide(&mut self, view: &View) -> Option<Attack> {
        let Some(rollout) = self.rollout(view) else {
            return self.planned.decide(view);
        };
        let attack = rollout.decide(view);
        if let Some(insight) = rollout.take_insight() {
            (self.planned.report)(view.turn, json!(insight));
        }
        attack
    }

    fn watch(&mut self, view: &View, played: Option<Attack>) {
        match self.rollout(view) {
            Some(rollout) => rollout.watch(view, played),
            None => self.planned.watch(view, played),
        }
    }
}
