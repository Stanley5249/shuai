//! Turns `policy[options]:weights` into a bot.

use std::fmt;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use miette::{IntoDiagnostic, Result, WrapErr, miette};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use shuai_net::{Evaluator, Network, SearchConfig, Shuai, Style};
use shuai_sim::prelude::{Attack, Bot, View};

use crate::device::{self, Device};

/// How many moves the page shows.
const LISTED_MOVES: usize = 5;

/// How a bot decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// The planned opening, exact tactics and the hand-written strategy with the network.
    Standard,
    /// The network's favorite move after the planned opening and exact tactics.
    Planned,
    /// The network's favorite move.
    Raw,
    /// Short games on the card for each decision, by `shuai-train`.
    Rollout,
    /// A `shuai-train serve` that already runs at an address.
    Served,
}

impl Policy {
    const ALL: [Self; 5] = [
        Self::Standard,
        Self::Planned,
        Self::Raw,
        Self::Rollout,
        Self::Served,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Planned => "planned",
            Self::Raw => "raw",
            Self::Rollout => "rollout",
            Self::Served => "served",
        }
    }
}

/// What the command line says about a bot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spec {
    pub policy: Policy,
    /// `key=value`, separated by commas.
    options: String,
    /// The file or the name of the weights, or the address of a server.
    source: String,
}

impl FromStr for Spec {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let spec = |policy, options: &str, source: &str| {
            if source.is_empty() {
                return Err("name the weights after the colon".to_owned());
            }
            Ok(Self {
                policy,
                options: options.to_owned(),
                source: source.to_owned(),
            })
        };
        for policy in Policy::ALL {
            let Some(rest) = text.strip_prefix(policy.name()) else {
                continue;
            };
            if let Some(source) = rest.strip_prefix(':') {
                return spec(policy, "", source);
            }
            if let Some(rest) = rest.strip_prefix('[') {
                let (options, source) =
                    (rest.split_once("]:")).ok_or("write the options as policy[key=value]:file")?;
                return spec(policy, options, source);
            }
        }
        if text.contains('[') {
            let names = Policy::ALL.map(Policy::name).join(", ");
            return Err(format!("the policies are {names}"));
        }
        spec(Policy::Raw, "", text)
    }
}

impl fmt::Display for Spec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.policy.name())?;
        if !self.options.is_empty() {
            write!(f, "[{}]", self.options)?;
        }
        write!(f, ":{}", self.source)
    }
}

impl Spec {
    /// Returns the file of the weights, unless another process holds them. A bare name such as
    /// `V4800` is a file in the `networks` folder that every checkout shares.
    pub fn weights(&self) -> Result<Option<PathBuf>> {
        let path = Path::new(&self.source);
        if self.policy == Policy::Served {
            return Ok(None);
        }
        if path.components().count() > 1 || path.extension().is_some() {
            return Ok(Some(path.to_owned()));
        }
        let networks = shuai_store::directory()?.join("networks");
        Ok(Some(networks.join(path).with_extension("safetensors")))
    }

    /// Returns every file that decides how this bot plays, besides this program.
    pub fn files(&self) -> Result<Vec<PathBuf>> {
        let trainer = (self.policy == Policy::Rollout).then(trainer).transpose()?;
        Ok(self.weights()?.into_iter().chain(trainer).collect())
    }

    /// Returns a short name for the other players.
    pub fn username(&self) -> String {
        let name = (Path::new(&self.source).file_stem())
            .filter(|_| self.policy != Policy::Served)
            .map_or("shuai".into(), |stem| stem.to_string_lossy());
        match self.policy {
            Policy::Raw => name.into_owned(),
            Policy::Served => format!("{name} rollout"),
            policy => format!("{name} {}", policy.name()),
        }
    }

    fn style(&self) -> Result<(Style, SearchConfig)> {
        let mut style = Style::default();
        let mut config = SearchConfig::default();
        for option in self.options.split(',').filter(|option| !option.is_empty()) {
            let (key, value) = (option.split_once('='))
                .ok_or_else(|| miette!("`{option}` should be key=value"))?;
            let number = || -> Result<f32> {
                let number = value.parse().into_diagnostic();
                number.wrap_err_with(|| format!("`{option}` needs a number"))
            };
            match key {
                "patience" => style.patience = number()?,
                "caution" => style.caution = number()?,
                "growth" => style.growth = number()?,
                "reach" => style.reach = number()?,
                "cities" => style.cities = number()?,
                "strike" => style.strike = number()?,
                "watch" => style.watch = number()?,
                "views" => {
                    let views = value.parse().into_diagnostic();
                    config.views = views.wrap_err("`views` needs a whole number")?;
                }
                _ => {
                    return Err(miette!(
                        "`{key}` is not an option of this policy, which takes patience, caution, \
                         growth, reach, cities, strike, watch and views"
                    ));
                }
            }
        }
        Ok((style, config))
    }
}

/// A bot whose weights are loaded, which can play many games.
pub struct Player {
    pub spec: Spec,
    source: Source,
}

enum Source {
    Network {
        network: Arc<Network>,
        evaluator: Arc<dyn Evaluator>,
        style: Style,
        config: SearchConfig,
    },
    Server {
        address: String,
        /// Stops with the player, if the player started it.
        _process: Option<Process>,
    },
}

impl Player {
    /// Loads bots that share one device, and prints what will play.
    pub fn load(specs: &[Spec], device: Device, games: usize) -> Result<Vec<Self>> {
        let mut styles = Vec::new();
        let mut models: Vec<(PathBuf, Arc<Network>)> = Vec::new();
        for spec in specs {
            let is_network = !matches!(spec.policy, Policy::Rollout | Policy::Served);
            styles.push(is_network.then(|| spec.style()).transpose()?);
            let Some(path) = spec.weights()? else {
                println!("{spec}");
                continue;
            };
            let file = std::fs::read(&path)
                .into_diagnostic()
                .wrap_err_with(|| format!("cannot read the weights in {}", path.display()))?;
            let hash = format!("{:x}", Sha256::digest(&file));
            let place = if is_network { device.name() } else { "tt" };
            println!("{spec} (sha256 {}, on {place})", &hash[..12]);
            if is_network && models.iter().all(|(known, _)| *known != path) {
                let network = Network::decode(&file)
                    .into_diagnostic()
                    .wrap_err_with(|| format!("{} does not fit this program", path.display()))?;
                models.push((path, Arc::new(network)));
            }
        }
        let evaluators = device::open(device, &models, games)?;
        (specs.iter().zip(styles))
            .map(|(spec, style)| {
                let source = if let Some((style, config)) = style {
                    let weights = spec.weights()?;
                    let model = (models.iter())
                        .position(|(path, _)| Some(path) == weights.as_ref())
                        .expect("every network was loaded");
                    Source::Network {
                        network: Arc::clone(&models[model].1),
                        evaluator: Arc::clone(&evaluators[model]),
                        style,
                        config,
                    }
                } else if spec.policy == Policy::Served {
                    Source::Server {
                        address: spec.source.clone(),
                        _process: None,
                    }
                } else {
                    let (process, address) = Process::start(spec)?;
                    Source::Server {
                        address,
                        _process: Some(process),
                    }
                };
                Ok(Self {
                    spec: spec.clone(),
                    source,
                })
            })
            .collect()
    }

    /// Starts a bot for one game. It reports what it thinks after each decision that asks the
    /// network.
    pub fn start(&self, report: impl FnMut(Value) + Send + 'static) -> Result<Box<dyn Bot>> {
        Ok(match &self.source {
            Source::Network {
                network,
                evaluator,
                style,
                config,
            } => {
                let build = match self.spec.policy {
                    Policy::Raw => Shuai::raw,
                    Policy::Planned => Shuai::planned,
                    _ => Shuai::new,
                };
                Box::new(Reporting {
                    bot: build(Arc::clone(network))
                        .with_evaluator(Arc::clone(evaluator))
                        .with_style(*style)
                        .with_search_config(*config),
                    report,
                })
            }
            Source::Server { address, .. } => {
                let server = TcpStream::connect(address)
                    .into_diagnostic()
                    .wrap_err_with(|| format!("no `shuai-train serve` answers at {address}"))?;
                server.set_nodelay(true).into_diagnostic()?;
                (server.set_read_timeout(Some(ANSWER_TIMEOUT))).into_diagnostic()?;
                Box::new(Remote(BufReader::new(server)))
            }
        })
    }
}

/// Passes on what the network thought at each decision.
struct Reporting<F> {
    bot: Shuai,
    report: F,
}

impl<F: FnMut(Value) + Send> Bot for Reporting<F> {
    fn decide(&mut self, view: &View) -> Option<Attack> {
        let attack = self.bot.decide(view);
        if let Some(thoughts) = self.bot.thoughts() {
            let moves: Vec<_> = (thoughts.moves.iter().take(LISTED_MOVES))
                .map(|(attack, chance)| json!({ "attack": attack, "chance": chance }))
                .collect();
            (self.report)(json!({
                "turn": view.turn,
                "win": thoughts.win,
                "general": thoughts.general,
                "moves": moves,
            }));
        }
        attack
    }

    fn watch(&mut self, view: &View, played: Option<Attack>) {
        self.bot.watch(view, played);
    }
}

/// Asks `shuai-train serve` for each move, because one process owns the card.
struct Remote(BufReader<TcpStream>);

impl Remote {
    /// Sends a view. The server only decides if this player `moves`.
    fn ask(&mut self, view: &View, moves: bool) -> std::io::Result<Option<Attack>> {
        let mut line = serde_json::to_string(&(moves, view))?;
        line.push('\n');
        self.0.get_mut().write_all(line.as_bytes())?;
        line.clear();
        self.0.read_line(&mut line)?;
        Ok(serde_json::from_str(&line)?)
    }
}

/// How long one answer may take, even when many games share the card.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(60);

/// Without answers the bot would only wait, and its losses would look like real ones.
const GONE: &str = "the server of the rollout bot answers";

impl Bot for Remote {
    fn decide(&mut self, view: &View) -> Option<Attack> {
        self.ask(view, true).expect(GONE)
    }

    fn watch(&mut self, view: &View, _played: Option<Attack>) {
        self.ask(view, false).expect(GONE);
    }
}

/// Returns the program that searches on the card, which is beside this one.
fn trainer() -> Result<PathBuf> {
    let name = format!("shuai-train{}", std::env::consts::EXE_SUFFIX);
    let program = std::env::current_exe().into_diagnostic()?;
    Ok(program.with_file_name(name))
}

/// A `shuai-train serve` that stops when this is dropped.
struct Process(Child);

impl Process {
    /// Starts the server, and returns its address once it is ready.
    fn start(spec: &Spec) -> Result<(Self, String)> {
        let program = trainer()?;
        let weights = spec.weights()?.expect("the served policy starts nothing");
        let mut child = Command::new(&program)
            .arg("serve")
            .arg(weights)
            .args(["127.0.0.1:0", &spec.options])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .into_diagnostic()
            .wrap_err_with(|| {
                let program = program.display();
                format!(
                    "cannot start {program}. Build it with `cargo build --release -p shuai-train`"
                )
            })?;
        let stdout = child.stdout.take().expect("the output is piped");
        let process = Self(child);
        let mut lines = BufReader::new(stdout).lines();
        for line in &mut lines {
            let line = line.into_diagnostic()?;
            // The card's own messages can come first.
            let Ok(ready) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if let Some(address) = ready["address"].as_str() {
                println!("rollout settings: {}", ready["settings"]);
                let address = address.to_owned();
                // The server stops if nobody reads its reports.
                std::thread::spawn(move || {
                    for report in lines.map_while(Result::ok) {
                        tracing::debug!(report, "the rollout server reported");
                    }
                });
                return Ok((process, address));
            }
        }
        Err(miette!("shuai-train stopped before it was ready"))
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        // It may have stopped by itself.
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spec_names_the_policy_its_options_and_the_weights() {
        for (text, policy, options, source, username) in [
            (
                "a/v1.safetensors",
                Policy::Raw,
                "",
                "a/v1.safetensors",
                "v1",
            ),
            (
                r"S:\v1.safetensors",
                Policy::Raw,
                "",
                r"S:\v1.safetensors",
                "",
            ),
            (
                "standard:v1.safetensors",
                Policy::Standard,
                "",
                "v1.safetensors",
                "v1 standard",
            ),
            (
                "rollout[games=64,depth=16]:v1",
                Policy::Rollout,
                "games=64,depth=16",
                "v1",
                "v1 rollout",
            ),
            (
                "served:127.0.0.1:80",
                Policy::Served,
                "",
                "127.0.0.1:80",
                "shuai rollout",
            ),
        ] {
            let spec: Spec = text.parse().unwrap();
            assert_eq!(spec.policy, policy, "{text}");
            assert_eq!((&*spec.options, &*spec.source), (options, source));
            assert_eq!(spec.to_string().parse(), Ok(spec.clone()));
            assert!(username.is_empty() || spec.username() == username, "{text}");
        }
        for text in ["", "raw:", "raw[watch=1", "hybrid[sims=1]:v1"] {
            text.parse::<Spec>().unwrap_err();
        }
        let unknown: Spec = "standard[sims=1]:v1".parse().unwrap();
        unknown.style().unwrap_err();
    }
}
