use std::io::{self, BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use miette::{IntoDiagnostic, Result, WrapErr, miette};
use shuai::prelude::*;
use shuai_net::{Evaluator, LatentConfig, Network, SearchConfig, Shuai};
use shuai_sim::prelude::{Attack, Bot, View};
use tokio_util::sync::CancellationToken;
use tracing_subscriber::{EnvFilter, filter::LevelFilter, fmt::format::FmtSpan};
use url::Url;

const LIVE_ENDPOINT: &str = "https://ws.generals.io";
/// The official server that lets bots play the ladder.
const BOT_ENDPOINT: &str = "https://botws.generals.io";
const DEFAULT_NETWORK: &str = "networks/shuai.safetensors";
/// Default per-turn wall-clock search budget inside the 500 ms tick, leaving >= 260 ms margin.
const DEFAULT_SEARCH_MS: u64 = 240;

struct TimedShuai {
    inner: Shuai,
    budget: Duration,
}

impl Bot for TimedShuai {
    fn decide(&mut self, view: &View) -> Option<Attack> {
        let start = Instant::now();
        let deadline = start + self.budget;
        let attack = self
            .inner
            .decide_with_deadline(view, &|| Instant::now() >= deadline);
        if let Some(found) = self.inner.findings() {
            tracing::debug!(
                turn = view.turn,
                elapsed = ?start.elapsed(),
                simulations = found.simulations,
                mean_depth = found.mean_depth,
                depth = found.depth,
                "searched"
            );
        }
        attack
    }

    fn replay(&mut self, view: &View, played: Option<Attack>) {
        self.inner.replay(view, played);
    }

    fn watch(&mut self, view: &View, played: Option<Attack>) {
        self.inner.watch(view, played);
    }
}

/// Asks a running `shuai-train serve` for each move, because one process owns the card.
struct ServedShuai {
    server: BufReader<TcpStream>,
}

impl ServedShuai {
    fn connect(address: &str) -> io::Result<Self> {
        let server = TcpStream::connect(address)?;
        server.set_nodelay(true)?;
        Ok(Self {
            server: BufReader::new(server),
        })
    }

    /// Sends a view. The server only searches if this player `moves`.
    fn ask(&mut self, view: &View, moves: bool) -> io::Result<Option<Attack>> {
        let mut line = serde_json::to_string(&(moves, view))?;
        line.push('\n');
        self.server.get_mut().write_all(line.as_bytes())?;
        line.clear();
        self.server.read_line(&mut line)?;
        Ok(serde_json::from_str(&line)?)
    }
}

impl Bot for ServedShuai {
    fn decide(&mut self, view: &View) -> Option<Attack> {
        self.ask(view, true).unwrap_or_else(|error| {
            tracing::error!(%error, "the search server did not answer");
            None
        })
    }

    fn watch(&mut self, view: &View, _played: Option<Attack>) {
        if let Err(error) = self.ask(view, false) {
            tracing::error!(%error, "the search server did not answer");
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .pretty()
        .with_span_events(FmtSpan::NEW | FmtSpan::CLOSE)
        .with_env_filter(
            EnvFilter::builder()
                .with_default_directive(LevelFilter::INFO.into())
                .from_env_lossy(),
        )
        .init();

    let is_ladder = match std::env::var("GENERALS_IO_QUEUE").as_deref() {
        Ok("1v1") => true,
        Ok(_) => return Err(miette!("GENERALS_IO_QUEUE can only be 1v1")),
        Err(_) => false,
    };
    // The local server in `web` speaks the same protocol.
    let endpoint = std::env::var("GENERALS_IO_ENDPOINT").unwrap_or_else(|_| {
        let endpoint = if is_ladder {
            BOT_ENDPOINT
        } else {
            LIVE_ENDPOINT
        };
        endpoint.to_owned()
    });
    let endpoint = Url::parse(&endpoint)
        .into_diagnostic()
        .wrap_err("GENERALS_IO_ENDPOINT is not a URL")?;
    let user_id = std::env::var("GENERALS_IO_USER_ID")
        .into_diagnostic()
        .wrap_err("GENERALS_IO_USER_ID not set")?;

    let (network, network_path) = load_network()?;
    let evaluator: Option<Arc<dyn Evaluator>> = match std::env::var("SHUAI_BACKEND").as_deref() {
        Ok("tt") => {
            tracing::info!(path = %network_path.display(), "starting Tenstorrent inference backend");
            Some(Arc::new(TtEvaluator::start(&network_path, None)?))
        }
        Ok("cpu") | Err(std::env::VarError::NotPresent) => None,
        _ => return Err(miette!("SHUAI_BACKEND must be cpu or tt")),
    };
    let build = match std::env::var("SHUAI_POLICY").as_deref() {
        Ok("raw") => Shuai::raw,
        Ok("planned") => Shuai::planned,
        Ok("search") => Shuai::search,
        Ok("hybrid") => Shuai::hybrid,
        Ok("latent") if network.shape().dynamics == 0 => {
            return Err(miette!("SHUAI_POLICY=latent needs a network with dynamics"));
        }
        Ok("latent") => Shuai::latent,
        Ok("standard") | Err(std::env::VarError::NotPresent) => Shuai::new,
        _ => {
            return Err(miette!(
                "SHUAI_POLICY must be standard, raw, planned, search, hybrid or latent"
            ));
        }
    };
    let (search_config, search_budget) = parse_search_env(evaluator.is_some())?;
    let latent_config = LatentConfig {
        simulations: search_config.simulations,
        views: search_config.views,
        // The game waits for this decision, so the views may use half of the machine.
        threads: std::thread::available_parallelism().map_or(1, |count| count.get().div_ceil(2)),
        ..LatentConfig::default()
    };
    let server = std::env::var("SHUAI_SERVER");
    let shutdown = CancellationToken::new();
    tokio::spawn(cancel_on_ctrl_c(shutdown.clone()));

    let mut session = Session::connect(endpoint, user_id, shutdown)?;
    // A fixed room lets players rejoin each other. Otherwise every match gets a new room.
    if is_ladder {
        session = session.with_queue_mode(QueueMode::OneVsOne);
    } else if let Ok(room_id) = std::env::var("GENERALS_IO_ROOM") {
        session = session.with_queue_mode(QueueMode::FixedPrivate(room_id));
    }
    session
        .run(async |context: MatchContext<'_>| {
            if let Ok(address) = &server {
                let bot = ServedShuai::connect(address)
                    .into_diagnostic()
                    .wrap_err("SHUAI_SERVER does not answer")?;
                return play_whole_match(context, Box::new(bot)).await;
            }
            let mut bot = build(Arc::clone(&network))
                .with_search_config(search_config)
                .with_latent_config(latent_config);
            if let Some(eval) = &evaluator {
                bot = bot.with_evaluator(Arc::clone(eval));
            }
            play_whole_match(
                context,
                Box::new(TimedShuai {
                    inner: bot,
                    budget: search_budget,
                }),
            )
            .await
        })
        .await
}

fn parse_search_env(using_tt: bool) -> Result<(SearchConfig, Duration)> {
    let mut cfg = SearchConfig::default();
    if using_tt {
        cfg.simulations = 192;
        cfg.batch_size = 16;
    }
    if let Ok(raw) = std::env::var("SHUAI_SEARCH_SIMS") {
        cfg.simulations = raw
            .parse()
            .into_diagnostic()
            .wrap_err("SHUAI_SEARCH_SIMS must be a non-negative integer")?;
    }
    if let Ok(raw) = std::env::var("SHUAI_SEARCH_BATCH") {
        cfg.batch_size = raw
            .parse::<usize>()
            .into_diagnostic()
            .wrap_err("SHUAI_SEARCH_BATCH must be a positive integer")?
            .max(1);
    }
    if let Ok(raw) = std::env::var("SHUAI_SEARCH_STATIC") {
        cfg.static_eval_weight = raw
            .parse::<f32>()
            .into_diagnostic()
            .wrap_err("SHUAI_SEARCH_STATIC must be a float in [0, 1]")?
            .clamp(0.0, 1.0);
    }
    if let Ok(raw) = std::env::var("SHUAI_VIEWS") {
        cfg.views = raw
            .parse::<usize>()
            .into_diagnostic()
            .wrap_err("SHUAI_VIEWS must be a positive integer")?
            .clamp(1, 64);
    }
    let ms = match std::env::var("SHUAI_SEARCH_MS") {
        Ok(raw) => raw
            .parse::<u64>()
            .into_diagnostic()
            .wrap_err("SHUAI_SEARCH_MS must be milliseconds")?,
        Err(std::env::VarError::NotPresent) => DEFAULT_SEARCH_MS,
        Err(err) => return Err(err).into_diagnostic(),
    };
    Ok((cfg, Duration::from_millis(ms)))
}

fn load_network() -> Result<(Arc<Network>, PathBuf)> {
    let path = PathBuf::from(
        std::env::var("SHUAI_NETWORK").unwrap_or_else(|_| DEFAULT_NETWORK.to_owned()),
    );
    let file = std::fs::read(&path)
        .into_diagnostic()
        .wrap_err_with(|| format!("SHUAI_NETWORK cannot be read from {}", path.display()))?;
    Ok((Arc::new(Network::decode(&file).into_diagnostic()?), path))
}
