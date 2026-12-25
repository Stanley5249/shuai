use std::path::PathBuf;
use std::sync::Arc;

use miette::{IntoDiagnostic, Result, WrapErr, miette};
use shuai::prelude::*;
use shuai_net::{Evaluator, Network, Shuai};
use tokio_util::sync::CancellationToken;
use tracing_subscriber::{EnvFilter, filter::LevelFilter, fmt::format::FmtSpan};
use url::Url;

const LIVE_ENDPOINT: &str = "https://ws.generals.io";
/// The official server that lets bots play the ladder.
const BOT_ENDPOINT: &str = "https://botws.generals.io";
const DEFAULT_NETWORK: &str = "networks/shuai.safetensors";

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
        Ok("search") => Shuai::search,
        Ok("hybrid") => Shuai::hybrid,
        Ok("standard") | Err(std::env::VarError::NotPresent) => Shuai::new,
        _ => {
            return Err(miette!(
                "SHUAI_POLICY must be standard, raw, search or hybrid"
            ));
        }
    };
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
            let mut bot = build(Arc::clone(&network));
            if let Some(eval) = &evaluator {
                bot = bot.with_evaluator(Arc::clone(eval));
            }
            play_whole_match(context, Box::new(bot)).await
        })
        .await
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
