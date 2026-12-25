use std::sync::Arc;

use miette::{IntoDiagnostic, Result, WrapErr, miette};
use shuai::prelude::*;
use shuai_net::{Network, Shuai};
use shuai_sim::prelude::Roster;
use tokio_util::sync::CancellationToken;
use tracing_subscriber::{EnvFilter, filter::LevelFilter, fmt::format::FmtSpan};
use url::Url;

const LIVE_ENDPOINT: &str = "https://ws.generals.io";
/// The official server that lets bots play the ladder.
const BOT_ENDPOINT: &str = "https://botws.generals.io";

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

    let roster = roster()?;
    // Without a bot, it only plays openings.
    let bot = std::env::var("GENERALS_IO_BOT").ok();
    if let Some(name) = &bot
        && roster.create(name).is_none()
    {
        return Err(miette!("GENERALS_IO_BOT is not one of {roster:?}"));
    }

    let shutdown = CancellationToken::new();
    tokio::spawn(cancel_on_ctrl_c(shutdown.clone()));

    let mut session = Session::connect(endpoint, user_id, shutdown)?;
    // A fixed room lets players rejoin each other. Otherwise every match gets a new room.
    if is_ladder {
        session = session.with_queue_mode(QueueMode::OneVsOne);
    } else if let Ok(room_id) = std::env::var("GENERALS_IO_ROOM") {
        session = session.with_queue_mode(QueueMode::FixedPrivate(room_id));
    }
    let Some(name) = bot else {
        return session.run(play_opening).await;
    };
    session
        .run(async |context: MatchContext<'_>| {
            let bot = roster.create(&name).expect("the name was checked");
            play_whole_match(context, bot).await
        })
        .await
}

/// Returns the bots of the simulator, and `shuai` if `SHUAI_NETWORK` names its file.
fn roster() -> Result<Roster> {
    let mut roster = Roster::default();
    if let Ok(path) = std::env::var("SHUAI_NETWORK") {
        let file = std::fs::read(&path)
            .into_diagnostic()
            .wrap_err_with(|| format!("SHUAI_NETWORK cannot be read from {path}"))?;
        Shuai::join(
            &mut roster,
            Arc::new(Network::decode(&file).into_diagnostic()?),
        );
    }
    Ok(roster)
}
