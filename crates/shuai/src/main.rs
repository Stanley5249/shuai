use std::env::VarError;

use miette::{IntoDiagnostic, Result, WrapErr, miette};
use shuai::prelude::*;
use tokio_util::sync::CancellationToken;
use tracing_subscriber::{EnvFilter, filter::LevelFilter, fmt::format::FmtSpan};
use url::Url;

const LIVE_ENDPOINT: &str = "https://ws.generals.io";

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

    // The local server in `web` speaks the same protocol.
    let endpoint = std::env::var("GENERALS_IO_ENDPOINT").unwrap_or(LIVE_ENDPOINT.to_owned());
    let endpoint = Url::parse(&endpoint)
        .into_diagnostic()
        .wrap_err("GENERALS_IO_ENDPOINT is not a URL")?;
    let user_id = std::env::var("GENERALS_IO_USER_ID")
        .into_diagnostic()
        .wrap_err("GENERALS_IO_USER_ID not set")?;

    let plays_whole_matches = match std::env::var("GENERALS_IO_BOT").as_deref() {
        Ok("fighter") => true,
        Ok("opening") | Err(VarError::NotPresent) => false,
        _ => {
            return Err(miette!(
                "GENERALS_IO_BOT is neither `opening` nor `fighter`"
            ));
        }
    };

    let shutdown = CancellationToken::new();
    tokio::spawn(cancel_on_ctrl_c(shutdown.clone()));

    let mut session = Session::connect(endpoint, user_id, shutdown)?;
    // A fixed room lets players rejoin each other. Otherwise every match gets a new room.
    if let Ok(room_id) = std::env::var("GENERALS_IO_ROOM") {
        session = session.with_queue_mode(QueueMode::FixedPrivate(room_id));
    }
    if plays_whole_matches {
        session.run(play_fighter).await
    } else {
        session.run(play_opening).await
    }
}
