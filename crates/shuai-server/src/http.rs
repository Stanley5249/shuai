//! What the server offers over HTTP: the socket, the replays and the page.

use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, Request, State};
use axum::http::header::{HOST, ORIGIN};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::Value;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::oneshot;
use tokio::task::spawn_blocking;
use tower_http::services::{ServeDir, ServeFile};

use crate::replays;
use crate::socket::{self, Message};

const MAX_UPLOAD: usize = 32 << 20;

/// An answer, or a sentence for the page to show.
type Answer = Result<Response, (StatusCode, String)>;

/// Serves only the socket without a `site`.
pub fn router(
    messages: UnboundedSender<Message>,
    folder: PathBuf,
    site: Option<PathBuf>,
) -> Router {
    let socket = Router::new()
        .route("/socket.io/", get(socket::connect).post(socket::accept))
        .with_state(messages.clone());
    let Some(site) = site else {
        return socket;
    };
    let replays = Router::new()
        .route("/api/replays", get(list).post(upload))
        .route("/api/replays/{id}", get(open))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD))
        .with_state(Arc::new(folder));
    let games = Router::new()
        .route("/api/games", get(games))
        .with_state(messages);
    // The page reads the rest of the address by itself.
    let index = ServeFile::new(site.join("index.html"));
    (socket.merge(replays).merge(games))
        .fallback_service(ServeDir::new(site).fallback(index))
        .layer(middleware::from_fn(refuse_other_sites))
}

/// Browsers let any site open a socket to this computer, where it could start bots.
async fn refuse_other_sites(request: Request, next: Next) -> Response {
    if is_foreign(request.headers()) {
        return StatusCode::FORBIDDEN.into_response();
    }
    next.run(request).await
}

fn is_foreign(headers: &HeaderMap) -> bool {
    let read = |name| headers.get(name).and_then(|value| value.to_str().ok());
    read(ORIGIN).is_some_and(|origin| {
        let host = origin.split_once("://").map(|(_, host)| host);
        host != read(HOST)
    })
}

async fn games(State(messages): State<UnboundedSender<Message>>) -> Answer {
    let (sender, games) = oneshot::channel();
    let _ = messages.send(Message::Games(sender));
    Ok(Json(games.await.map_err(internal)?).into_response())
}

async fn list(State(folder): State<Arc<PathBuf>>) -> Answer {
    let entries = spawn_blocking(move || replays::list(&folder)).await;
    let entries = entries.map_err(internal)?;
    Ok(Json(entries).into_response())
}

async fn open(State(folder): State<Arc<PathBuf>>, Path(id): Path<String>) -> Answer {
    let file = replays::read(&folder, &id).await.map_err(|error| {
        tracing::warn!(%error, id, "could not ask the official server for a replay");
        let text = "The replay is not on this computer, and generals.io did not answer.";
        (StatusCode::BAD_GATEWAY, text.to_owned())
    })?;
    let missing = || {
        (
            StatusCode::NOT_FOUND,
            "There is no replay with this ID.".to_owned(),
        )
    };
    let file = file.ok_or_else(missing)?;
    let thoughts = replays::thoughts(&folder, &id).await;
    play(file, thoughts).await
}

async fn upload(file: Bytes) -> Answer {
    play(file.into(), Vec::new()).await
}

async fn play(file: Vec<u8>, thoughts: Vec<Value>) -> Answer {
    let turns = spawn_blocking(move || replays::play(&file, &thoughts)).await;
    let turns = (turns.map_err(internal)?).map_err(|error| {
        let text = format!("This replay cannot be played: {error}.");
        (StatusCode::UNPROCESSABLE_ENTITY, text)
    })?;
    Ok(Json(turns).into_response())
}

fn internal(error: impl std::error::Error) -> (StatusCode, String) {
    tracing::error!(%error, "a request failed");
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        "The server failed.".to_owned(),
    )
}
