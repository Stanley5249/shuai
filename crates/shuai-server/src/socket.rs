//! The part of Engine.IO 4 and Socket.IO 5 that game clients use.
//!
//! It covers one namespace, text events, acknowledgements and the WebSocket transport. Some
//! bots open a session over HTTP first, so a request without an upgrade also gets one.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use axum::extract::ws::{Message as Frame, WebSocket, WebSocketUpgrade};
use axum::extract::{FromRequestParts, Query, State};
use axum::http::Request;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::oneshot;
use tokio::time::MissedTickBehavior;

const PING_INTERVAL: Duration = Duration::from_secs(25);

/// A connection, which stays unique while the server runs.
pub type ClientId = u64;

/// What the rooms receive.
#[derive(Debug)]
pub enum Message {
    Joined(ClientId, Client),
    Event(ClientId, Event),
    Left(ClientId),
    /// The clock of a game.
    Tick(u64),
    /// A seated bot, by user ID, ended by itself.
    Stopped(String, Result<(), String>),
    /// It is time to see whether anyone is still in a room.
    Deserted(String),
    /// Someone asks for the running games.
    Games(oneshot::Sender<Value>),
}

/// An event from a client, with the ID of its acknowledgement if it wants one.
#[derive(Debug)]
pub struct Event {
    pub name: String,
    pub data: Vec<Value>,
    pub ack: Option<String>,
}

impl Event {
    /// Parses what follows `42` in a packet.
    fn parse(packet: &str) -> Option<Self> {
        let (ack, body) = packet.split_at(packet.find('[')?);
        let mut data: Vec<Value> = serde_json::from_str(body).ok()?;
        let Value::String(name) = data.first_mut()?.take() else {
            return None;
        };
        data.remove(0);
        Some(Self {
            name,
            data,
            ack: (!ack.is_empty()).then(|| ack.to_owned()),
        })
    }

    /// Reads one argument, or `None` if it is missing or has another type.
    pub fn read<T: for<'de> Deserialize<'de>>(&self, index: usize) -> Option<T> {
        T::deserialize(self.data.get(index)?).ok()
    }
}

/// Sends events to one client. Sending to one that left does nothing.
#[derive(Debug, Clone)]
pub struct Client(UnboundedSender<String>);

impl Client {
    #[cfg(test)]
    pub(crate) fn from_sender(sender: UnboundedSender<String>) -> Self {
        Self(sender)
    }

    /// Sends an event with a tuple or array of arguments.
    pub fn emit(&self, name: &str, data: impl Serialize) {
        let mut packet = json!([name]);
        if let (Value::Array(all), Ok(Value::Array(data))) =
            (&mut packet, serde_json::to_value(data))
        {
            all.extend(data);
        }
        let _ = self.0.send(format!("42{packet}"));
    }

    pub fn acknowledge(&self, id: &str, value: &Value) {
        let _ = self.0.send(format!("43{id}[{value}]"));
    }
}

#[derive(Debug, Deserialize)]
pub struct Session {
    /// Present if the client opened its session over HTTP.
    sid: Option<String>,
}

pub async fn connect(
    State(messages): State<UnboundedSender<Message>>,
    Query(session): Query<Session>,
    request: Request<axum::body::Body>,
) -> Response {
    let (mut parts, _) = request.into_parts();
    match WebSocketUpgrade::from_request_parts(&mut parts, &()).await {
        Ok(upgrade) => {
            let is_upgrade = session.sid.is_some();
            upgrade.on_upgrade(move |socket| talk(socket, messages, is_upgrade))
        }
        Err(_) if session.sid.is_none() => open(&["websocket"]).into_response(),
        // Only the WebSocket carries events, so there is never anything to poll for.
        Err(_) => "6".into_response(),
    }
}

/// Accepts the packets that a client posts before it upgrades. [`talk`] answers them.
pub async fn accept() -> &'static str {
    "ok"
}

fn open(upgrades: &[&str]) -> String {
    let handshake = json!({
        "sid": format!("{:016x}", fastrand::u64(..)),
        "upgrades": upgrades,
        "pingInterval": PING_INTERVAL.as_millis(),
        "pingTimeout": 20_000,
        "maxPayload": 1_000_000,
    });
    format!("0{handshake}")
}

async fn talk(mut socket: WebSocket, messages: UnboundedSender<Message>, is_upgrade: bool) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    if !is_upgrade && socket.send(Frame::text(open(&[]))).await.is_err() {
        return;
    }
    let (sender, outbox) = mpsc::unbounded_channel();
    exchange(&mut socket, id, &Client(sender), outbox, &messages).await;
    let _ = messages.send(Message::Left(id));
}

/// Passes packets both ways until either side ends the connection.
async fn exchange(
    socket: &mut WebSocket,
    id: ClientId,
    client: &Client,
    mut outbox: UnboundedReceiver<String>,
    messages: &UnboundedSender<Message>,
) {
    let mut ping = tokio::time::interval(PING_INTERVAL);
    ping.set_missed_tick_behavior(MissedTickBehavior::Delay);
    ping.reset();
    let mut joined = false;
    loop {
        let reply = tokio::select! {
            _ = ping.tick() => "2".to_owned(),
            Some(packet) = outbox.recv() => packet,
            frame = socket.recv() => {
                let Some(Ok(frame)) = frame else { return };
                let Frame::Text(text) = frame else { continue };
                match text.as_str() {
                    "2" => "3".to_owned(),
                    "2probe" => "3probe".to_owned(),
                    // A client that upgrades has already asked for the namespace over HTTP.
                    "5" | "40" => {
                        if !joined {
                            joined = true;
                            let _ = messages.send(Message::Joined(id, client.clone()));
                        }
                        format!("40{}", json!({ "sid": id.to_string() }))
                    }
                    "1" | "41" => return,
                    text => {
                        if let Some(event) = text.strip_prefix("42").and_then(Event::parse) {
                            let _ = messages.send(Message::Event(id, event));
                        }
                        continue;
                    }
                }
            }
        };
        if socket.send(Frame::text(reply)).await.is_err() {
            return;
        }
    }
}
