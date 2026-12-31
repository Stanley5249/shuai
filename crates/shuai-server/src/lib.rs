//! A local server that speaks the part of the generals.io protocol that private rooms need.
//!
//! Bots, browsers and spectators are all clients. A [`Server`] owns the sockets and passes
//! what they say to one task, which owns every room and game. So the rooms need no locks, and
//! a client sees events in the order that they happened.

mod bots;
mod game;
mod http;
mod replays;
mod rooms;
mod socket;

use std::io;
use std::path::PathBuf;
use std::time::Duration;

use shuai_sim::prelude::Setup;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};

pub use bots::{Bots, Playing, Seat};
pub use game::Outcome;
pub use replays::keep_thoughts;

/// How the server behaves.
#[derive(Debug)]
pub struct Config {
    /// The folder of replay files.
    pub replays: PathBuf,
    /// The built web page.
    pub site: PathBuf,
    /// The seed of every map, or `None` for a new map each time.
    pub seed: Option<u64>,
    /// The pace of games.
    pub timing: Timing,
    /// The bots that the page can seat.
    pub bots: Option<Bots>,
    /// A single game that replaces the rooms and the page.
    pub duel: Option<Duel>,
}

/// The time before the first turn and between turns.
#[derive(Debug, Clone, Copy)]
#[expect(missing_docs, reason = "the struct describes both")]
pub struct Timing {
    pub pre_game: Duration,
    pub turn: Duration,
}

impl Default for Timing {
    /// The pace of the official server.
    fn default() -> Self {
        Self {
            pre_game: Duration::from_millis(1500),
            turn: Duration::from_millis(500),
        }
    }
}

/// One formal game between two known clients.
#[derive(Debug)]
pub struct Duel {
    /// The only room that opens.
    pub room: String,
    /// The user IDs, in the order of their seats.
    pub players: [String; 2],
    /// How the game starts.
    pub setup: Setup,
    /// The turn that ends the game without a winner.
    pub max_turns: u32,
    /// Receives the result, or why there is none.
    pub result: oneshot::Sender<Result<Outcome, String>>,
}

impl Duel {
    /// Tells whether an event may reach the room. Nobody may watch, because a player who opens
    /// a second connection would see the whole map.
    fn admits(&self, event: &socket::Event) -> bool {
        let text = |index| event.read::<String>(index);
        match event.name.as_str() {
            "watch_private" | "visit_private" => false,
            "join_private" => {
                text(0).is_some_and(|room| room == self.room)
                    && text(1).is_some_and(|user| self.players.contains(&user))
            }
            _ => true,
        }
    }
}

/// A server that listens on this computer only.
#[derive(Debug)]
pub struct Server {
    listener: TcpListener,
    config: Config,
}

impl Server {
    /// Takes a port, or any free one for 0.
    ///
    /// # Errors
    /// Returns an error if the port is not free.
    pub async fn bind(port: u16, config: Config) -> io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port)).await?;
        Ok(Self { listener, config })
    }

    /// Returns the address for clients and browsers.
    ///
    /// # Errors
    /// Returns an error if the socket has no address.
    pub fn url(&self) -> io::Result<String> {
        Ok(format!("http://{}", self.listener.local_addr()?))
    }

    /// Serves until the future is dropped.
    ///
    /// # Errors
    /// Returns an error if the socket fails.
    pub async fn run(self) -> io::Result<()> {
        let url = self.url()?;
        let Self { listener, config } = self;
        let (messages, inbox) = mpsc::unbounded_channel();
        let site = config.duel.is_none().then(|| config.site.clone());
        let app = http::router(messages.clone(), config.replays.clone(), site);
        tokio::select! {
            served = axum::serve(listener, app).into_future() => served,
            () = rooms::run(config, url, messages, inbox) => Ok(()),
        }
    }
}
