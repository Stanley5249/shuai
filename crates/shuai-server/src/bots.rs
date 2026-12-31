//! The bots that a person can seat from the page.

use std::fmt;
use std::pin::Pin;

use tokio::task::AbortHandle;

use crate::socket::ClientId;

/// The work of one bot, which ends with a sentence if it failed.
pub type Playing = Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;

/// Bots that wait to be asked. This crate only knows their names.
pub struct Bots {
    /// What a person can choose. The first one plays against whoever enters an empty room.
    pub names: Vec<String>,
    /// Lets a bot join a room as a client, for as many games as it can. Dropping the work must
    /// disconnect the bot.
    pub play: Box<dyn Fn(Seat) -> Playing + Send + Sync>,
}

impl fmt::Debug for Bots {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Bots").field(&self.names).finish()
    }
}

/// Where a bot should play.
#[derive(Debug)]
pub struct Seat {
    /// One of [`Bots::names`].
    pub bot: String,
    /// The address of this server.
    pub url: String,
    /// The room to join.
    pub room: String,
    /// The user ID that the seat is kept for.
    pub user: String,
}

/// A bot that a person seated. Dropping it stops the bot.
pub struct Seated {
    pub room: String,
    /// The connection, once the bot has loaded.
    pub client: Option<ClientId>,
    pub task: AbortHandle,
}

impl Drop for Seated {
    fn drop(&mut self) {
        self.task.abort();
    }
}
