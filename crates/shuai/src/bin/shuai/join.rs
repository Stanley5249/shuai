//! Connects bots to a room.

use std::num::NonZeroU32;
use std::str::FromStr;

use miette::{IntoDiagnostic, Result, WrapErr, miette};
use serde_json::Value;
use shuai::prelude::*;
use sioc::prelude::*;
use tokio::runtime::Handle;
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::DEFAULT_PORT;
use crate::bot::{Player, Spec};
use crate::device::Device;

/// The room of `shuai play`, which the page also offers first.
pub const DEFAULT_ROOM: &str = "shuai";

/// Which server a bot joins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum At {
    /// The server of this program, which also shows what bots think.
    Local(Url),
    /// Custom rooms of the official server.
    Generals,
    /// The 1v1 queue of the official server for bots.
    Ladder,
    /// Another server that speaks the same protocol, such as the one of a duel.
    Other(Url),
}

impl FromStr for At {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let url = |text: &str| Url::parse(text).map_err(|error| error.to_string());
        Ok(match text {
            "local" => Self::Local(url(&format!("http://127.0.0.1:{DEFAULT_PORT}"))?),
            "generals" => Self::Generals,
            "ladder" => Self::Ladder,
            text if text.starts_with("http") => Self::Other(url(text)?),
            _ => return Err("use local, generals, ladder or a URL".to_owned()),
        })
    }
}

/// How a bot enters its matches.
pub struct Entry {
    at: At,
    mode: QueueMode,
    matches: Option<NonZeroU32>,
}

impl Entry {
    pub fn new(at: At, room: Option<String>, matches: Option<NonZeroU32>) -> Result<Self> {
        let mode = match (&at, room) {
            (At::Ladder, None) => QueueMode::OneVsOne,
            (At::Ladder, Some(_)) => return Err(miette!("the ladder has no rooms")),
            (_, Some(room)) => QueueMode::FixedPrivate(room),
            (At::Generals, None) => QueueMode::RandomPrivate,
            (At::Local(_) | At::Other(_), None) => QueueMode::FixedPrivate(DEFAULT_ROOM.to_owned()),
        };
        Ok(Self { at, mode, matches })
    }

    fn endpoint(&self) -> Url {
        let official = |text| Url::parse(text).expect("the official addresses are valid");
        match &self.at {
            At::Local(url) | At::Other(url) => url.clone(),
            At::Generals => official("https://ws.generals.io"),
            At::Ladder => official("https://botws.generals.io"),
        }
    }

    /// Returns the account to play with. Only the official servers need a registered one.
    fn user_id(&self) -> Result<String> {
        let guest = || format!("{:032x}", fastrand::u128(..));
        let account = std::env::var("GENERALS_IO_USER_ID");
        match self.at {
            At::Local(_) => Ok(guest()),
            At::Other(_) => Ok(account.unwrap_or_else(|_| guest())),
            At::Generals | At::Ladder => (account.into_diagnostic())
                .wrap_err("set GENERALS_IO_USER_ID to the user ID of a bot account"),
        }
    }
}

/// What a bot thinks, which only the local server understands.
#[derive(EventType, SerializePayload)]
struct BotThoughts {
    thoughts: Value,
}

/// Plays with every bot until shutdown, or until all have played their matches.
pub async fn run(
    specs: &[Spec],
    entry: &Entry,
    device: Device,
    shutdown: &CancellationToken,
) -> Result<()> {
    // The device can take seconds to load, which would block the server of `play`.
    let owned = specs.to_vec();
    let players = tokio::task::spawn_blocking(move || Player::load(&owned, device, owned.len()));
    let players = players.await.into_diagnostic()??;
    println!("Joining {}", entry.endpoint());
    let sessions = players
        .iter()
        .map(|player| connect(player, entry, shutdown));
    futures_util::future::try_join_all(sessions).await?;
    Ok(())
}

async fn connect(player: &Player, entry: &Entry, shutdown: &CancellationToken) -> Result<()> {
    let is_local = matches!(entry.at, At::Local(_));
    let mut session = Session::connect(entry.endpoint(), entry.user_id()?, shutdown.clone())?
        .with_queue_mode(entry.mode.clone());
    if !matches!(entry.at, At::Generals | At::Ladder) {
        session = session.with_username(player.spec.username());
    }
    if let Some(matches) = entry.matches {
        session = session.with_match_limit(matches);
    }
    session
        .run(async |context: MatchContext<'_>| {
            let sender = is_local.then(|| context.tx.clone());
            let runtime = Handle::current();
            let bot = player.start(move |thoughts| {
                // Bots decide on a thread that may block.
                if let Some(sender) = &sender
                    && let Err(error) = runtime.block_on(sender.emit(BotThoughts { thoughts }))
                {
                    tracing::debug!(%error, "could not show what the bot thinks");
                }
            })?;
            play_whole_match(context, bot).await
        })
        .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_place_has_its_own_rooms() {
        let mode = |at: &str, room: Option<&str>| {
            let at = at.parse().unwrap();
            Entry::new(at, room.map(str::to_owned), None).map(|entry| entry.mode)
        };
        let fixed = |room: &str| QueueMode::FixedPrivate(room.to_owned());
        assert_eq!(mode("local", None).unwrap(), fixed(DEFAULT_ROOM));
        assert_eq!(mode("http://127.0.0.1:1", Some("a")).unwrap(), fixed("a"));
        assert_eq!(mode("generals", Some("a")).unwrap(), fixed("a"));
        assert_eq!(mode("generals", None).unwrap(), QueueMode::RandomPrivate);
        assert_eq!(mode("ladder", None).unwrap(), QueueMode::OneVsOne);
        mode("ladder", Some("a")).unwrap_err();
        "production".parse::<At>().unwrap_err();
    }
}
