//! Connects bots to a room.

use std::num::NonZeroU32;
use std::path::PathBuf;
use std::str::FromStr;

use miette::{IntoDiagnostic, Result, miette};
use serde_json::Value;
use shuai::prelude::*;
use shuai_client::prelude::GameStart;
use shuai_store::{Setting, Store};
use sioc::prelude::*;
use tokio::runtime::Handle;
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::DEFAULT_PORT;
use crate::bot::Player;
use crate::device::Compute;
use crate::runs::{self, Game, Kind, Outcome, Run, Schedule};
use crate::spec::Spec;

pub const GENERALS: &str = "https://ws.generals.io";

/// The room of `play` and `join` here, unless the settings name another. The page also offers it.
pub const DEFAULT_ROOM: &str = "shuai";

/// Which server a bot joins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum At {
    /// The server of this program, which also shows what bots think.
    Local(Url),
    /// Custom rooms of the official server.
    Generals,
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
            text if text.starts_with("http") => Self::Other(url(text)?),
            _ => return Err("use local, generals or a URL".to_owned()),
        })
    }
}

/// How a bot enters its matches.
pub struct Entry {
    at: At,
    mode: QueueMode,
    matches: Option<NonZeroU32>,
    /// The account. Bots without one get a random ID.
    user_id: Option<String>,
}

impl Entry {
    pub fn new(
        at: At,
        room: Option<String>,
        matches: Option<NonZeroU32>,
        user_id: Option<String>,
    ) -> Self {
        let mode = match (&at, room) {
            (_, Some(room)) => QueueMode::FixedPrivate(room),
            (At::Generals, None) => QueueMode::RandomPrivate,
            (At::Local(_) | At::Other(_), None) => QueueMode::FixedPrivate(DEFAULT_ROOM.to_owned()),
        };
        Self {
            at,
            mode,
            matches,
            user_id,
        }
    }

    /// Queues for the public 1v1 ladder instead of joining rooms.
    pub fn on_ladder(self) -> Result<Self> {
        if self.at != At::Generals {
            return Err(miette!(
                "only generals.io has a ladder, so add `--at generals`"
            ));
        }
        Ok(Self {
            mode: QueueMode::Ladder,
            ..self
        })
    }

    fn endpoint(&self) -> Url {
        match &self.at {
            At::Local(url) | At::Other(url) => url.clone(),
            At::Generals => Url::parse(GENERALS).expect("the address is valid"),
        }
    }
}

/// Finds the account to play with. Only generals.io needs a registered one.
pub async fn user_id(at: &At, account: Option<&str>) -> Result<Option<String>> {
    let given = std::env::var("GENERALS_IO_USER_ID").ok();
    match (at, account) {
        (At::Generals, None) if given.is_some() => Ok(given),
        (At::Generals, _) => {
            let store = Store::open().await?;
            let default = store.setting(Setting::Account).await?;
            let name = account.map(str::to_owned).or(default).ok_or_else(|| {
                miette!("choose an account with `--account` or `shuai config account <name>`")
            })?;
            store.user_id(&name).await.map(Some)
        }
        (_, Some(_)) => Err(miette!("only generals.io has accounts")),
        (At::Local(_), None) => Ok(None),
        (At::Other(_), None) => Ok(given),
    }
}

/// What a bot thinks, which only the local server understands.
#[derive(EventType, SerializePayload)]
struct BotThoughts {
    thoughts: Value,
}

/// Keeps what a bot thinks beside the replay of a game that the page can show.
struct Journal {
    folder: PathBuf,
    replay: String,
    player: i64,
}

impl Journal {
    /// Returns `None` for a game that has no replay for the page.
    fn of(at: &At, start: &GameStart) -> Result<Option<Self>> {
        let Some(replay) = &start.replay_id else {
            return Ok(None);
        };
        if matches!(at, At::Other(_)) {
            return Ok(None);
        }
        Ok(Some(Self {
            folder: runs::replays()?,
            replay: replay.clone(),
            player: start.player_index.into(),
        }))
    }

    fn write(&self, thoughts: &Value) {
        let Self {
            folder,
            replay,
            player,
        } = self;
        if let Err(error) = shuai_server::keep_thoughts(folder, replay, *player, thoughts) {
            // The game matters more than its record.
            tracing::warn!(%error, "could not keep what the bot thinks");
        }
    }
}

/// Plays with every bot until shutdown, or until all have played their matches. It calls `ready`
/// once the bots are loaded and about to join.
pub async fn run(
    specs: &[Spec],
    entry: &Entry,
    compute: Compute,
    shutdown: &CancellationToken,
    ready: impl FnOnce(),
) -> Result<()> {
    // The device can take seconds to load, which would block the server of `play`.
    let mut owned = specs.to_vec();
    let record = matches!(entry.at, At::Generals);
    let players = tokio::task::spawn_blocking(move || {
        if record {
            for spec in &mut owned {
                spec.freeze()?;
            }
        }
        let games = owned.len();
        Player::load(&owned, compute, games, true)
    });
    let players = players.await.into_diagnostic()??;
    let frozen: Vec<_> = players.iter().map(|p| p.spec.clone()).collect();
    let run = record
        .then(|| {
            let names: Vec<_> = players.iter().map(|it| it.spec.username()).collect();
            Run::create(
                Kind::Play,
                &format!("play-{}", names.join("-")),
                specs.iter().map(ToString::to_string).collect(),
                runs::inputs(&frozen, compute.device)?,
                Schedule {
                    device: Some(compute.device.name().to_owned()),
                    ..Schedule::default()
                },
            )
        })
        .transpose()?;
    println!("Joining {}", entry.endpoint());
    ready();
    let sessions = players
        .iter()
        .map(|player| connect(player, entry, run.as_ref(), shutdown));
    futures_util::future::try_join_all(sessions).await?;
    Ok(())
}

async fn connect(
    player: &Player,
    entry: &Entry,
    run: Option<&Run>,
    shutdown: &CancellationToken,
) -> Result<()> {
    let is_local = matches!(entry.at, At::Local(_));
    let guest = || format!("{:032x}", fastrand::u128(..));
    let user_id = entry.user_id.clone().unwrap_or_else(guest);
    let mut session = Session::connect(entry.endpoint(), user_id, shutdown.clone())?
        .with_queue_mode(entry.mode.clone());
    if !matches!(entry.at, At::Generals) {
        session = session.with_username(player.spec.username());
    }
    if let Some(matches) = entry.matches {
        session = session.with_match_limit(matches);
    }
    session
        .run(async |context: MatchContext<'_>| {
            let sender = is_local.then(|| context.tx.clone());
            let runtime = Handle::current();
            let journal = Journal::of(&entry.at, &context.start)?;
            let bot = player.start(move |turn, mut thoughts| {
                thoughts["turn"] = turn.into();
                if let Some(journal) = &journal {
                    journal.write(&thoughts);
                }
                // Bots decide on a thread that may block.
                if let Some(sender) = &sender
                    && let Err(error) = runtime.block_on(sender.emit(BotThoughts { thoughts }))
                {
                    tracing::debug!(%error, "could not show what the bot thinks");
                }
            })?;
            let start = &context.start;
            let me = usize::try_from(start.player_index).ok();
            let opponent = (start.usernames.iter().enumerate())
                .find(|(player, _)| Some(*player) != me)
                .and_then(|(_, name)| name.clone());
            let mut game = Game {
                opponent: opponent.unwrap_or_else(|| "Anonymous".to_owned()),
                seed: None,
                seat: me,
                outcome: Outcome::Invalid,
                turns: None,
                replay: start.replay_id.clone(),
                error: None,
            };
            let ending = play_whole_match(context, bot).await;
            match &ending {
                Ok(Some(ending)) => {
                    game.turns = Some(ending.turn);
                    game.outcome = if ending.won {
                        Outcome::Win
                    } else {
                        Outcome::Loss
                    };
                }
                Ok(None) => game.error = Some("stopped before the end".to_owned()),
                Err(error) => game.error = Some(format!("{error:?}")),
            }
            if let Some(run) = run {
                run.add_game(&game)?;
                if let Some(id) = &game.replay {
                    println!("Replay: https://generals.io/replays/{id}");
                    println!("With the thoughts: http://127.0.0.1:{DEFAULT_PORT}/replays/{id}");
                }
            }
            ending.map(|_| ())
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
            Entry::new(at, room.map(str::to_owned), None, None).mode
        };
        let fixed = |room: &str| QueueMode::FixedPrivate(room.to_owned());
        assert_eq!(mode("local", None), fixed(DEFAULT_ROOM));
        assert_eq!(mode("http://127.0.0.1:1", Some("a")), fixed("a"));
        assert_eq!(mode("generals", Some("a")), fixed("a"));
        assert_eq!(mode("generals", None), QueueMode::RandomPrivate);
        "production".parse::<At>().unwrap_err();
    }

    #[test]
    fn only_generals_has_a_ladder() {
        let ladder = |at: &str| Entry::new(at.parse().unwrap(), None, None, None).on_ladder();
        assert_eq!(ladder("generals").unwrap().mode, QueueMode::Ladder);
        assert!(ladder("local").is_err());
    }
}
