//! Lets bots play, here or at generals.io.

use std::io::ErrorKind;
use std::num::NonZeroU32;
use std::str::FromStr;

use miette::{IntoDiagnostic, Result, miette};
use serde_json::Value;
use shuai::prelude::*;
use shuai_store::{Setting, Store};
use sioc::prelude::*;
use tokio::runtime::Handle;
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::bot::Player;
use crate::device::{Compute, ComputeArgs, Device};
use crate::runs::{self, Game, Kind, Outcome, Run, Schedule};
use crate::spec::Spec;
use crate::{DEFAULT_PORT, ServeArgs, seats};

pub const GENERALS: &str = "https://ws.generals.io";

/// The room of this computer, unless the settings name another. The page also offers it.
const DEFAULT_ROOM: &str = "shuai";

/// Who plays, and which games.
#[derive(Debug, clap::Args)]
pub struct Play {
    #[command(subcommand)]
    mode: Option<Mode>,
    /// Stop after this many games.
    #[arg(long, global = true)]
    games: Option<NonZeroU32>,
    #[command(flatten)]
    compute: ComputeArgs,
}

/// The modes, with their names at generals.io.
#[derive(Debug, clap::Subcommand)]
enum Mode {
    /// Join a custom game, on this computer unless `--server` names another.
    Custom {
        /// One bot, or two that play each other. Without any, the default bot plays.
        #[arg(num_args = 0..=2)]
        bots: Vec<Spec>,
        /// `generals.io`, or the URL of a server that speaks its protocol.
        #[arg(long, conflicts_with_all = ["port", "seed"])]
        server: Option<Server>,
        /// The name in the link of the room. At generals.io it is random by default.
        #[arg(long)]
        room: Option<String>,
        /// The account at generals.io, instead of the default one or the user ID in
        /// `GENERALS_IO_USER_ID`.
        #[arg(long, requires = "server")]
        account: Option<String>,
        #[command(flatten)]
        here: ServeArgs,
    },
    /// Queue for the public 1v1 of generals.io. Get permission for the bot first.
    #[command(name = "1v1")]
    OneVsOne {
        /// Without one, the default bot plays.
        bot: Option<Spec>,
        /// The account, instead of the default one or the user ID in `GENERALS_IO_USER_ID`.
        #[arg(long)]
        account: Option<String>,
    },
}

impl Default for Mode {
    fn default() -> Self {
        Self::Custom {
            bots: Vec::new(),
            server: None,
            room: None,
            account: None,
            here: ServeArgs {
                port: DEFAULT_PORT,
                seed: None,
            },
        }
    }
}

/// A server that this command does not run.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Server {
    GeneralsIo,
    Url(Url),
}

impl FromStr for Server {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        if text == "generals.io" {
            return Ok(Self::GeneralsIo);
        }
        let url = Url::parse(text)
            .ok()
            .filter(|url| matches!(url.scheme(), "http" | "https"))
            .ok_or("use generals.io or a URL")?;
        Ok(match url.host_str() {
            Some("generals.io" | "ws.generals.io") => Self::GeneralsIo,
            _ => Self::Url(url),
        })
    }
}

/// Plays until shutdown, or until every bot has played its games.
pub async fn run(play: Play, shutdown: &CancellationToken) -> Result<()> {
    let official = || Url::parse(GENERALS).expect("the address is valid");
    // Only the public server knows accounts, and its games go into the research records.
    let mut account = None;
    let mut opens_page = false;
    let (mut specs, endpoint, queue, page) = match play.mode.unwrap_or_default() {
        Mode::OneVsOne { bot, account: name } => {
            account = Some(user_id(name).await?);
            (Vec::from_iter(bot), official(), QueueMode::OneVsOne, None)
        }
        Mode::Custom {
            bots,
            server: Some(Server::GeneralsIo),
            room,
            account: name,
            ..
        } => {
            if bots.len() > 1 {
                return Err(miette!(
                    "an account plays one game at a time, so name one bot"
                ));
            }
            account = Some(user_id(name).await?);
            let room = room.unwrap_or_else(random_room_id);
            let site = Url::parse("https://generals.io").expect("the address is valid");
            let page = room_page(site, &room);
            (bots, official(), QueueMode::Custom(room), Some(page))
        }
        Mode::Custom {
            account: Some(_), ..
        } => return Err(miette!("only generals.io has accounts")),
        Mode::Custom {
            bots,
            server,
            room,
            here,
            ..
        } => {
            let default_room = match server {
                Some(_) => None,
                None => setting(Setting::Room).await?,
            };
            let room = (room.or(default_room)).unwrap_or_else(|| DEFAULT_ROOM.to_owned());
            let bots = default_bot(bots).await?;
            let url = if let Some(Server::Url(url)) = server {
                url
            } else {
                let (url, new) = host(&here, bots[0].clone(), play.compute).await?;
                opens_page = new.is_some();
                let is_against_you = bots.len() == 1 && play.games.is_none();
                match new {
                    Some(server) if is_against_you => {
                        return seat_you(server, &room_page(url, &room), shutdown).await;
                    }
                    Some(server) => drop(tokio::spawn(server.run())),
                    None => {}
                }
                url
            };
            let mut page = room_page(url.clone(), &room);
            page.set_query((bots.len() > 1).then_some("watch"));
            (bots, url, QueueMode::Custom(room), Some(page))
        }
    };
    specs = default_bot(specs).await?;
    let is_official = account.is_some();
    let names: Vec<_> = specs.iter().map(ToString::to_string).collect();
    if is_official {
        for spec in &mut specs {
            spec.freeze()?;
        }
    }
    let compute = compute(play.compute).await?;
    println!("Loading the bots");
    let players = load(specs, compute).await?;
    let run = is_official
        .then(|| record(&players, names, compute.device))
        .transpose()?;
    if let Some(page) = page {
        // An earlier page would show a room without the bots.
        show(&page, opens_page);
    }
    let mut known = account.or_else(|| identity_at(&endpoint));
    let sessions = players.iter().map(|player| {
        let guest = || format!("{:032x}", fastrand::u128(..));
        let user_id = known.take().unwrap_or_else(guest);
        let session = Session::connect(endpoint.clone(), user_id, queue.clone(), shutdown.clone());
        let session = session.map(|mut session| {
            // The name of an account is permanent.
            if !is_official {
                session = session.with_username(player.spec.username());
            }
            match play.games {
                Some(games) => session.with_match_limit(games),
                None => session,
            }
        });
        enter(player, session, run.as_ref())
    });
    futures_util::future::try_join_all(sessions).await?;
    Ok(())
}

/// Loads the bots on another thread, because a device can take seconds and block the server.
async fn load(specs: Vec<Spec>, compute: Compute) -> Result<Vec<Player>> {
    let load = move || Player::load(&specs, compute, specs.len(), true);
    tokio::task::spawn_blocking(load).await.into_diagnostic()?
}

fn show(page: &Url, opens_page: bool) {
    println!("Open {page}");
    if opens_page {
        crate::open_page(page.as_str());
    }
}

/// Serves a room where the page seats the bot once you enter, and lets you choose another.
async fn seat_you(
    server: shuai_server::Server,
    page: &Url,
    shutdown: &CancellationToken,
) -> Result<()> {
    show(page, true);
    crate::serve(server, shutdown).await
}

/// Returns the address of a room, whose name may hold any character.
fn room_page(mut site: Url, room: &str) -> Url {
    site.path_segments_mut()
        .expect("a web address has a path")
        .clear()
        .extend(["games", room]);
    site
}

/// Creates the research record of the games at generals.io.
fn record(players: &[Player], names: Vec<String>, device: Device) -> Result<Run> {
    let bots: Vec<_> = players.iter().map(|it| it.spec.username()).collect();
    let specs: Vec<_> = players.iter().map(|it| it.spec.clone()).collect();
    let schedule = Schedule {
        device: Some(device.name().to_owned()),
        ..Schedule::default()
    };
    let name = format!("play-{}", bots.join("-"));
    let inputs = runs::inputs(&specs, device)?;
    Run::create(Kind::Play, &name, names, inputs, schedule)
}

pub async fn setting(setting: Setting) -> Result<Option<String>> {
    Store::open().await?.setting(setting).await
}

/// Returns the bots, or the default one if there are none.
async fn default_bot(bots: Vec<Spec>) -> Result<Vec<Spec>> {
    if !bots.is_empty() {
        return Ok(bots);
    }
    let bot = (setting(Setting::Bot).await?)
        .ok_or_else(|| miette!("name a bot, or choose a default with `shuai config bot <bot>`"))?;
    Ok(vec![bot.parse().map_err(|error| miette!("{error}"))?])
}

/// Fills in the default device.
pub async fn compute(args: ComputeArgs) -> Result<Compute> {
    let device = match args.device {
        Some(device) => device,
        None => (setting(Setting::Device).await?)
            .map_or(Ok(Device::DEFAULT), |name| Device::parse(&name))?,
    };
    Ok(args.or(device))
}

/// Returns the address of the server on this computer, and the server if it did not run yet.
async fn host(
    args: &ServeArgs,
    bot: Spec,
    compute: ComputeArgs,
) -> Result<(Url, Option<shuai_server::Server>)> {
    let bots = seats::offer(Some(bot), compute).await?;
    let (url, server) = match crate::bind(args, bots).await {
        Ok(server) => (server.url().into_diagnostic()?, Some(server)),
        Err(error) if error.kind() == ErrorKind::AddrInUse => {
            let url = format!("http://127.0.0.1:{}", args.port);
            if args.seed.is_some() {
                return Err(miette!(
                    "the server at {url} already chose its maps, so `--seed` needs another `--port`"
                ));
            }
            println!("Using the server that already runs at {url}");
            (url, None)
        }
        Err(error) => return Err(error).into_diagnostic(),
    };
    Ok((url.parse().into_diagnostic()?, server))
}

/// Finds the account to play with at generals.io.
async fn user_id(account: Option<String>) -> Result<String> {
    if account.is_none()
        && let Ok(given) = std::env::var("GENERALS_IO_USER_ID")
    {
        return Ok(given);
    }
    let store = Store::open().await?;
    let name = match account {
        Some(name) => name,
        None => store.setting(Setting::Account).await?.ok_or_else(|| {
            miette!("choose an account with `--account` or `shuai config account <name>`")
        })?,
    };
    store.user_id(&name).await
}

/// Returns the user ID that belongs to a server, as a duel gives it to both players. A user ID
/// works like a password, so no other server may see it.
fn identity_at(endpoint: &Url) -> Option<String> {
    let owner = std::env::var("GENERALS_IO_ENDPOINT").ok()?;
    (Url::parse(&owner).ok()? == *endpoint)
        .then(|| std::env::var("GENERALS_IO_USER_ID").ok())
        .flatten()
}

/// What a bot thinks, for a server that asks for it.
#[derive(EventType, SerializePayload)]
struct BotThoughts {
    thoughts: Value,
}

/// Plays the games of one bot. The ones with a `run` are at generals.io.
pub async fn enter(player: &Player, session: Result<Session>, run: Option<&Run>) -> Result<()> {
    session?
        .run(async |context: MatchContext<'_>| {
            let start = &context.start;
            let me = usize::try_from(start.player_index).ok();
            let sender = start.wants_thoughts.then(|| context.tx.clone());
            // The page can add them to a replay that it gets from generals.io.
            let record = (run.and(start.replay_id.clone()))
                .map(|id| Ok::<_, miette::Report>((runs::replays()?, id, start.player_index)))
                .transpose()?;
            let runtime = Handle::current();
            let bot = player.start(move |turn, mut thoughts| {
                thoughts["turn"] = turn.into();
                if let Some((folder, id, player)) = &record
                    && let Err(error) =
                        shuai_server::keep_thoughts(folder, id, (*player).into(), &thoughts)
                {
                    // The game matters more than its record.
                    tracing::warn!(%error, "could not keep what the bot thinks");
                }
                // Bots decide on a thread that may block.
                if let Some(sender) = &sender
                    && let Err(error) = runtime.block_on(sender.emit(BotThoughts { thoughts }))
                {
                    tracing::debug!(%error, "could not show what the bot thinks");
                }
            })?;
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
    use clap::Parser;

    use super::*;

    #[derive(Debug, Parser)]
    struct Cli {
        #[command(flatten)]
        play: Play,
    }

    fn parse(line: &str) -> Result<Play, clap::Error> {
        Cli::try_parse_from(["play"].into_iter().chain(line.split_whitespace())).map(|cli| cli.play)
    }

    /// Writes a request as `mode bots @ server / room (account)`.
    fn summary(play: &Play) -> String {
        match &play.mode {
            None => "default".to_owned(),
            Some(Mode::OneVsOne { bot, account }) => format!(
                "1v1 {} ({})",
                bot.as_ref().map_or(String::new(), ToString::to_string),
                account.as_deref().unwrap_or("-")
            ),
            Some(Mode::Custom {
                bots,
                server,
                room,
                account,
                here,
            }) => {
                let bots: Vec<_> = bots.iter().map(ToString::to_string).collect();
                let server = match server {
                    None => format!("here:{}", here.port),
                    Some(Server::GeneralsIo) => "generals.io".to_owned(),
                    Some(Server::Url(url)) => url.to_string(),
                };
                let or_none = |text: &Option<String>| text.as_deref().unwrap_or("-").to_owned();
                format!(
                    "custom {} @ {server} / {} ({})",
                    bots.join("+"),
                    or_none(room),
                    or_none(account)
                )
            }
        }
    }

    #[test]
    fn each_command_is_one_request() {
        for (line, request) in [
            ("", "default"),
            ("custom", "custom  @ here:8080 / - (-)"),
            ("custom a", "custom raw:a @ here:8080 / - (-)"),
            (
                "custom a b --room x",
                "custom raw:a+raw:b @ here:8080 / x (-)",
            ),
            (
                "custom a --port 9 --seed 7",
                "custom raw:a @ here:9 / - (-)",
            ),
            (
                "custom a --server generals.io",
                "custom raw:a @ generals.io / - (-)",
            ),
            (
                "custom a --server https://generals.io --room x --account y",
                "custom raw:a @ generals.io / x (y)",
            ),
            (
                "custom a --server http://127.0.0.1:9 --room x",
                "custom raw:a @ http://127.0.0.1:9/ / x (-)",
            ),
            ("1v1", "1v1  (-)"),
            ("1v1 a --account y --games 3", "1v1 raw:a (y)"),
        ] {
            assert_eq!(summary(&parse(line).unwrap()), request, "{line}");
        }
    }

    #[test]
    fn a_request_that_no_server_can_serve_is_refused() {
        for line in [
            "a",
            "ffa a",
            "custom a b c",
            "custom a --account y",
            "custom a --server local",
            "custom a --server generals.io --seed 7",
            "custom a --server http://127.0.0.1:9 --port 8",
            "1v1 a b",
            "1v1 a --room x",
            "1v1 a --server generals.io",
        ] {
            parse(line).unwrap_err();
        }
    }

    #[test]
    fn a_link_leads_to_the_room_of_the_bots() {
        let site = Url::parse("http://127.0.0.1:9/").unwrap();
        let page = room_page(site, "a/b ?c");
        assert_eq!(page.as_str(), "http://127.0.0.1:9/games/a%2Fb%20%3Fc");
    }

    #[tokio::test]
    async fn an_account_never_leaves_generals_io() {
        for line in [
            "custom a --server http://127.0.0.1:9 --account y",
            "custom a b --server generals.io",
        ] {
            let play = parse(line).unwrap();
            run(play, &CancellationToken::new()).await.unwrap_err();
        }
    }
}
