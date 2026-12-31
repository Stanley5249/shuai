//! The arguments of `shuai play`.

use std::num::NonZeroU32;
use std::str::FromStr;

use clap::{Args, Subcommand};
use miette::{Result, miette};
use tokio_util::sync::CancellationToken;
use url::Url;

use super::{ComputeArgs, HereArgs};
use crate::host::Here;
use crate::play::{self, Place, Play};
use crate::spec::Spec;

/// Who plays, and which games.
#[derive(Debug, Args)]
pub struct PlayArgs {
    #[command(subcommand)]
    mode: Option<Mode>,
    /// Stop after this many games.
    #[arg(long, global = true)]
    games: Option<NonZeroU32>,
    #[command(flatten)]
    compute: ComputeArgs,
}

/// The modes, with their names at generals.io.
#[derive(Debug, Subcommand)]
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
        here: HereArgs,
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

impl PlayArgs {
    pub async fn run(self, shutdown: &CancellationToken) -> Result<()> {
        let play = Play {
            place: place(self.mode)?,
            games: self.games,
            compute: self.compute.or_setting().await?,
        };
        play::run(play, shutdown).await
    }
}

fn place(mode: Option<Mode>) -> Result<Place> {
    Ok(match mode {
        None => Place::Here {
            here: Here::default(),
            bots: Vec::new(),
            room: None,
        },
        Some(Mode::OneVsOne { bot, account }) => Place::OneVsOne { bot, account },
        Some(Mode::Custom {
            mut bots,
            server: Some(Server::GeneralsIo),
            room,
            account,
            ..
        }) => {
            let bot = bots.pop();
            if !bots.is_empty() {
                return Err(miette!(
                    "an account plays one game at a time, so name one bot"
                ));
            }
            Place::Official { bot, room, account }
        }
        Some(Mode::Custom {
            account: Some(_), ..
        }) => return Err(miette!("only generals.io has accounts")),
        Some(Mode::Custom {
            bots,
            server: Some(Server::Url(url)),
            room,
            ..
        }) => Place::Server { url, bots, room },
        Some(Mode::Custom {
            bots, room, here, ..
        }) => Place::Here {
            here: here.into(),
            bots,
            room,
        },
    })
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use miette::IntoDiagnostic;

    use super::*;

    #[derive(Debug, Parser)]
    struct Cli {
        #[command(flatten)]
        play: PlayArgs,
    }

    fn parse(line: &str) -> Result<Place> {
        let words = ["play"].into_iter().chain(line.split_whitespace());
        place(Cli::try_parse_from(words).into_diagnostic()?.play.mode)
    }

    /// Writes a place as `bots @ server / room (account)`.
    fn summary(place: Place) -> String {
        let (bots, server, room, account) = match place {
            Place::OneVsOne { bot, account } => {
                (Vec::from_iter(bot), "1v1".to_owned(), None, account)
            }
            Place::Official { bot, room, account } => {
                (Vec::from_iter(bot), "generals.io".to_owned(), room, account)
            }
            Place::Server { url, bots, room } => (bots, url.to_string(), room, None),
            Place::Here { here, bots, room } => (bots, format!("here:{}", here.port), room, None),
        };
        let bots: Vec<_> = bots.iter().map(ToString::to_string).collect();
        format!(
            "{} @ {server} / {} ({})",
            bots.join("+"),
            room.as_deref().unwrap_or("-"),
            account.as_deref().unwrap_or("-")
        )
    }

    #[test]
    fn each_command_is_one_request() {
        for (line, request) in [
            ("", " @ here:8080 / - (-)"),
            ("custom", " @ here:8080 / - (-)"),
            ("custom a", "raw:a @ here:8080 / - (-)"),
            ("custom a b --room x", "raw:a+raw:b @ here:8080 / x (-)"),
            ("custom a --port 9 --seed 7", "raw:a @ here:9 / - (-)"),
            (
                "custom a --server generals.io",
                "raw:a @ generals.io / - (-)",
            ),
            (
                "custom a --server https://generals.io --room x --account y",
                "raw:a @ generals.io / x (y)",
            ),
            (
                "custom a --server http://127.0.0.1:9 --room x",
                "raw:a @ http://127.0.0.1:9/ / x (-)",
            ),
            ("1v1", " @ 1v1 / - (-)"),
            ("1v1 a --account y --games 3", "raw:a @ 1v1 / - (y)"),
        ] {
            assert_eq!(summary(parse(line).unwrap()), request, "{line}");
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
            // An account never leaves generals.io, and plays one game at a time.
            "custom a --server http://127.0.0.1:9 --account y",
            "custom a b --server generals.io",
        ] {
            parse(line).unwrap_err();
        }
    }
}
