//! Manages the generals.io accounts of this computer. Nothing here shows a user ID.

use std::io::{IsTerminal, Read};
use std::time::Duration;

use clap::Subcommand;
use miette::{IntoDiagnostic, Result, WrapErr, miette};
use shuai_client::prelude::*;
use shuai_store::{Contents, Setting, Store};
use sioc::prelude::*;
use url::Url;

use crate::play::GENERALS;

const ANSWER_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Subcommand)]
pub enum Command {
    /// List the accounts, and the names that are not registered yet.
    List,
    /// Save a name to register later.
    Add { name: String },
    /// Register a saved name at generals.io. A username is permanent.
    Register { name: String },
    /// Ask generals.io which name it has for each account.
    Check,
    /// Write every account and setting to a file or a pipe, including the user IDs.
    Export,
    /// Add the accounts and the missing settings of an export from standard input.
    Import,
}

pub async fn run(command: Command) -> Result<()> {
    match command {
        Command::List => list().await,
        Command::Add { name } => Store::open().await?.add_account(&name).await,
        Command::Register { name } => register(&name).await,
        Command::Check => check().await,
        Command::Export => {
            if std::io::stdout().is_terminal() {
                return Err(miette!(
                    "the export holds user IDs, so send it to a file or a pipe"
                ));
            }
            let contents = Store::open().await?.contents().await?;
            println!("{}", serde_json::to_string(&contents).into_diagnostic()?);
            Ok(())
        }
        Command::Import => {
            let mut text = String::new();
            std::io::stdin()
                .read_to_string(&mut text)
                .into_diagnostic()?;
            let merged = Store::open().await?.merge(Contents::parse(&text)?).await?;
            println!("The store now has {} names", merged.accounts.len());
            Ok(())
        }
    }
}

async fn list() -> Result<()> {
    let contents = Store::open().await?.contents().await?;
    let default = contents.settings.get(&Setting::Account);
    for account in contents.accounts {
        let mark = if Some(&account.username) == default {
            '*'
        } else {
            ' '
        };
        let state = match (account.user_id, account.pending_user_id) {
            (Some(_), _) => "",
            (None, Some(_)) => " (registration not confirmed)",
            (None, None) => " (not registered)",
        };
        println!("{mark} {}{state}", account.username);
    }
    Ok(())
}

/// Connects to generals.io. The client must live as long as the connection.
fn connect() -> Result<(Client, GeneralsIoSender, SocketReceiver)> {
    let client = ClientBuilder::new(Url::parse(GENERALS).into_diagnostic()?)
        .transport(Transport::WebSocket)
        .reconnection(None)
        .open()
        .into_diagnostic()?;
    let (tx, rx) = client.socket().connect().into_diagnostic()?;
    Ok((client, GeneralsIoSender::new(tx), rx))
}

async fn check() -> Result<()> {
    let accounts = Store::open().await?.contents().await?.accounts;
    let (_client, tx, _rx) = connect()?;
    let mut wrong = 0;
    for account in accounts {
        let Some(user_id) = account.user_id else {
            continue;
        };
        let known = tx.get_username(user_id).await.into_diagnostic()?;
        if known.as_ref() == Some(&account.username) {
            println!("{}: ok", account.username);
        } else {
            println!("{}: generals.io knows it as {known:?}", account.username);
            wrong += 1;
        }
    }
    tx.disconnect();
    if wrong > 0 {
        return Err(miette!("{wrong} accounts differ from generals.io"));
    }
    Ok(())
}

/// Registers a saved name. The ID is saved and backed up before anything remote, and used again
/// by any later attempt, so a lost answer cannot strand the permanent name on a forgotten ID.
async fn register(username: &str) -> Result<()> {
    let store = Store::open().await?;
    let user_id = store.reserve_user_id(username).await?;
    drop(store);
    let (_client, tx, mut rx) = connect()?;
    let existing = tx.get_username(user_id.clone()).await.into_diagnostic()?;
    if existing.is_none() {
        tx.set_username(user_id.clone(), username.to_owned())
            .await
            .into_diagnostic()?;
        // Without an answer, the name below decides.
        if let Ok(answer) = tokio::time::timeout(ANSWER_TIMEOUT, answer(&mut rx)).await {
            answer.wrap_err("generals.io rejected the name")?;
        }
    }
    let confirmed = tx.get_username(user_id.clone()).await.into_diagnostic();
    tx.disconnect();
    let confirmed = confirmed?;
    if confirmed.as_deref() != Some(username) {
        return Err(miette!("generals.io knows the account as {confirmed:?}"));
    }
    Store::open()
        .await?
        .confirm_registration(username, &user_id)
        .await?;
    println!("Registered {username:?}");
    Ok(())
}

/// Waits for the `error_set_username` event, whose empty message means success.
async fn answer(rx: &mut SocketReceiver) -> Result<()> {
    loop {
        match next_message(rx).await {
            GeneralsIoMessage::Event(event)
                if matches!(event.name(), "error_set_username" | "gio_error") =>
            {
                return event.into_result().map(|_| ()).into_diagnostic();
            }
            GeneralsIoMessage::Closed(reason) => return Err(reason).into_diagnostic(),
            _ => {}
        }
    }
}
