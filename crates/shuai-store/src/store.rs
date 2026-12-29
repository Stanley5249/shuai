//! The database of accounts and settings.

use std::path::{Path, PathBuf};
use std::time::Duration;

use miette::{IntoDiagnostic, Result, WrapErr, miette};
use turso::{Builder, Connection, Database, Value};

use crate::snapshot::{create_private_directory, random, restrict};
use crate::{Account, Contents, Setting, snapshot};

const USER_ID_LENGTH: usize = 19;
/// One process at a time can hold the file, and each holds it for a moment.
const OPEN_ATTEMPTS: u32 = 600;
const OPEN_PAUSE: Duration = Duration::from_millis(50);

const ACCOUNTS: &str = "CREATE TABLE IF NOT EXISTS accounts (
    username TEXT PRIMARY KEY NOT NULL,
    user_id TEXT UNIQUE,
    pending_user_id TEXT UNIQUE,
    CHECK (user_id IS NULL OR pending_user_id IS NULL)
) STRICT";
const SETTINGS: &str = "CREATE TABLE IF NOT EXISTS settings (
    name TEXT PRIMARY KEY NOT NULL,
    value TEXT NOT NULL
) STRICT";
const PUT_ACCOUNT: &str = "INSERT INTO accounts (username, user_id, pending_user_id)
    VALUES (?1, ?2, ?3)
    ON CONFLICT (username) DO UPDATE
    SET user_id = excluded.user_id, pending_user_id = excluded.pending_user_id";
const PUT_SETTING: &str = "INSERT INTO settings (name, value) VALUES (?1, ?2)
    ON CONFLICT (name) DO UPDATE SET value = excluded.value";

/// The open database.
///
/// Only one process at a time can hold it, so drop it before a match starts. Each change writes
/// a JSON snapshot to `backups/` beside it.
pub struct Store {
    pub(crate) connection: Connection,
    backups: PathBuf,
    _database: Database,
}

impl Store {
    /// Opens the store of this user.
    ///
    /// # Errors
    /// Returns an error if the database cannot be opened, for example because another process
    /// keeps it open.
    pub async fn open() -> Result<Self> {
        Self::open_at(&crate::directory()?).await
    }

    /// Opens the store in `directory`, creating it if needed.
    ///
    /// # Errors
    /// Returns an error if the database cannot be opened.
    pub async fn open_at(directory: &Path) -> Result<Self> {
        let backups = directory.join("backups");
        create_private_directory(&backups)?;
        let path = directory.join("shuai.db");
        let text = (path.to_str()).ok_or_else(|| miette!("the path of the store is not UTF-8"))?;
        let mut attempt = 1;
        let (database, connection) = loop {
            match connect(text).await {
                Ok(open) => break open,
                Err(error) if attempt == OPEN_ATTEMPTS => {
                    return Err(error)
                        .into_diagnostic()
                        .wrap_err_with(|| format!("cannot open {}", path.display()));
                }
                Err(_) => tokio::time::sleep(OPEN_PAUSE).await,
            }
            attempt += 1;
        };
        restrict(&path)?;
        restrict(&directory.join("shuai.db-wal"))?;
        Ok(Self {
            connection,
            backups,
            _database: database,
        })
    }

    /// Reads everything. The accounts are in the order in which they were added.
    ///
    /// # Errors
    /// Returns an error if the database cannot be read.
    pub async fn contents(&self) -> Result<Contents> {
        let mut contents = Contents::default();
        for row in self
            .rows("SELECT username, user_id, pending_user_id FROM accounts ORDER BY rowid")
            .await?
        {
            let [Value::Text(username), user_id, pending_user_id] = row else {
                return Err(miette!("a stored username is not text"));
            };
            contents.accounts.push(Account {
                username,
                user_id: optional(user_id)?,
                pending_user_id: optional(pending_user_id)?,
            });
        }
        for row in self
            .rows("SELECT name, value FROM settings ORDER BY name")
            .await?
        {
            let [Value::Text(name), Value::Text(value)] = row else {
                return Err(miette!("a stored setting is not text"));
            };
            let setting: Setting = name.parse().map_err(|error| miette!("{name}: {error}"))?;
            contents.settings.insert(setting, value);
        }
        Ok(contents)
    }

    /// Reads one setting.
    ///
    /// # Errors
    /// Returns an error if the database cannot be read.
    pub async fn setting(&self, setting: Setting) -> Result<Option<String>> {
        Ok(self.contents().await?.settings.remove(&setting))
    }

    /// Returns the user ID of a registered account.
    ///
    /// # Errors
    /// Returns an error if the account is unknown or not registered.
    pub async fn user_id(&self, username: &str) -> Result<String> {
        (self.account(username).await?.user_id)
            .ok_or_else(|| miette!("{username:?} is not registered yet"))
    }

    /// Returns the user IDs of the registered accounts, in the order of
    /// [`contents`](Self::contents).
    ///
    /// # Errors
    /// Returns an error if the database cannot be read.
    pub async fn user_ids(&self) -> Result<Vec<String>> {
        let accounts = self.contents().await?.accounts;
        Ok(accounts.into_iter().filter_map(|it| it.user_id).collect())
    }

    /// Changes a setting. The account must be a registered one.
    ///
    /// # Errors
    /// Returns an error if the value cannot be used or saved.
    pub async fn set(&self, setting: Setting, value: &str) -> Result<()> {
        if setting == Setting::Account {
            self.user_id(value).await?;
        }
        self.change(PUT_SETTING, [setting.name(), value]).await?;
        Ok(())
    }

    /// Saves a name that can be registered later.
    ///
    /// # Errors
    /// Returns an error if the name is empty or already there.
    pub async fn add_account(&self, username: &str) -> Result<()> {
        if username.trim().is_empty() {
            return Err(miette!("account username cannot be empty"));
        }
        let changed = (self.change(
            "INSERT INTO accounts (username) VALUES (?1) ON CONFLICT DO NOTHING",
            [username],
        ))
        .await?;
        if changed == 0 {
            return Err(miette!("{username:?} is already in the store"));
        }
        Ok(())
    }

    /// Returns the ID to register `username` under, and saves a new one if it has none yet.
    /// A later attempt gets the same ID.
    ///
    /// # Errors
    /// Returns an error if the name is unknown or already registered, or if the ID could not be
    /// saved and backed up.
    pub async fn reserve_user_id(&self, username: &str) -> Result<String> {
        let account = self.account(username).await?;
        if account.user_id.is_some() {
            return Err(miette!("{username:?} is already registered"));
        }
        if let Some(pending) = account.pending_user_id {
            self.back_up().await?;
            return Ok(pending);
        }
        let user_id = random(USER_ID_LENGTH)?;
        let changed = (self.change(
            "UPDATE accounts SET pending_user_id = ?2
             WHERE username = ?1 AND user_id IS NULL AND pending_user_id IS NULL",
            [username, user_id.as_str()],
        ))
        .await?;
        if changed == 0 {
            return Err(miette!("failed to reserve an ID for {username:?}"));
        }
        Ok(user_id)
    }

    /// Marks `username` as registered under its reserved ID.
    ///
    /// # Errors
    /// Returns an error, changing nothing, unless `user_id` is the reserved ID.
    pub async fn confirm_registration(&self, username: &str, user_id: &str) -> Result<()> {
        let changed = (self.change(
            "UPDATE accounts SET user_id = pending_user_id, pending_user_id = NULL
             WHERE username = ?1 AND pending_user_id = ?2",
            [username, user_id],
        ))
        .await?;
        if changed == 0 {
            return Err(miette!("{username:?} has no matching reserved ID"));
        }
        Ok(())
    }

    /// Adds what an export knows, as in [`Contents::merge`], and returns the result.
    ///
    /// It takes the store by value, because a failed commit leaves the connection with a
    /// deferred rollback, so the store must not be used again then.
    ///
    /// # Errors
    /// Returns an error, with the store unchanged, if the two disagree about an ID or if two
    /// names share one.
    pub async fn merge(mut self, other: Contents) -> Result<Contents> {
        let merged = self.contents().await?.merge(other)?;
        let transaction = self.connection.transaction().await.into_diagnostic()?;
        let written = async {
            for account in &merged.accounts {
                let id = |id: &Option<String>| id.clone().map_or(Value::Null, Value::Text);
                let row = [
                    Value::Text(account.username.clone()),
                    id(&account.user_id),
                    id(&account.pending_user_id),
                ];
                transaction.execute(PUT_ACCOUNT, row).await?;
            }
            for (setting, value) in &merged.settings {
                let row = [setting.name(), value.as_str()];
                transaction.execute(PUT_SETTING, row).await?;
            }
            Ok::<(), turso::Error>(())
        }
        .await;
        if let Err(error) = written {
            transaction.rollback().await.into_diagnostic()?;
            return Err(error).into_diagnostic();
        }
        transaction.commit().await.into_diagnostic()?;
        self.back_up().await?;
        Ok(merged)
    }

    async fn account(&self, username: &str) -> Result<Account> {
        (self.contents().await?.accounts.into_iter())
            .find(|account| account.username == username)
            .ok_or_else(|| {
                miette!("{username:?} is not in the store. Try `shuai account add` first")
            })
    }

    /// Runs one statement and backs up what it changed. Returns the number of changed rows.
    async fn change<const N: usize>(&self, sql: &str, values: [&str; N]) -> Result<u64>
    where
        [Value; N]: turso::IntoParams,
    {
        let values = values.map(|value| Value::Text(value.to_owned()));
        let changed = (self.connection.execute(sql, values).await).into_diagnostic()?;
        if changed > 0 {
            self.back_up().await?;
        }
        Ok(changed)
    }

    async fn back_up(&self) -> Result<()> {
        snapshot::write(&self.backups, &self.contents().await?)
            .wrap_err("the change is saved, but its snapshot could not be written")?;
        Ok(())
    }

    async fn rows<const N: usize>(&self, sql: &str) -> Result<Vec<[Value; N]>> {
        let mut rows = self.connection.query(sql, ()).await.into_diagnostic()?;
        let mut all = Vec::new();
        while let Some(row) = rows.next().await.into_diagnostic()? {
            let mut values = std::array::from_fn(|_| Value::Null);
            for (index, value) in values.iter_mut().enumerate() {
                *value = row.get_value(index).into_diagnostic()?;
            }
            all.push(values);
        }
        Ok(all)
    }
}

async fn connect(path: &str) -> turso::Result<(Database, Connection)> {
    let database = Builder::new_local(path).build().await?;
    let connection = database.connect()?;
    connection.execute(ACCOUNTS, ()).await?;
    connection.execute(SETTINGS, ()).await?;
    Ok((database, connection))
}

fn optional(value: Value) -> Result<Option<String>> {
    match value {
        Value::Null => Ok(None),
        Value::Text(text) => Ok(Some(text)),
        _ => Err(miette!("a stored ID is not text")),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::{TempDir, tempdir};

    use super::*;

    fn sample() -> Contents {
        let account = |username: &str, user_id: Option<&str>, pending: Option<&str>| Account {
            username: username.to_owned(),
            user_id: user_id.map(str::to_owned),
            pending_user_id: pending.map(str::to_owned),
        };
        Contents {
            accounts: vec![
                account("zebra", Some("id-z"), None),
                account("pending", None, Some("id-p")),
                account("available", None, None),
                account("apple", Some("id-a"), None),
            ],
            settings: [(Setting::Account, "apple".to_owned())].into(),
        }
    }

    fn snapshots(directory: &TempDir) -> Vec<Contents> {
        let mut paths: Vec<_> = (fs::read_dir(directory.path().join("backups")).unwrap())
            .map(|entry| entry.unwrap().path())
            .collect();
        paths.sort();
        (paths.iter())
            .map(|path| Contents::parse(&fs::read_to_string(path).unwrap()).unwrap())
            .collect()
    }

    /// Returns a store with the sample, opened again after it was written.
    async fn filled() -> (TempDir, Store) {
        let directory = tempdir().unwrap();
        let store = Store::open_at(directory.path()).await.unwrap();
        store.merge(sample()).await.unwrap();
        let store = Store::open_at(directory.path()).await.unwrap();
        (directory, store)
    }

    #[tokio::test]
    async fn a_merge_survives_a_reopen_and_changes_nothing_the_second_time() {
        let (directory, store) = filled().await;
        assert_eq!(store.contents().await.unwrap(), sample());
        assert_eq!(snapshots(&directory), [sample()]);
        assert_eq!(store.merge(sample()).await.unwrap(), sample());
    }

    #[tokio::test]
    async fn a_failed_merge_leaves_nothing_behind() {
        let (directory, store) = filled().await;
        let mut shared = sample();
        for name in ["new", "newer"] {
            shared.accounts.push(Account {
                username: name.to_owned(),
                user_id: Some("same".to_owned()),
                pending_user_id: None,
            });
        }
        store.merge(shared).await.unwrap_err();
        let store = Store::open_at(directory.path()).await.unwrap();
        assert_eq!(store.contents().await.unwrap(), sample());
        assert_eq!(snapshots(&directory).len(), 1);
    }

    #[tokio::test]
    async fn a_name_becomes_an_account_under_one_id() {
        let (directory, store) = filled().await;
        store.add_account("later").await.unwrap();
        store.add_account("later").await.unwrap_err();
        store.user_id("later").await.unwrap_err();
        let user_id = store.reserve_user_id("later").await.unwrap();
        assert_eq!(user_id.len(), USER_ID_LENGTH);
        let backup = snapshots(&directory).pop().unwrap().accounts.pop().unwrap();
        assert_eq!(backup.pending_user_id.as_ref(), Some(&user_id));
        drop(store);

        let store = Store::open_at(directory.path()).await.unwrap();
        assert_eq!(store.reserve_user_id("later").await.unwrap(), user_id);
        (store.confirm_registration("later", "wrong").await).unwrap_err();
        store.confirm_registration("later", &user_id).await.unwrap();
        assert_eq!(store.user_id("later").await.unwrap(), user_id);
        store.reserve_user_id("later").await.unwrap_err();
        store.reserve_user_id("nobody").await.unwrap_err();
    }

    #[tokio::test]
    async fn the_default_account_must_be_registered() {
        let (_directory, store) = filled().await;
        store.set(Setting::Account, "available").await.unwrap_err();
        store.set(Setting::Account, "zebra").await.unwrap();
        store.set(Setting::Room, "den").await.unwrap();
        let setting = async |setting| store.setting(setting).await.unwrap();
        assert_eq!(setting(Setting::Account).await.as_deref(), Some("zebra"));
        assert_eq!(setting(Setting::Room).await.as_deref(), Some("den"));
        assert_eq!(setting(Setting::Bot).await, None);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn only_this_user_can_read_the_files() {
        use std::os::unix::fs::PermissionsExt;

        let (directory, _store) = filled().await;
        let mut files = vec![directory.path().join("shuai.db")];
        let backups = fs::read_dir(directory.path().join("backups")).unwrap();
        files.extend(backups.map(|entry| entry.unwrap().path()));
        for file in files {
            assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
        }
    }
}
