//! Short transactions shared by synchronous trainers and asynchronous clients.

use miette::{IntoDiagnostic, Result, miette};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::path::Path;
use turso::{Connection, params};

use crate::Store;

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "table", rename_all = "snake_case")]
pub enum Record {
    Model {
        sha: String,
        bytes: i64,
    },
    Source {
        sha: String,
        path: String,
        details: String,
    },
    Name {
        name: String,
        sha: String,
    },
    Run {
        folder: String,
        manifest: String,
    },
    Finish {
        folder: String,
        details: String,
    },
    Game {
        folder: String,
        number: i64,
        details: String,
    },
}

fn access<T: Send>(
    root: &Path,
    work: impl AsyncFnOnce(&Connection) -> Result<T> + Send,
) -> Result<T> {
    fs::create_dir_all(root).into_diagnostic()?;
    std::thread::scope(|scope| {
        scope
            .spawn(move || {
                let lock = fs::File::options()
                    .read(true)
                    .create(true)
                    .append(true)
                    .open(root.join(".research.lock"))
                    .into_diagnostic()?;
                lock.lock().into_diagnostic()?;
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .into_diagnostic()?
                    .block_on(async {
                        let store = Store::open_at(root).await?;
                        let c = &store.connection;
                        c.execute("PRAGMA foreign_keys = ON", ())
                            .await
                            .into_diagnostic()?;
                        for sql in include_str!("schema.sql")
                            .split_terminator(';')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            c.execute(sql, ()).await.into_diagnostic()?;
                        }
                        recover(root, c).await?;
                        work(c).await
                    })
            })
            .join()
            .map_err(|_| miette!("storage worker panicked"))?
    })
}

pub(crate) async fn strings(c: &Connection, sql: &str, arg: &str) -> Result<Vec<String>> {
    let mut rows = c.query(sql, [arg]).await.into_diagnostic()?;
    let mut values = Vec::new();
    while let Some(row) = rows.next().await.into_diagnostic()? {
        values.push(row.get::<String>(0).into_diagnostic()?);
    }
    Ok(values)
}

/// Reads a run and its ordered results in a single session.
///
/// # Errors
/// Fails if the database cannot be read.
pub fn read(root: &Path, folder: &str) -> Result<(Option<String>, Vec<String>, Option<String>)> {
    access(root, async |c| {
        Ok((
            strings(c, "SELECT manifest FROM runs WHERE folder=?1", folder)
                .await?
                .pop(),
            strings(
                c,
                "SELECT details FROM games WHERE folder=?1 ORDER BY number",
                folder,
            )
            .await?,
            strings(
                c,
                "SELECT finish FROM runs WHERE folder=?1 AND finish IS NOT NULL",
                folder,
            )
            .await?
            .pop(),
        ))
    })
}

pub(crate) fn lookup(root: &Path, name: &str) -> Result<Vec<String>> {
    access(root, async |c| {
        let exact = strings(c, "SELECT sha FROM names WHERE name=?1", name).await?;
        if exact.is_empty()
            && (12..=64).contains(&name.len())
            && name.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return strings(
                c,
                "SELECT sha FROM models WHERE sha LIKE ?1",
                &format!("{name}%"),
            )
            .await;
        }
        Ok(exact)
    })
}

/// Lists pinned names and digests in name order.
///
/// # Errors
/// Fails if the names cannot be read.
pub fn names(root: &Path) -> Result<Vec<(String, String)>> {
    access(root, async |c| {
        let mut rows = c
            .query("SELECT name,sha FROM names ORDER BY name", ())
            .await
            .into_diagnostic()?;
        let mut result = Vec::new();
        while let Some(row) = rows.next().await.into_diagnostic()? {
            result.push((row.get(0).into_diagnostic()?, row.get(1).into_diagnostic()?));
        }
        Ok(result)
    })
}

/// Reads the original paths and evidence for a single digest.
///
/// # Errors
/// Fails if the sources cannot be read or decoded.
pub fn sources(root: &Path, sha: &str) -> Result<Vec<Value>> {
    access(root, async |c| {
        let mut rows = c
            .query(
                "SELECT path,details FROM sources WHERE sha=?1 ORDER BY path",
                [sha],
            )
            .await
            .into_diagnostic()?;
        let mut result = Vec::new();
        while let Some(row) = rows.next().await.into_diagnostic()? {
            let path: String = row.get(0).into_diagnostic()?;
            let details: String = row.get(1).into_diagnostic()?;
            let details: Value = serde_json::from_str(&details).into_diagnostic()?;
            result.push(serde_json::json!({"sha256":sha,"path":path,"details":details}));
        }
        Ok(result)
    })
}

/// Checks references in the catalog, including parents recorded before the archive existed.
///
/// # Errors
/// Reports missing parents, sources, or orphaned records.
pub fn check_links(root: &Path) -> Result<()> {
    access(root, async |c| {
        for (label, sql) in [
            (
                "model without a source",
                "SELECT sha FROM models EXCEPT SELECT sha FROM sources",
            ),
            (
                "missing model",
                "SELECT sha FROM sources UNION SELECT sha FROM names UNION SELECT sha FROM checkpoints UNION SELECT sha FROM parents UNION SELECT source FROM parents EXCEPT SELECT sha FROM models",
            ),
            (
                "missing run",
                "SELECT folder FROM games UNION SELECT folder FROM attempts EXCEPT SELECT folder FROM runs",
            ),
        ] {
            let mut rows = c.query(sql, ()).await.into_diagnostic()?;
            if let Some(row) = rows.next().await.into_diagnostic()? {
                let value: String = row.get(0).into_diagnostic()?;
                return Err(miette!("{label}: {value}"));
            }
        }
        Ok(())
    })
}

/// Commits a batch or rolls it back on the first conflict.
///
/// # Errors
/// Rejects malformed records, conflicting history and database errors.
pub fn write(root: &Path, records: &[Record]) -> Result<()> {
    access(root, async |c| commit(c, records).await)
}

/// Preserves completed work if the database cannot be opened.
///
/// # Errors
/// Returns conflicts and failures to write either the database or a pending batch.
pub fn record(root: &Path, records: &[Record]) -> Result<()> {
    let opened = std::sync::atomic::AtomicBool::new(false);
    let result = access(root, async |c| {
        opened.store(true, std::sync::atomic::Ordering::Relaxed);
        commit(c, records).await
    });
    if opened.load(std::sync::atomic::Ordering::Relaxed) {
        return result;
    }
    let pending = root.join("pending");
    crate::snapshot::create_private_directory(&pending)?;
    let file = tempfile::NamedTempFile::new_in(&pending).into_diagnostic()?;
    serde_json::to_writer(file.as_file(), records).into_diagnostic()?;
    file.as_file().sync_all().into_diagnostic()?;
    let path = pending.join(format!("{}.batch", crate::snapshot::random(16)?));
    file.persist_noclobber(&path).into_diagnostic()?;
    eprintln!(
        "saved {} for recovery on the next database access: {result:?}",
        path.display()
    );
    Ok(())
}

async fn recover(root: &Path, c: &Connection) -> Result<()> {
    let pending = root.join("pending");
    if !pending.is_dir() {
        return Ok(());
    }
    for item in fs::read_dir(pending).into_diagnostic()? {
        let path = item.into_diagnostic()?.path();
        if path.extension().is_some_and(|e| e == "batch") {
            let records: Vec<Record> =
                serde_json::from_reader(fs::File::open(&path).into_diagnostic()?)
                    .into_diagnostic()?;
            commit(c, &records).await?;
            fs::remove_file(path).into_diagnostic()?;
        }
    }
    Ok(())
}

async fn commit(c: &Connection, records: &[Record]) -> Result<()> {
    c.execute("BEGIN IMMEDIATE", ()).await.into_diagnostic()?;
    for item in records {
        if let Err(e) = insert(c, item).await {
            c.execute("ROLLBACK", ()).await.into_diagnostic()?;
            return Err(e);
        }
    }
    c.execute("COMMIT", ()).await.into_diagnostic()?;
    Ok(())
}

async fn insert(c: &Connection, item: &Record) -> Result<()> {
    match item {
        Record::Model { sha, bytes } => {
            crate::models::object(Path::new(""), sha)?;
            let inserted = c
                .execute(
                    "INSERT INTO models VALUES (?1,?2) ON CONFLICT(sha) DO NOTHING",
                    params![sha.clone(), *bytes],
                )
                .await
                .into_diagnostic()?;
            if inserted == 0
                && strings(
                    c,
                    "SELECT CAST(bytes AS TEXT) FROM models WHERE sha=?1",
                    sha,
                )
                .await?
                .first()
                    != Some(&bytes.to_string())
            {
                return Err(miette!("conflicting size for model {sha}"));
            }
        }
        Record::Name { name, sha } => {
            c.execute(
                "INSERT INTO names VALUES (?1,?2) ON CONFLICT(name) DO NOTHING",
                [name.as_str(), sha],
            )
            .await
            .into_diagnostic()?;
            if strings(c, "SELECT sha FROM names WHERE name=?1", name)
                .await?
                .first()
                != Some(sha)
            {
                return Err(miette!("name already pinned: {name}"));
            }
        }
        Record::Source { sha, path, details } => insert_source(c, sha, path, details).await?,
        Record::Run { folder, manifest } => insert_run(c, folder, manifest).await?,
        Record::Finish { folder, details } => {
            if c.execute(
                "UPDATE runs SET finish=?2 WHERE folder=?1 AND (finish IS NULL OR finish=?2)",
                [folder.as_str(), details],
            )
            .await
            .into_diagnostic()?
                != 1
            {
                return Err(miette!("missing or conflicting finish for {folder}"));
            }
        }
        Record::Game {
            folder,
            number,
            details,
        } => {
            let game: Value = serde_json::from_str(details).into_diagnostic()?;
            let outcome = game["outcome"].as_str().unwrap_or("unknown");
            let count = c
                .execute(
                    "INSERT INTO games VALUES (?1,?2,?3,?4) ON CONFLICT(folder,number) DO NOTHING",
                    params![
                        folder.clone(),
                        *number,
                        outcome.to_string(),
                        details.clone()
                    ],
                )
                .await
                .into_diagnostic()?;
            if count == 0
                && strings(
                    c,
                    &format!("SELECT details FROM games WHERE folder=?1 AND number={number}"),
                    folder,
                )
                .await?
                .first()
                    != Some(details)
            {
                return Err(miette!("game {number} changed in {folder}"));
            }
        }
    }
    Ok(())
}

async fn insert_source(c: &Connection, sha: &str, path: &str, details: &str) -> Result<()> {
    let info: Value = serde_json::from_str(details).into_diagnostic()?;
    let origin = &info["origin"];
    if origin.get("sha256").is_some_and(|s| s != sha) {
        return Err(miette!("wrong model origin for {path}"));
    }
    c.execute(
        "INSERT INTO sources VALUES (?1,?2,?3) ON CONFLICT DO NOTHING",
        [sha, path, details],
    )
    .await
    .into_diagnostic()?;
    if let (Some(id), Some(round)) = (
        origin["run_id"]
            .as_str()
            .or(origin["export_session"].as_str()),
        origin["round"].as_i64().or(origin["step"].as_i64()),
    ) {
        c.execute(
            "INSERT INTO checkpoints VALUES (?1,?2,?3) ON CONFLICT DO NOTHING",
            params![sha.to_owned(), id.to_string(), round],
        )
        .await
        .into_diagnostic()?;
    }
    let parents = origin["parents"]
        .as_array()
        .into_iter()
        .flatten()
        .chain(origin.get("initial_sha256"))
        .filter_map(Value::as_str);
    for (pos, parent) in parents.enumerate() {
        c.execute(
            "INSERT INTO parents VALUES (?1,?2,?3) ON CONFLICT DO NOTHING",
            params![
                sha.to_owned(),
                i64::try_from(pos).into_diagnostic()?,
                parent.to_string()
            ],
        )
        .await
        .into_diagnostic()?;
    }
    Ok(())
}
async fn insert_run(c: &Connection, folder: &str, manifest: &str) -> Result<()> {
    let run: Value = serde_json::from_str(manifest).into_diagnostic()?;
    let id = run["run_id"].as_str().map(str::to_owned);
    let kind = run["kind"]
        .as_str()
        .unwrap_or(if run.get("attempts").is_some() {
            "train"
        } else {
            "legacy"
        });
    let old = strings(c, "SELECT manifest FROM runs WHERE folder=?1", folder)
        .await?
        .pop();
    let mut existing = 0;
    if let Some(previous) = old {
        if previous == manifest {
            return Ok(());
        }
        let prev: Value = serde_json::from_str(&previous).into_diagnostic()?;
        existing = prev["attempts"].as_array().map_or(0, Vec::len);
        if kind != "train"
            || prev["launch"] != run["launch"]
            || prev["config"] != run["config"]
            || (!prev["run_id"].is_null() && prev["run_id"] != run["run_id"])
            || !run["attempts"].as_array().is_some_and(|a| {
                prev["attempts"]
                    .as_array()
                    .is_some_and(|b| a.len() > b.len() && a.starts_with(b))
            })
        {
            return Err(miette!("conflicting run at {folder}"));
        }
    }
    c.execute(
        "INSERT INTO runs(folder,run_id,kind,manifest) VALUES (?1,?2,?3,?4)
         ON CONFLICT(folder) DO UPDATE SET manifest=excluded.manifest,run_id=excluded.run_id",
        params![folder.to_owned(), id, kind.to_string(), manifest.to_owned()],
    )
    .await
    .into_diagnostic()?;
    for (index, attempt) in run["attempts"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .skip(existing)
    {
        let n = attempt["attempt_id"]
            .as_i64()
            .unwrap_or(i64::try_from(index + 1).into_diagnostic()?);
        c.execute(
            "INSERT INTO attempts VALUES (?1,?2,?3,?4)",
            params![
                folder.to_owned(),
                n,
                attempt["flight"].as_str().map(str::to_string),
                attempt.to_string()
            ],
        )
        .await
        .into_diagnostic()?;
    }
    Ok(())
}

/// Exports research records only. Accounts and settings never enter analysis.
///
/// # Errors
/// Fails if any table cannot be read.
pub fn export(root: &Path) -> Result<Vec<Record>> {
    access(root, async |c| {
        let mut records = Vec::new();
        macro_rules! collect {
            ($sql:literal,$kind:ident,$($field:ident:$index:literal),+) => {{
                let mut rows=c.query($sql,()).await.into_diagnostic()?;
                while let Some(row)=rows.next().await.into_diagnostic()?{
                    records.push(Record::$kind{$($field:row.get($index).into_diagnostic()?),+});
                }
            }};
        }
        collect!("SELECT sha,bytes FROM models",Model,sha:0,bytes:1);
        collect!("SELECT sha,path,details FROM sources",Source,sha:0,path:1,details:2);
        collect!("SELECT name,sha FROM names",Name,name:0,sha:1);
        collect!("SELECT folder,manifest FROM runs",Run,folder:0,manifest:1);
        collect!("SELECT folder,number,details FROM games ORDER BY folder,number",Game,folder:0,number:1,details:2);
        collect!("SELECT folder,finish FROM runs WHERE finish IS NOT NULL",Finish,folder:0,details:1);
        Ok(records)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pending_batches_recover_exactly_once() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let run = Record::Run {
            folder: "one".into(),
            manifest: r#"{"kind":"duel"}"#.into(),
        };
        write(root, &[run]).unwrap();
        let pending = root.join("pending");
        fs::create_dir(&pending).unwrap();
        let batch = serde_json::to_vec(&[Record::Game {
            folder: "one".into(),
            number: 0,
            details: "{}".into(),
        }])
        .unwrap();
        for _ in 0..2 {
            fs::write(pending.join("game.batch"), &batch).unwrap();
            assert_eq!(read(root, "one").unwrap().1, ["{}"]);
            assert!(!pending.join("game.batch").exists());
        }
    }

    #[test]
    fn attempts_append_without_rewriting_the_launch() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let manifest = |seed, attempts: Vec<u32>| {
            Record::Run {
            folder:"training".into(),
            manifest:serde_json::json!({
                "config":{},"run_id":"stable","launch":{"seed":seed},
                "attempts":attempts.into_iter().map(|id|serde_json::json!({"attempt_id":id})).collect::<Vec<_>>()
            }).to_string()
        }
        };
        write(root, &[manifest(1, vec![1])]).unwrap();
        assert!(write(root, &[manifest(2, vec![1, 2])]).is_err());
        assert!(write(root, &[manifest(1, vec![1, 1])]).is_err());
        write(root, &[manifest(1, vec![1, 2])]).unwrap();
        let value: Value =
            serde_json::from_str(&read(root, "training").unwrap().0.unwrap()).unwrap();
        assert_eq!(value["attempts"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn research_rollback() {
        let temp = tempfile::tempdir().unwrap();
        let run = || Record::Run {
            folder: "a".into(),
            manifest: r#"{"kind":"arena"}"#.into(),
        };
        let game = |s: &str| Record::Game {
            folder: "a".into(),
            number: 1,
            details: s.into(),
        };
        write(temp.path(), &[run(), game("{}")]).unwrap();
        write(temp.path(), &[run(), game("{}")]).unwrap();
        assert!(
            write(
                temp.path(),
                &[
                    Record::Finish {
                        folder: "a".into(),
                        details: "{}".into()
                    },
                    game(r#"{"x":2}"#)
                ]
            )
            .is_err()
        );
        let (_, games, finish) = read(temp.path(), "a").unwrap();
        assert_eq!(games, ["{}"]);
        assert!(finish.is_none());
        assert_eq!(export(temp.path()).unwrap().len(), 2);
    }
}
