//! The replay files of one folder, with those of the official server behind it.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::Serialize;
use serde_json::{Value, json};
use shuai_sim::prelude::{Replay, Updates};

const OFFICIAL: &str = "https://generalsio-replays-na.s3.amazonaws.com";
const EXTENSION: &str = "gior";
const LISTED: usize = 100;

/// What the page shows of a replay before it opens.
#[derive(Debug, Serialize)]
pub struct Entry {
    id: String,
    usernames: Vec<String>,
    /// Who won, as places in `usernames`. Nobody has won a game that stopped early.
    winners: Vec<usize>,
    /// The turn on which the recording ends.
    turns: u32,
    /// Milliseconds since 1970.
    saved: u128,
}

pub fn save(folder: &Path, replay: &Replay) -> io::Result<()> {
    std::fs::create_dir_all(folder)?;
    std::fs::write(
        folder.join(&replay.id).with_extension(EXTENSION),
        replay.encode(),
    )
}

/// Tells whether an ID cannot name another path. All servers use IDs of these characters.
fn is_safe(id: &str) -> bool {
    let is_safe = |byte: u8| byte.is_ascii_alphanumeric() || b"_-".contains(&byte);
    !id.is_empty() && id.bytes().all(is_safe)
}

fn thoughts_path(folder: &Path, id: &str) -> PathBuf {
    folder.join(id).with_extension("thoughts.jsonl")
}

/// Writes what a bot thinks at one turn as a line of the record of its game.
pub fn thoughts_line(player: i64, thoughts: &Value) -> String {
    let mut thoughts = thoughts.clone();
    // Most tiles get far less than what the page draws.
    let general = thoughts.get_mut("general").and_then(Value::as_array_mut);
    for chance in general.into_iter().flatten() {
        let number = chance.as_f64().unwrap_or(0.0);
        *chance = json!((number * 1000.0).round() / 1000.0);
    }
    format!("{}\n", json!([player, thoughts]))
}

/// Adds what a bot thinks at one turn to the record of its game, which the page shows with the
/// replay `id`.
///
/// # Errors
/// Returns an error if the ID is not valid or the file cannot be written.
pub fn keep_thoughts(folder: &Path, id: &str, player: i64, thoughts: &Value) -> io::Result<()> {
    if !is_safe(id) {
        return Err(io::Error::other("the server sent an invalid replay ID"));
    }
    append_thoughts(folder, id, &thoughts_line(player, thoughts))
}

pub fn append_thoughts(folder: &Path, id: &str, lines: &str) -> io::Result<()> {
    std::fs::create_dir_all(folder)?;
    let file =
        (std::fs::OpenOptions::new().create(true).append(true)).open(thoughts_path(folder, id));
    // One write keeps the lines of two processes apart.
    file?.write_all(lines.as_bytes())
}

/// Reads what bots thought in a game, as pairs of a player and its thoughts.
pub async fn thoughts(folder: &Path, id: &str) -> Vec<Value> {
    if !is_safe(id) {
        return Vec::new();
    }
    let Ok(text) = tokio::fs::read_to_string(thoughts_path(folder, id)).await else {
        return Vec::new();
    };
    // A bot that was stopped may leave half a line.
    (text.lines())
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

/// Lists the newest replays, without files that cannot be played.
pub fn list(folder: &Path) -> Vec<Entry> {
    let mut files = Vec::new();
    // The folder appears with the first replay.
    let Ok(all) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    for file in all {
        let Ok(file) = file else { continue };
        let path = file.path();
        if path.extension().is_some_and(|found| found == EXTENSION)
            && let Ok(modified) = path.metadata().and_then(|meta| meta.modified())
        {
            files.push((modified, path));
        }
    }
    files.sort_unstable_by(|one, other| other.cmp(one));
    files.truncate(LISTED);
    let entries = files.into_iter().filter_map(|(saved, path)| {
        let replay = Replay::decode(&std::fs::read(&path).ok()?).ok()?;
        let game = replay.finish();
        let winner = game.winning_team();
        let teams = replay.setup.teams.iter().enumerate();
        Some(Entry {
            winners: teams
                .filter(|&(_, team)| Some(*team) == winner)
                .map(|(player, _)| player)
                .collect(),
            id: path.file_stem()?.to_str()?.to_owned(),
            turns: game.turn(),
            usernames: replay.usernames,
            saved: saved.duration_since(UNIX_EPOCH).ok()?.as_millis(),
        })
    });
    entries.collect()
}

/// Reads a local replay, or else one of the official server, which it keeps for the list.
/// Returns `None` for an unknown ID.
pub async fn read(folder: &Path, id: &str) -> Result<Option<Vec<u8>>, reqwest::Error> {
    if !is_safe(id) {
        return Ok(None);
    }
    let path = folder.join(id).with_extension(EXTENSION);
    if let Ok(file) = tokio::fs::read(&path).await {
        return Ok(Some(file));
    }
    let reply = reqwest::get(format!("{OFFICIAL}/{id}.{EXTENSION}")).await?;
    if !reply.status().is_success() {
        return Ok(None);
    }
    let file = reply.bytes().await?.to_vec();
    if let Err(error) = tokio::fs::create_dir_all(folder).await {
        tracing::warn!(%error, id, "could not create replay cache directory");
    } else if let Err(error) = tokio::fs::write(&path, &file).await {
        tracing::warn!(%error, id, "could not keep a replay of the official server");
    }
    Ok(Some(file))
}

/// Plays a replay, or a recorded game of self-play, and returns every turn as a spectator
/// would have seen it.
pub fn play(file: &[u8], thoughts: &[Value]) -> Result<Value, shuai_sim::replay::ReplayError> {
    let is_self_play = file.trim_ascii_start().starts_with(b"{");
    let (replay, end) = if is_self_play {
        Replay::from_self_play(file)?
    } else {
        (Replay::decode(file)?, 0)
    };
    let mut playback = replay.play();
    let mut updates = Updates::default();
    let mut turns = vec![updates.next_revealed(playback.game())];
    while !playback.is_finished()
        || (playback.game().turn() < end && playback.game().winning_team().is_none())
    {
        playback.tick();
        turns.push(updates.next_revealed(playback.game()));
    }
    Ok(json!({
        "id": replay.id,
        "usernames": replay.usernames,
        "colors": replay.colors,
        "teams": replay.setup.teams,
        "updates": turns,
        "thoughts": thoughts,
    }))
}

#[cfg(test)]
mod tests {
    use shuai_sim::prelude::{Game, random_map};

    use super::*;

    #[cfg(unix)]
    #[test]
    fn a_broken_link_does_not_hide_the_other_replays() {
        let dir = tempfile::tempdir().unwrap();
        let setup = random_map(&[1, 2], 3);
        let game = Game::new(&setup).unwrap();
        let names = vec!["a".to_owned(), "b".to_owned()];
        let replay = Replay::record("good".to_owned(), names, setup, &game);
        std::fs::write(dir.path().join("good.gior"), replay.encode()).unwrap();
        std::os::unix::fs::symlink("missing", dir.path().join("gone.gior")).unwrap();
        let ids: Vec<_> = list(dir.path()).into_iter().map(|entry| entry.id).collect();
        assert_eq!(ids, ["good"]);
    }

    #[test]
    fn the_list_says_who_won_and_when() {
        let dir = tempfile::tempdir().unwrap();
        let setup = random_map(&[1, 2], 3);
        let game = Game::new(&setup).unwrap();
        let names = vec!["a".to_owned(), "b".to_owned()];
        let mut replay = Replay::record("open".to_owned(), names, setup, &game);
        save(dir.path(), &replay).unwrap();
        replay.id = "won".to_owned();
        replay.exits = vec![(0, 5)];
        save(dir.path(), &replay).unwrap();
        let mut entries = list(dir.path());
        entries.sort_by(|one, other| one.id.cmp(&other.id));
        let results: Vec<_> = (entries.into_iter())
            .map(|entry| (entry.winners, entry.turns))
            .collect();
        assert_eq!(results, [(vec![], 0), (vec![1], 5)]);
    }

    #[tokio::test]
    async fn thoughts_rejects_path_traversal_ids() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("replays");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(
            dir.path().join("secret.thoughts.jsonl"),
            "[0,{\"win\":0.9}]\n",
        )
        .unwrap();
        assert_eq!(thoughts(&nested, "../secret").await, Vec::<Value>::new());
        assert_eq!(thoughts(&nested, "/etc/passwd").await, Vec::<Value>::new());
    }
}
