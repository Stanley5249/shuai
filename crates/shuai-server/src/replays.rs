//! The replay files of one folder, with those of the official server behind it.

use std::io;
use std::path::Path;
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
    /// The turn after the last move.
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

/// Lists the newest replays, without files that cannot be played.
pub fn list(folder: &Path) -> io::Result<Vec<Entry>> {
    let mut files = Vec::new();
    // The folder appears with the first replay.
    let Ok(all) = std::fs::read_dir(folder) else {
        return Ok(Vec::new());
    };
    for file in all {
        let path = file?.path();
        if path.extension().is_some_and(|found| found == EXTENSION) {
            files.push((path.metadata()?.modified()?, path));
        }
    }
    files.sort_unstable_by(|one, other| other.cmp(one));
    files.truncate(LISTED);
    let entries = files.into_iter().filter_map(|(saved, path)| {
        let replay = Replay::decode(&std::fs::read(&path).ok()?).ok()?;
        Some(Entry {
            id: path.file_stem()?.to_str()?.to_owned(),
            turns: replay.moves.last().map_or(0, |step| step.turn + 1),
            usernames: replay.usernames,
            saved: saved.duration_since(UNIX_EPOCH).ok()?.as_millis(),
        })
    });
    Ok(entries.collect())
}

/// Reads a local replay, or else one of the official server. Returns `None` for an unknown ID.
pub async fn read(folder: &Path, id: &str) -> Result<Option<Vec<u8>>, reqwest::Error> {
    // Both servers use IDs of these characters, so no ID can name another path.
    let is_safe = |byte: u8| byte.is_ascii_alphanumeric() || b"_-".contains(&byte);
    if id.is_empty() || !id.bytes().all(is_safe) {
        return Ok(None);
    }
    if let Ok(file) = tokio::fs::read(folder.join(id).with_extension(EXTENSION)).await {
        return Ok(Some(file));
    }
    let reply = reqwest::get(format!("{OFFICIAL}/{id}.{EXTENSION}")).await?;
    if !reply.status().is_success() {
        return Ok(None);
    }
    Ok(Some(reply.bytes().await?.to_vec()))
}

/// Plays a replay, or a recorded game of self-play, and returns every turn as a spectator
/// would have seen it.
pub fn play(file: &[u8]) -> Result<Value, shuai_sim::replay::ReplayError> {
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
    }))
}
