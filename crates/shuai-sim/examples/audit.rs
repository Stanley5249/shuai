//! Replays a complete Socket.IO run before reporting results for the first client.
use std::collections::HashSet;
use std::error::Error;
use std::fs;
use std::path::PathBuf;

use serde::Deserialize;
use shuai_sim::prelude::{Replay, random_map};

#[derive(Deserialize)]
struct Run {
    seed: u32,
    pairs: usize,
}

#[derive(Deserialize)]
struct Record {
    seed: u32,
    seat: usize,
    replay: String,
    turns: u32,
    winner: Option<usize>,
    outcome: String,
}

fn main() -> Result<(), Box<dyn Error>> {
    let folder = PathBuf::from(std::env::args_os().nth(1).ok_or("pass a run folder")?);
    let run: Run = serde_json::from_slice(&fs::read(folder.join("run.json"))?)?;
    let games = fs::read_to_string(folder.join("games.jsonl"))?;
    let mut ids = HashSet::new();
    let (mut wins, mut losses, mut draws) = (0_u32, 0_u32, 0_u32);
    if run.seed < 1 << 31
        || run.pairs == 0
        || run.pairs.checked_mul(2) != Some(games.lines().count())
    {
        return Err("incomplete run".into());
    }
    for (i, line) in games.lines().enumerate() {
        let record: Record = serde_json::from_str(line)?;
        let id = record.replay;
        if id.len() != 8 || !id.bytes().all(|b| b.is_ascii_hexdigit()) || !ids.insert(id.clone()) {
            return Err(format!("invalid or repeated replay ID on line {}", i + 1).into());
        }
        let seed = run
            .seed
            .checked_add(u32::try_from(i / 2)?)
            .ok_or("seed overflow")?;
        let replay = Replay::decode(&fs::read(folder.join(format!("{id}.gior")))?)?;
        if replay.id != id
            || record.seat != i % 2
            || record.seed != seed
            || replay.setup != random_map(&[1, 2], seed.into())
        {
            return Err(format!("{id}: map or seat differs from schedule").into());
        }
        let game = replay.finish();
        let winner = game.winning_team().map(|team| usize::from(team - 1));
        if game.moves() != replay.moves
            || (0..2).any(|seat| !game.moves().iter().any(|step| step.player == seat))
        {
            return Err(format!("{id}: moves differ or a player never moved").into());
        }
        let outcome = match winner {
            None if record.turns == 2000 && game.turn() <= record.turns => {
                draws += 1;
                "draw"
            }
            Some(seat) if record.turns <= 2000 && game.turn() == record.turns => {
                if seat == record.seat {
                    wins += 1;
                    "win"
                } else {
                    losses += 1;
                    "loss"
                }
            }
            _ => return Err(format!("{id}: wrong end turn").into()),
        };
        if winner != record.winner || outcome != record.outcome {
            return Err(format!("{id}: result differs").into());
        }
    }
    println!(
        "Wins {wins}, losses {losses}, draws {draws}, map pairs {}",
        run.pairs
    );
    let games = f64::from(wins + losses + draws);
    println!(
        "Win rate {:.1}%, non-loss rate {:.1}%",
        100.0 * f64::from(wins) / games,
        100.0 * f64::from(wins + draws) / games
    );
    Ok(())
}
