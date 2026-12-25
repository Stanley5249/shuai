//! Replays a complete Socket.IO run before reporting results for the first client.
mod ladder;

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
    pool: Option<String>,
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

fn interval(pair_wins: &[u32]) -> (u32, u32) {
    let mut rng = fastrand::Rng::with_seed(0);
    let count = u32::try_from(pair_wins.len()).expect("pair count fits the seed range");
    let mut totals: Vec<u32> = (0..10_000)
        .map(|_| {
            (0..pair_wins.len())
                .map(|_| pair_wins[rng.u32(..count) as usize])
                .sum()
        })
        .collect();
    totals.sort_unstable();
    (totals[249], totals[9749])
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
    let sample = if let Some(hash) = &run.pool {
        let expected = ladder::sample(&fs::read(folder.join("pool.json"))?, run.seed, run.pairs)?;
        let actual: ladder::Sample =
            serde_json::from_slice(&fs::read(folder.join("sample.json"))?)?;
        if actual != expected || hash != &expected.sha256 {
            return Err("ladder pool or sample differs from schedule".into());
        }
        println!("Ladder pool SHA-256: {hash}");
        Some(expected)
    } else {
        println!("Generated maps (development only)");
        None
    };
    let mut pair_wins = vec![0; run.pairs];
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
        let expected = match &sample {
            Some(sample) => sample.maps[i / 2].text.parse()?,
            None => random_map(&[1, 2], seed.into()),
        };
        if replay.id != id
            || record.seat != i % 2
            || record.seed != seed
            || replay.setup != expected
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
                    pair_wins[i / 2] += 1;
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
    if run.pairs >= 100 {
        let (lo, hi) = interval(&pair_wins);
        println!(
            "Paired bootstrap 95% win interval: {:.1}% to {:.1}%",
            100.0 * f64::from(lo) / games,
            100.0 * f64::from(hi) / games
        );
    }
    Ok(())
}

#[test]
fn bootstrap_keeps_both_seats_together() {
    assert_eq!(interval(&[1; 100]), (100, 100));
}
