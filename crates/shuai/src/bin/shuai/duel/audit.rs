//! Replays a complete run before reporting results for the first contender.

use std::collections::HashSet;
use std::error::Error;
use std::fs;
use std::path::Path;

use shuai_sim::ladder;
use shuai_sim::prelude::{Replay, random_map};

use super::{FIRST_SEED, MAX_TURNS};
use crate::runs::{self, Outcome};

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

pub fn run(folder: &Path) -> Result<(), Box<dyn Error>> {
    let (info, mut games, finish) = runs::read(folder)?;
    if finish.inputs_changed {
        return Err("a program or its weights changed during the run".into());
    }
    let schedule = info.schedule;
    let first_seed = u32::try_from(schedule.seed.ok_or("missing seed")?)?;
    let pairs = usize::try_from(schedule.games.ok_or("missing number of games")?)? / 2;
    // Games at the same time finish in any order.
    games.sort_by_key(|game| (game.seed, game.seat));
    if let Some(game) = games.iter().find(|game| game.outcome == Outcome::Invalid) {
        let error = game.error.as_deref().unwrap_or("unknown reason");
        return Err(format!(
            "seed {:?} seat {:?} is invalid: {error}",
            game.seed, game.seat
        )
        .into());
    }
    let mut ids = HashSet::new();
    let (mut wins, mut losses, mut draws) = (0_u32, 0_u32, 0_u32);
    if first_seed < FIRST_SEED || pairs == 0 || pairs.checked_mul(2) != Some(games.len()) {
        return Err("incomplete run".into());
    }
    let sample = if let Some(hash) = &schedule.pool {
        let expected = ladder::sample(&fs::read(folder.join("pool.json"))?, first_seed, pairs)?;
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
    let mut pair_wins = vec![0; pairs];
    for (i, record) in games.into_iter().enumerate() {
        let id = record.replay.ok_or("missing replay")?;
        let turns = record.turns.ok_or("missing turns")?;
        if id.len() != 8 || !id.bytes().all(|b| b.is_ascii_hexdigit()) || !ids.insert(id.clone()) {
            return Err(format!("invalid or repeated replay ID in game {}", i + 1).into());
        }
        let seed = first_seed
            .checked_add(u32::try_from(i / 2)?)
            .ok_or("seed overflow")?;
        let replay = Replay::decode(&fs::read(folder.join(format!("replays/{id}.gior")))?)?;
        let expected = match &sample {
            Some(sample) => sample.maps[i / 2].text.parse()?,
            None => random_map(&[1, 2], seed.into()),
        };
        if replay.id != id
            || record.seat != Some(i % 2)
            || record.seed != Some(seed.into())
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
            None if turns == MAX_TURNS && game.turn() <= turns => {
                draws += 1;
                Outcome::Draw
            }
            Some(seat) if turns <= MAX_TURNS && game.turn() == turns => {
                if Some(seat) == record.seat {
                    wins += 1;
                    pair_wins[i / 2] += 1;
                    Outcome::Win
                } else {
                    losses += 1;
                    Outcome::Loss
                }
            }
            _ => return Err(format!("{id}: wrong end turn").into()),
        };
        if outcome != record.outcome {
            return Err(format!("{id}: result differs").into());
        }
    }
    println!("Wins {wins}, losses {losses}, draws {draws}, map pairs {pairs}");
    let games = f64::from(wins + losses + draws);
    println!(
        "Win rate {:.1}%, non-loss rate {:.1}%",
        100.0 * f64::from(wins) / games,
        100.0 * f64::from(wins + draws) / games
    );
    if pairs >= 100 {
        let (lo, hi) = interval(&pair_wins);
        println!(
            "Paired bootstrap 95% win interval: {:.1}% to {:.1}%",
            100.0 * f64::from(lo) / games,
            100.0 * f64::from(hi) / games
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn bootstrap_keeps_both_seats_together() {
        assert_eq!(super::interval(&[1; 100]), (100, 100));
    }
}
