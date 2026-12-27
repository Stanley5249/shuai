//! Shows how land, army and cities grew in the games of a duel.
//!
//! ```text
//! cargo run --release --example curves -- <duel folder>...
//! ```
//!
//! Each row averages the running games of one outcome at one turn, for the first bot of the
//! duel and its opponent.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::Path;

use shuai_sim::prelude::*;

#[derive(Default)]
struct Row {
    games: u32,
    /// Land, army and cities of both sides.
    sums: [[f64; 2]; 3],
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut rows: BTreeMap<(String, u32), Row> = BTreeMap::new();
    for folder in std::env::args().skip(1) {
        for line in fs::read_to_string(Path::new(&folder).join("games.jsonl"))?.lines() {
            let game: serde_json::Value = serde_json::from_str(line)?;
            let (Some(replay), Some(seat), Some(outcome)) = (
                game["replay"].as_str(),
                game["seat"].as_u64(),
                game["outcome"].as_str(),
            ) else {
                continue;
            };
            let file = Path::new(&folder).join(format!("{replay}.gior"));
            add(
                &Replay::decode(&fs::read(file)?)?,
                usize::try_from(seat)?,
                outcome,
                &mut rows,
            );
        }
    }
    println!("outcome turn games | land      | army        | cities");
    for ((outcome, turn), Row { games, sums }) in rows {
        let [land, army, cities] = sums.map(|pair| pair.map(|sum| sum / f64::from(games)));
        println!(
            "{outcome:7} {turn:4} {games:5} | {:4.0} {:4.0} | {:5.0} {:5.0} | {:4.1} {:4.1}",
            land[0], land[1], army[0], army[1], cities[0], cities[1]
        );
    }
    Ok(())
}

fn add(replay: &Replay, seat: usize, outcome: &str, rows: &mut BTreeMap<(String, u32), Row>) {
    let mut playback = replay.play();
    while !playback.is_finished() {
        playback.tick();
        let game = playback.game();
        if !game.turn().is_multiple_of(50) || game.winning_team().is_some() {
            continue;
        }
        let row = rows.entry((outcome.to_owned(), game.turn())).or_default();
        row.games += 1;
        for score in game.scores() {
            let side = usize::from(score.player != seat);
            row.sums[0][side] += f64::from(score.land);
            #[expect(clippy::cast_precision_loss, reason = "armies are small")]
            let army = score.army as f64;
            row.sums[1][side] += army;
        }
        for city in &replay.setup.cities {
            if let Some(owner) = game.owner(city.tile) {
                row.sums[2][usize::from(owner != seat)] += 1.0;
            }
        }
    }
}
