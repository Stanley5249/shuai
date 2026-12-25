//! Reports who won the games in a folder of replays.
//!
//! ```text
//! cargo run --release --example results -- replays shuai
//! ```
//!
//! The second argument is the player whose games count. The others are its opponents,
//! whatever their names are.

use std::error::Error;
use std::fs;

use shuai_sim::prelude::*;

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [folder, name] = arguments.as_slice() else {
        return Err("name a folder and a player".into());
    };
    let (mut won, mut lost, mut open) = (0, 0, 0);
    let mut paths: Vec<_> = (fs::read_dir(folder)?)
        .map(|entry| Ok(entry?.path()))
        .collect::<Result<_, std::io::Error>>()?;
    paths.sort();
    for path in paths {
        if path.extension().is_none_or(|extension| extension != "gior") {
            continue;
        }
        let replay = Replay::decode(&fs::read(&path)?)?;
        let Some(player) = replay.usernames.iter().position(|other| other == name) else {
            continue;
        };
        if replay.usernames.len() != 2 {
            continue;
        }
        let game = replay.finish();
        let result = match game.winning_team() {
            Some(team) if team == replay.setup.teams[player] => {
                won += 1;
                "won"
            }
            Some(_) => {
                lost += 1;
                "lost"
            }
            None => {
                open += 1;
                "open"
            }
        };
        println!("{} {result} after {} turns", replay.id, game.turn());
    }
    println!("{name}: {won} won, {lost} lost, {open} open");
    Ok(())
}
