//! Plays replay files again, and prints a summary of each or the boards of one.
//!
//! ```text
//! cargo run -p shuai-sim --example replay -- <file.gior>...
//! cargo run -p shuai-sim --example replay -- --boards <file.gior>
//! ```

use std::error::Error;
use std::io::{BufWriter, Write, stdout};

use shuai_sim::prelude::*;

fn main() -> Result<(), Box<dyn Error>> {
    let mut paths: Vec<String> = std::env::args().skip(1).collect();
    let boards = paths.first().is_some_and(|argument| argument == "--boards");
    if boards {
        paths.remove(0);
    }
    let mut output = BufWriter::new(stdout().lock());
    for path in paths {
        match Replay::decode(&std::fs::read(&path)?) {
            Ok(replay) if boards => print_boards(&mut output, &replay)?,
            Ok(replay) => print_summary(&mut output, &replay)?,
            Err(error) => writeln!(output, "{path}: {error}")?,
        }
    }
    Ok(())
}

fn print_summary(output: &mut impl Write, replay: &Replay) -> std::io::Result<()> {
    let mut playback = replay.play();
    while !playback.is_finished() {
        playback.tick();
    }
    let game = playback.game();
    let ranking: Vec<_> = (game.scores().iter())
        .map(|score| replay.usernames[score.player].as_str())
        .collect();
    let same = game.moves() == replay.moves;
    writeln!(
        output,
        "{}: {} turns, {} moves{}, {}",
        replay.id,
        game.turn(),
        game.moves().len(),
        if same { "" } else { " (not as recorded)" },
        ranking.join(" > ")
    )
}

/// Prints one JSON array per turn: the turn, every army, then every terrain code.
fn print_boards(output: &mut impl Write, replay: &Replay) -> std::io::Result<()> {
    let mut playback = replay.play();
    while !playback.is_finished() {
        playback.tick();
        let view = playback.game().view(0, true);
        let terrain: Vec<_> = view.terrain.iter().map(|terrain| terrain.code()).collect();
        writeln!(output, "[{},{:?},{terrain:?}]", view.turn, view.armies)?;
    }
    Ok(())
}
