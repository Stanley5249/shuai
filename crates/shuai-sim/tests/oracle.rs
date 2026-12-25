//! Checks public game records against the ladder history.
use shuai_sim::prelude::Replay;
use std::error::Error;
use std::process::Command;

#[test]
#[ignore = "downloads public replays with curl"]
fn public_replays_match_ladder_history() -> Result<(), Box<dyn Error>> {
    for (id, turns, winner) in [
        ("4vZU9llnT", 293, "Average Joe"),
        ("JNCmkEpnB", 709, "Average Joe"),
        ("yrvF-SSNu", 258, "Average Joe"),
        ("GiQwwDy_c", 1020, "Farewell"),
        ("SqpYdNmiC", 429, "Average Joe"),
        ("0aiuhtuy6", 390, "Average Joe"),
        ("t1dko4qXd", 288, "Average Joe"),
        ("xPeA41AxO", 141, "Average Joe"),
        ("304gzyV1b", 196, "Average Joe"),
    ] {
        let url = format!("https://generalsio-replays-na.s3.amazonaws.com/{id}.gior");
        let output = Command::new("curl")
            .args(["-fsS", "--max-time", "30", &url])
            .output()?;
        if !output.status.success() {
            return Err(format!(
                "cannot download {id}: {}",
                String::from_utf8_lossy(&output.stderr)
            )
            .into());
        }
        let replay = Replay::decode(&output.stdout)?;
        assert_eq!(replay.id, id);
        let game = replay.finish();
        let seat = replay
            .usernames
            .iter()
            .position(|name| name == winner)
            .ok_or("unknown winner")?;
        assert_eq!(game.winning_team(), Some(replay.setup.teams[seat]), "{id}");
        assert_eq!(game.moves().len(), replay.moves.len(), "{id}");
        for (index, (played, recorded)) in game.moves().iter().zip(&replay.moves).enumerate() {
            assert_eq!(played, recorded, "{id} move {index}");
        }
        // The ladder counts one extra turn in the seven captures in this sample.
        let capture = replay.exits.is_empty();
        assert_eq!(game.turn() + u32::from(capture), turns, "{id}");
        println!("{id}: {} moves, {winner} won", game.moves().len());
    }
    Ok(())
}
