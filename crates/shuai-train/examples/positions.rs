//! Encodes fixed self-play views from the spatial symmetry sample, one JSON row per view.

use std::error::Error;
use std::io::{self, Write};

use serde_json::json;
use shuai_net::{Answer, Frame, INPUTS, Observer, TOKENS};
use shuai_sim::prelude::*;

fn main() -> Result<(), Box<dyn Error>> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lines() {
        let (id, setup, moves): (String, Setup, Vec<[usize; 5]>) = serde_json::from_str(&line?)?;
        let mut game = Game::new(&setup)?;
        let frame = Frame::new(setup.grid).ok_or("invalid board")?;
        if !frame.is_fast_board() || setup.generals.len() != 2 {
            return Err("expected a two-player board up to 24 by 24".into());
        }
        let indices: Vec<_> = (0..setup.grid.size())
            .map(|i| Answer::general_output(frame.slot(i)))
            .collect();
        let mut observers = (0..2)
            .map(|seat| {
                Observer::new(&game.view(seat, false), frame.clone()).ok_or("missing general")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut pending = moves.iter().peekable();
        for tick in 0..=300 {
            if [50, 150, 300].contains(&tick) {
                for (seat, observer) in observers.iter().enumerate() {
                    let mut inputs = vec![0.; TOKENS * INPUTS];
                    observer.encode(&mut inputs);
                    let row = json!({
                        "game": id, "seat":seat, "tick":tick, "inputs":inputs,
                        "indices":indices, "target":setup.generals[1-seat],
                        "known":observer.enemy_home().is_some()
                    });
                    serde_json::to_writer(&mut output, &row)?;
                    writeln!(output)?;
                }
            }
            if tick == 300 {
                break;
            }
            let mut chosen = [None; 2];
            while let Some(&[_, seat, start, end, half]) = pending.next_if(|m| m[0] == tick) {
                if seat > 1
                    || chosen[seat].is_some()
                    || half > 1
                    || start >= setup.grid.size()
                    || end >= setup.grid.size()
                {
                    return Err("invalid recorded order".into());
                }
                let attack = Attack {
                    start,
                    end,
                    half: half == 1,
                };
                game.push_attack(seat, attack, i64::try_from(tick)?);
                chosen[seat] = Some(attack);
            }
            let before = game.moves().len();
            game.tick();
            if game.moves().len() - before != chosen.iter().flatten().count()
                || game.winning_team().is_some()
            {
                return Err(format!("unexpected replay at {id} tick {tick}").into());
            }
            for (seat, observer) in observers.iter_mut().enumerate() {
                observer.moved(chosen[seat]);
                observer.update(&game.view(seat, false));
            }
        }
        if pending.next().is_some() {
            return Err("unexpected move order or tick".into());
        }
    }
    output.flush()?;
    Ok(())
}
