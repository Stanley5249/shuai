use std::error::Error;

use fastrand::Rng;
use rayon::prelude::*;
use shuai_sim::prelude::*;

use crate::bf16::Bf16;
use crate::device::{BOARD_INPUTS, BOARD_OUTPUTS, BOARDS, Device};
use crate::load;
use crate::loss::logits;
use crate::seat::{Labels, Seat};
use shuai_search::tick_with_moves;

const MOST_TURNS: u32 = 1500;

/// Games that ended for the first side.
#[derive(Debug, Default, Clone, Copy)]
pub struct Tally {
    pub won: usize,
    pub lost: usize,
    pub open: usize,
}

struct Match {
    game: Game,
    /// Which player each side is.
    players: [usize; 2],
    seats: [Seat; 2],
    pending: [Option<Attack>; 2],
}

impl Match {
    /// Plays the turn, notifies observers of actually executed moves, and updates both seats.
    fn finish_turn(&mut self) {
        if self.game.winning_team().is_some() {
            return;
        }
        let chosen = std::mem::take(&mut self.pending);
        let executed = tick_with_moves(&mut self.game, chosen);
        for (seat, &player) in self.seats.iter_mut().zip(&self.players) {
            seat.observer.moved(executed[player]);
            seat.update(&self.game);
        }
    }
}

/// Plays [`BOARDS`] games between two weight sets. Each map is used twice, with swapped sides.
pub fn play_all(
    device: &mut Device,
    sides: [&[f32]; 2],
    schemas: [shuai_net::ObservationSchema; 2],
    seed: u64,
) -> Result<Tally, Box<dyn Error>> {
    let mut matches: Vec<Match> = (0..BOARDS)
        .map(|number| {
            let setup = random_map(&[1, 2], seed + number as u64 / 2);
            let game = Game::new(&setup).expect("generated maps are valid");
            let players = [number % 2, 1 - number % 2];
            let mut rng = Rng::with_seed(number as u64);
            let seats = [
                Seat::new(&game, players[0], &mut rng).with_schema(schemas[0]),
                Seat::new(&game, players[1], &mut rng).with_schema(schemas[1]),
            ];
            Match {
                game,
                players,
                seats,
                pending: [None; 2],
            }
        })
        .collect();
    for _ in 0..MOST_TURNS {
        if matches.iter().all(|one| one.game.winning_team().is_some()) {
            break;
        }
        for (index, weights) in sides.iter().enumerate() {
            device.load(weights)?;
            let seats: Vec<&Seat> = matches.iter().map(|one| &one.seats[index]).collect();
            (seats.par_iter())
                .zip(device.inputs().par_chunks_exact_mut(BOARD_INPUTS))
                .for_each(|(seat, inputs)| seat.encode(inputs));
            let outputs = device.answer()?;
            (matches.par_iter_mut())
                .zip(outputs.par_chunks_exact(BOARD_OUTPUTS))
                .for_each(|(one, outputs)| {
                    if one.game.winning_team().is_none() {
                        let attack = decide(&one.seats[index], outputs);
                        one.pending[one.players[index]] = attack;
                    }
                });
        }
        matches.par_iter_mut().for_each(Match::finish_turn);
    }
    let mut tally = Tally::default();
    for one in &matches {
        match one.game.winning_team() {
            Some(team) if usize::from(team - 1) == one.players[0] => tally.won += 1,
            Some(_) => tally.lost += 1,
            None => tally.open += 1,
        }
    }
    Ok(tally)
}

/// Returns the move that the network likes best.
fn decide(seat: &Seat, outputs: &[Bf16]) -> Option<Attack> {
    let outputs: Vec<f32> = outputs.iter().map(|&number| number.into()).collect();
    let actions = seat.actions();
    let logits = logits(shuai_net::Answer::new(&outputs), &actions);
    let best = (0..actions.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b]))?;
    seat.observer.frame().attack(actions[best].into())
}

/// Compares two saved weight files on the device.
pub fn compare(python: &str, first: &str, second: &str) -> Result<(), Box<dyn Error>> {
    let network = load(first)?;
    let other = load(second)?;
    if other.shape() != network.shape() {
        return Err("the networks have different shapes".into());
    }
    let mut device = Device::start(python, network.shape(), network.weights())?;
    let tally = play_all(
        &mut device,
        [network.weights(), other.weights()],
        [network.schema(), other.schema()],
        1_000_000,
    )?;
    println!(
        "{first} {} - {} {second}, {} open",
        tally.won, tally.lost, tally.open
    );
    Ok(())
}
