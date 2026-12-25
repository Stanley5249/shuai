use std::error::Error;

use fastrand::Rng;
use rayon::prelude::*;
use shuai_sim::prelude::*;

use crate::bf16::Bf16;
use crate::device::{BOARD_INPUTS, BOARD_OUTPUTS, BOARDS, Device};
use crate::load;
use crate::loss::logits;
use crate::seat::Seat;

const MOST_TURNS: u32 = 1500;

/// Games that ended for the first side.
#[derive(Debug, Default, Clone, Copy)]
pub struct Tally {
    pub won: usize,
    pub lost: usize,
    pub open: usize,
}

impl Tally {
    /// The share of won games, where a game without a winner counts half.
    pub fn share(self) -> f64 {
        let games = self.won + self.lost + self.open;
        (self.won as f64 + self.open as f64 / 2.0) / games as f64
    }
}

struct Match {
    game: Game,
    /// Which player each side is.
    players: [usize; 2],
    seats: [Seat; 2],
}

impl Match {
    /// Plays the turn and updates both seats.
    fn finish_turn(&mut self) {
        if self.game.winning_team().is_some() {
            return;
        }
        self.game.tick();
        for seat in &mut self.seats {
            seat.update(&self.game);
        }
    }
}

/// Plays [`BOARDS`] games between two weight sets. Each map is used twice, with swapped sides.
pub fn play_all(
    device: &mut Device,
    sides: [&[f32]; 2],
    seed: u64,
) -> Result<Tally, Box<dyn Error>> {
    let mut matches: Vec<Match> = (0..BOARDS)
        .map(|number| {
            let setup = random_map(&[1, 2], seed + number as u64 / 2);
            let game = Game::new(&setup).expect("generated maps are valid");
            let players = [number % 2, 1 - number % 2];
            let mut rng = Rng::with_seed(number as u64);
            let seats = players.map(|player| Seat::new(&game, player, &mut rng));
            Match {
                game,
                players,
                seats,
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
                    let attack = decide(&one.seats[index], outputs);
                    if one.game.winning_team().is_none() {
                        push(&mut one.game, one.players[index], attack);
                    }
                    one.seats[index].observer.moved(attack);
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

pub fn push(game: &mut Game, player: usize, attack: Option<Attack>) {
    if let Some(attack) = attack {
        let index = i64::from(game.turn());
        game.push_attack(player, attack, index);
    }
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
    let tally = play_all(&mut device, [network.weights(), other.weights()], 1_000_000)?;
    println!(
        "{first} {} - {} {second}, {} open",
        tally.won, tally.lost, tally.open
    );
    Ok(())
}
