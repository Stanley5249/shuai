use std::error::Error;

use fastrand::Rng;
use rayon::prelude::*;
use shuai_net::Network;
use shuai_sim::prelude::*;

use crate::bf16::Bf16;
use crate::device::{BOARD_INPUTS, BOARD_OUTPUTS, BOARDS, Device};
use crate::load;
use crate::loss::logits;
use crate::seat::Seat;

const MOST_TURNS: u32 = 1500;

/// Who plays one side of all games.
pub enum Side<'a> {
    Weights(&'a [f32]),
    /// A bot of the simulator.
    Bot(&'a str),
}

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
    bots: [Option<Box<dyn Bot>>; 2],
}

/// Plays [`BOARDS`] games. Each map is used twice, with swapped sides.
pub fn play_all(
    device: &mut Device,
    sides: [&Side<'_>; 2],
    seed: u64,
) -> Result<Tally, Box<dyn Error>> {
    let roster = Roster::default();
    let mut matches: Vec<Match> = (0..BOARDS)
        .map(|number| {
            let setup = random_map(&[1, 2], seed + number as u64 / 2);
            let game = Game::new(&setup).expect("generated maps are valid");
            let players = [number % 2, 1 - number % 2];
            let mut rng = Rng::with_seed(number as u64);
            let seats = players.map(|player| Seat::new(&game, player, &mut rng));
            let bots = sides.map(|side| match side {
                Side::Bot(name) => roster.create(name),
                Side::Weights(_) => None,
            });
            Match {
                game,
                players,
                seats,
                bots,
            }
        })
        .collect();
    let networks = sides
        .iter()
        .filter(|side| matches!(side, Side::Weights(_)))
        .count();
    for turn in 0..MOST_TURNS {
        if matches.iter().all(|one| one.game.winning_team().is_some()) {
            break;
        }
        for (index, side) in sides.iter().enumerate() {
            let Side::Weights(weights) = side else {
                continue;
            };
            if networks == 2 || turn == 0 {
                device.load(weights)?;
            }
            let seats: Vec<&Seat> = matches.iter().map(|one| &one.seats[index]).collect();
            (seats.par_iter())
                .zip(device.inputs().par_chunks_exact_mut(BOARD_INPUTS))
                .for_each(|(seat, inputs)| seat.encode(inputs));
            let outputs = device.answer()?;
            for (one, outputs) in matches
                .iter_mut()
                .zip(outputs.as_chunks::<BOARD_OUTPUTS>().0)
            {
                let Match {
                    game,
                    players,
                    seats,
                    ..
                } = one;
                let attack = decide(&seats[index], outputs);
                if game.winning_team().is_none() {
                    push(game, players[index], attack);
                }
                seats[index].observer.moved(attack);
            }
        }
        for one in &mut matches {
            let Match {
                game,
                players,
                seats,
                bots,
            } = one;
            if game.winning_team().is_some() {
                continue;
            }
            for (bot, &player) in bots.iter_mut().zip(&*players) {
                if let Some(bot) = bot {
                    let attack = bot.decide(&game.view(player, false));
                    push(game, player, attack);
                }
            }
            game.tick();
            for seat in seats {
                seat.update(game);
            }
        }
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

/// Compares saved weights with others, or with a bot of the simulator.
pub fn compare(python: &str, first: &str, second: &str) -> Result<(), Box<dyn Error>> {
    let network = load(first)?;
    let other: Option<Network> = if Roster::default().create(second).is_some() {
        None
    } else {
        Some(load(second)?)
    };
    let opponent = match &other {
        Some(other) if other.shape() == network.shape() => Side::Weights(other.weights()),
        Some(_) => return Err("the networks have different shapes".into()),
        None => Side::Bot(second),
    };
    let mut device = Device::start(python, network.shape(), network.weights())?;
    let sides = [&Side::Weights(network.weights()), &opponent];
    let tally = play_all(&mut device, sides, 1_000_000)?;
    println!(
        "{first} {} - {} {second}, {} open",
        tally.won, tally.lost, tally.open
    );
    Ok(())
}
