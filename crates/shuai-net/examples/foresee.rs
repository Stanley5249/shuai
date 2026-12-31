//! Measures how well a network with dynamics imagines games that it never saw.
//!
//! Plays paired games on new maps and writes two tables. `drift.csv` follows the real moves in the
//! latent space without another observation, and compares each depth with the real position.
//! `economy.csv` compares the predicted economy with what followed.

#![expect(clippy::cast_precision_loss, reason = "armies and turns fit f32")]

use std::error::Error;
use std::fmt::Write;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use clap::Parser;
use shuai_net::{
    Answer, Foresight, Frame, HORIZONS, INPUTS, Moves, Network, Observer, PASS, RESOURCES, Shuai,
    TOKENS, resources,
};
use shuai_sim::prelude::*;

const DEPTHS: [usize; 9] = [0, 1, 2, 3, 5, 8, 12, 16, 24];
const DEEPEST: usize = 24;
const EVERY: usize = 7;
const MAX_TURNS: u32 = 1200;

/// Measure how well a network with dynamics imagines games that it never saw.
#[derive(Parser)]
struct Args {
    /// The weights to measure.
    weights: PathBuf,
    /// The weights of the opponent.
    opponent: PathBuf,
    /// How many games to play.
    games: u64,
    /// The seed of the first map.
    seed: u64,
    /// The folder for `drift.csv` and `economy.csv`.
    output: PathBuf,
}

/// What was true at a tick, and what player 0 saw.
struct Tick {
    turn: u32,
    latent: Vec<f32>,
    actions: Vec<usize>,
    economy: [f32; RESOURCES],
    /// The scaled army of each slot on the map, negative for the opponent and 0 for nobody.
    board: Vec<(usize, f32)>,
    moves: [usize; 2],
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let network = Arc::new(Network::decode(&fs::read(args.weights)?)?);
    let other = Arc::new(Network::decode(&fs::read(args.opponent)?)?);
    let next = Mutex::new(0..args.games);
    let tables = Mutex::new((
        String::from(
            "game,turn,known,depth,win,seen_win,won,economy,still_economy,army,still_army,\
             changed,changed_right,false_changes,tiles,kl,still_kl,cosine,still_cosine\n",
        ),
        String::from("game,turn,horizon,resource,now0,now1,now2,now3,predicted,actual\n"),
    ));
    let threads = std::thread::available_parallelism()?.get().div_ceil(2);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while let Some(game) = { next.lock().expect("no thread fails").next() } {
                    let (ticks, result) = play([&network, &other], args.seed + game);
                    let (drift, economy) = measure(&network, game, &ticks, result);
                    let mut tables = tables.lock().expect("no thread fails");
                    tables.0.push_str(&drift);
                    tables.1.push_str(&economy);
                }
            });
        }
    });
    let (drift, economy) = tables.into_inner()?;
    fs::create_dir_all(&args.output)?;
    fs::write(args.output.join("drift.csv"), drift)?;
    fs::write(args.output.join("economy.csv"), economy)?;
    Ok(())
}

fn count(game: &Game) -> [f32; RESOURCES] {
    let (mut land, mut army) = ([0; 2], [0; 2]);
    for score in game.scores() {
        land[score.player] = score.land;
        army[score.player] = score.army;
    }
    resources(land, army)
}

/// Returns the ticks after the opening and whether player 0 won, if somebody did.
fn play(networks: [&Arc<Network>; 2], seed: u64) -> (Vec<Tick>, Option<bool>) {
    let mut game = Game::new(&random_map(&[1, 2], seed)).expect("generated maps are valid");
    let mut bots = networks.map(|network| Shuai::planned(network.clone(), network.schema()));
    let frame = Frame::new(game.view(0, false).grid).expect("generated maps fit");
    let mut observer = Observer::new(&game.view(0, false), frame.clone())
        .expect("two players")
        .with_schema(networks[0].schema());
    let mut ticks = Vec::new();
    while game.winning_team().is_none() && game.turn() < MAX_TURNS {
        let views = [0, 1].map(|player| game.view(player, false));
        if game.turn() > 0 {
            observer.update(&views[0]);
        }
        let attacks = [0, 1].map(|player| bots[player].decide(&views[player]));
        let code = |attack: Option<Attack>| attack.map_or(Some(PASS), |one| frame.action(one));
        if game.turn() >= 50 {
            let mut inputs = vec![0.0; TOKENS * INPUTS];
            observer.encode(&mut inputs);
            let whole = game.view(0, true);
            let board = (0..whole.grid.size())
                .map(|tile| {
                    let army = match whole.terrain[tile] {
                        Terrain::Player(owner) => {
                            Foresight::scale_army(whole.armies[tile].max(1), owner == 0)
                        }
                        _ => 0.0,
                    };
                    (frame.slot(tile), army)
                })
                .collect();
            ticks.push(Tick {
                turn: game.turn(),
                latent: networks[0].represent(&inputs, 1),
                actions: (observer.actions().into_iter().map(usize::from))
                    .chain([PASS])
                    .collect(),
                economy: count(&game),
                board,
                moves: attacks.map(|attack| code(attack).unwrap_or(PASS)),
            });
        }
        observer.moved(attacks[0]);
        for (player, attack) in attacks.into_iter().enumerate() {
            if let Some(attack) = attack {
                game.push_attack(player, attack, game.turn().into());
            }
        }
        game.tick();
    }
    (ticks, game.winning_team().map(|team| team == 1))
}

fn policy(network: &Network, latent: &[f32], actions: &[usize]) -> (Vec<f32>, f32) {
    let outputs = network.answers(latent);
    let answer = Answer::new(&outputs);
    let logits: Vec<f32> = actions
        .iter()
        .map(|&one| 4.0 * answer.action(one))
        .collect();
    let most = logits.iter().copied().fold(f32::MIN, f32::max);
    let sum: f32 = logits.iter().map(|one| (one - most).exp()).sum();
    let logs = logits.iter().map(|one| one - most - sum.ln()).collect();
    (logs, 1.0 / (1.0 + (-answer.win()).exp()))
}

fn divergence(real: &[f32], guess: &[f32]) -> f32 {
    real.iter()
        .zip(guess)
        .map(|(real, guess)| real.exp() * (real - guess))
        .sum()
}

fn cosine(one: &[f32], other: &[f32]) -> f32 {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    dot(one, other) / (dot(one, one) * dot(other, other)).sqrt()
}

fn measure(network: &Network, game: u64, ticks: &[Tick], won: Option<bool>) -> (String, String) {
    let (mut drift, mut economy) = (String::new(), String::new());
    let won = won.map_or(-1, i32::from);
    for start in (0..ticks.len()).step_by(EVERY) {
        let first = &ticks[start];
        for known in [true, false] {
            let mut latent = first.latent.clone();
            for depth in 0..=DEEPEST {
                let Some(now) = ticks.get(start + depth) else {
                    break;
                };
                if DEPTHS.contains(&depth) {
                    let sights = network.foresights(&latent);
                    let sight = Foresight::new(&sights);
                    let square = |a: f32, b: f32| (a - b).powi(2);
                    let (mut error, mut still) = (0.0, 0.0);
                    for resource in 0..RESOURCES {
                        error += square(sight.now(resource), now.economy[resource]);
                        still += square(first.economy[resource], now.economy[resource]);
                    }
                    let (mut army, mut still_army) = (0.0, 0.0);
                    let (mut changed, mut right, mut wrong) = (0, 0, 0);
                    for (&(slot, real), &(_, before)) in now.board.iter().zip(&first.board) {
                        army += square(sight.army(slot), real);
                        still_army += square(before, real);
                        let guess = sight.mine(slot) > 0.0;
                        let (is_mine, was_mine) = (real > 0.0, before > 0.0);
                        if is_mine != was_mine {
                            changed += 1;
                            right += u32::from(guess == is_mine);
                        } else if guess != is_mine {
                            wrong += 1;
                        }
                    }
                    let tiles = now.board.len() as f32;
                    let (real, seen_win) = policy(network, &now.latent, &now.actions);
                    let (guess, win) = policy(network, &latent, &now.actions);
                    let (still_guess, _) = policy(network, &first.latent, &now.actions);
                    writeln!(
                        drift,
                        "{game},{},{},{depth},{win},{seen_win},{won},{},{},{},{},{changed},{right},\
                         {wrong},{tiles},{},{},{},{}",
                        first.turn,
                        u8::from(known),
                        error / RESOURCES as f32,
                        still / RESOURCES as f32,
                        army / tiles,
                        still_army / tiles,
                        divergence(&real, &guess),
                        divergence(&real, &still_guess),
                        cosine(&latent, &now.latent),
                        cosine(&first.latent, &now.latent),
                    )
                    .expect("a string takes all text");
                }
                let moves = Moves {
                    own: now.moves[0],
                    other: known.then_some(now.moves[1]),
                    turn: now.turn,
                };
                latent = network.imagine(&latent, &[moves]);
            }
        }
        if won < 0 {
            continue;
        }
        let outputs = network.answers(&first.latent);
        let answer = Answer::new(&outputs);
        for (horizon, length) in HORIZONS.into_iter().enumerate() {
            let keep = 1.0 - 1.0 / length;
            for resource in 0..RESOURCES {
                let (mut weight, mut actual) = (1.0 - keep, 0.0);
                for later in &ticks[start + 1..] {
                    actual += weight * later.economy[resource];
                    weight *= keep;
                }
                // The winner keeps everything after the end.
                let last = &ticks[ticks.len() - 1].economy;
                let pair = resource / 2 * 2;
                let all: f32 = (0..2).map(|side| (5.0 * last[pair + side]).exp_m1()).sum();
                let is_winner = (resource % 2 == 0) == (won == 1);
                let end = if is_winner { all.ln_1p() / 5.0 } else { 0.0 };
                actual += weight / (1.0 - keep) * end;
                let [a, b, c, d] = first.economy;
                writeln!(
                    economy,
                    "{game},{},{length},{resource},{a},{b},{c},{d},{},{actual}",
                    first.turn,
                    first.economy[resource] + answer.economy_change(horizon, resource),
                )
                .expect("a string takes all text");
            }
        }
    }
    (drift, economy)
}
