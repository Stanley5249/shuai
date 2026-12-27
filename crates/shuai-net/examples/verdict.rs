//! Compares what the network imagines about its best moves with what the exact rules say.
//!
//! ```text
//! verdict <weights> <games> <seed> <playouts> <horizon> <threads> <output.csv> [options]...
//! ```
//!
//! The tool plays the policy against itself on new maps. Where the policy hesitates, it plays each
//! of its likely moves from the true state for `horizon` ticks, with the same random numbers for
//! the policies on both sides, and asks the critic about the ends. The table holds one row for
//! each move: that chance of winning from two halves of the playouts, what the critic says after
//! the first ticks of each half, what the network imagines after some depths, and the scores of each search,
//! such as `sims=64,scale=0.1,replies=likely`. Only this analysis sees the true state.

use std::error::Error;
use std::fmt::Write;
use std::sync::{Arc, Mutex};

use fastrand::Rng;
use shuai_net::{
    Answer, Foresight, Frame, HORIZONS, INPUTS, LatentConfig, Moves, Network, Observer, PASS,
    RESOURCES, Replies, Shuai, TOKENS, search_latent,
};
use shuai_sim::prelude::*;

const EVERY: u32 = 7;
const MAX_TURNS: u32 = 1200;
const SHARPNESS: f32 = 4.0;
/// The most moves to compare, and the least chance of the second one that is worth a look.
const WIDTH: usize = 4;
const HESITATION: f32 = 0.03;
/// The ticks after which the exact playouts ask the critic, before the horizon.
const LOOKS: [u32; 3] = [1, 5, 15];
/// The ticks after which the table shows what the network imagines.
const DEPTHS: [usize; 4] = [1, 2, 4, 8];

fn parse(options: &str) -> Result<LatentConfig, Box<dyn Error>> {
    let mut config = LatentConfig::default();
    for item in options.split(',') {
        let (key, value) = item.split_once('=').ok_or("options need key=value")?;
        match key {
            "sims" => config.simulations = value.parse()?,
            "width" => config.width = value.parse()?,
            "depth" => config.depth = value.parse()?,
            "scale" => config.scale = value.parse()?,
            "visits" => config.visits = value.parse()?,
            "replies" => {
                config.replies = match value {
                    "unknown" => Replies::Unknown,
                    "likely" => Replies::Likely,
                    "harmful" => Replies::Harmful,
                    _ => return Err("unknown replies".into()),
                }
            }
            _ => return Err(format!("unknown option {key}").into()),
        }
    }
    Ok(config)
}

fn read(observer: &Observer) -> Vec<f32> {
    let mut inputs = vec![0.0; TOKENS * INPUTS];
    observer.encode(&mut inputs);
    inputs
}

fn sigmoid(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
}

/// Draws a move from the policy.
fn draw(network: &Network, observer: &Observer, rng: &mut Rng) -> Option<Attack> {
    let outputs = network.forward(&read(observer));
    let answer = Answer::new(&outputs);
    let actions: Vec<usize> = observer.actions().chain([PASS]).collect();
    let logits: Vec<f32> = actions
        .iter()
        .map(|&one| SHARPNESS * answer.action(one))
        .collect();
    let most = logits.iter().copied().fold(f32::MIN, f32::max);
    let chances: Vec<f32> = logits.iter().map(|one| (one - most).exp()).collect();
    let mut rest = rng.f32() * chances.iter().sum::<f32>();
    let place = chances.iter().position(|chance| {
        rest -= chance;
        rest < 0.0
    });
    observer.frame().attack(actions[place.unwrap_or(0)])
}

/// Returns the chance that player 0 wins after `first`: after each of the [`LOOKS`], and at the
/// horizon or the end of the game. The first number is what player 0 thinks, and the second one is
/// the mean over both players, who see different parts of the map.
fn play_on(
    network: &Network,
    (game, observers): (&Game, &[Observer; 2]),
    first: Option<Attack>,
    horizon: u32,
    seed: u64,
) -> [[f32; 2]; LOOKS.len() + 1] {
    let (mut game, mut observers) = (game.clone(), observers.clone());
    let mut rng = Rng::with_seed(seed);
    let start = game.turn();
    let mut chosen = [first, draw(network, &observers[1], &mut rng)];
    let mut chances = [[0.0; 2]; LOOKS.len() + 1];
    loop {
        for (player, attack) in chosen.into_iter().enumerate() {
            observers[player].moved(attack);
            if let Some(attack) = attack {
                game.push_attack(player, attack, game.turn().into());
            }
        }
        game.tick();
        let passed = game.turn() - start;
        if let Some(team) = game.winning_team() {
            for (at, chance) in chances.iter_mut().enumerate() {
                if LOOKS.get(at).is_none_or(|&look| look >= passed) {
                    *chance = [f32::from(u8::from(team == 1)); 2];
                }
            }
            return chances;
        }
        for (player, observer) in observers.iter_mut().enumerate() {
            observer.update(&game.view(player, false));
        }
        let look = LOOKS.iter().position(|&look| look == passed);
        if look.is_some() || passed >= horizon {
            let [own, other] = [0, 1].map(|player: usize| {
                sigmoid(Answer::new(&network.forward(&read(&observers[player]))).win())
            });
            chances[look.unwrap_or(LOOKS.len())] = [own, f32::midpoint(own, 1.0 - other)];
        }
        if passed >= horizon {
            return chances;
        }
        chosen = [0, 1].map(|player: usize| draw(network, &observers[player], &mut rng));
    }
}

/// Follows the policy in the latent space and writes what the network says at each depth.
fn imagine(
    network: &Network,
    latent: &[f32],
    action: usize,
    turn: u32,
    knows_replies: bool,
    row: &mut String,
) {
    let mut latent = latent.to_vec();
    let mut own = action;
    for depth in 1..=DEPTHS[DEPTHS.len() - 1] {
        let other = knows_replies.then(|| {
            let sights = network.foresights(&latent);
            let sight = Foresight::new(&sights);
            (0..=PASS)
                .max_by(|&a, &b| sight.other_action(a).total_cmp(&sight.other_action(b)))
                .expect("a pass is always there")
        });
        let turn = turn + u32::try_from(depth).expect("depths are small") - 1;
        latent = network.imagine(&latent, &[Moves { own, other, turn }]);
        let outputs = network.answers(&latent);
        let answer = Answer::new(&outputs);
        if DEPTHS.contains(&depth) {
            write!(row, ",{},{}", answer.win(), answer.value()).expect("a string takes all text");
            for horizon in 0..HORIZONS.len() {
                for resource in 0..RESOURCES {
                    write!(row, ",{}", answer.economy(horizon, resource))
                        .expect("a string takes all text");
                }
            }
        }
        own = (0..=PASS)
            .max_by(|&a, &b| answer.action(a).total_cmp(&answer.action(b)))
            .expect("a pass is always there");
    }
}

fn header(options: &[String]) -> String {
    let mut header = String::from("game,turn,action,prior,win,first_half,second_half");
    let mut add = |name: String| write!(header, ",{name}").expect("a string takes all text");
    for look in LOOKS {
        for name in ["real", "both"] {
            add(format!("{name}_{look}_a"));
            add(format!("{name}_{look}_b"));
        }
    }
    for replies in ["unknown", "likely"] {
        for depth in DEPTHS {
            add(format!("win_{replies}_{depth}"));
            add(format!("value_{replies}_{depth}"));
            for number in 0..HORIZONS.len() * RESOURCES {
                add(format!("economy{number}_{replies}_{depth}"));
            }
        }
    }
    for name in options {
        let name = name.replace(',', " ");
        add(format!("score {name}"));
        add(format!("value {name}"));
        add(format!("depth {name}"));
    }
    header.push('\n');
    header
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [
        weights,
        games,
        seed,
        playouts,
        horizon,
        threads,
        output,
        options @ ..,
    ] = arguments.as_slice()
    else {
        return Err(
            "verdict <weights> <games> <seed> <playouts> <horizon> <threads> <csv> [options]..."
                .into(),
        );
    };
    let network = Arc::new(Network::decode(&std::fs::read(weights)?)?);
    let configs = options
        .iter()
        .map(|one| parse(one))
        .collect::<Result<Vec<_>, _>>()?;
    let (games, seed): (u64, u64) = (games.parse()?, seed.parse()?);
    let (playouts, horizon): (u64, u32) = (playouts.parse()?, horizon.parse()?);
    let next = Mutex::new(0..games);
    let table = Mutex::new(header(options));
    std::thread::scope(|scope| {
        for _ in 0..threads.parse().unwrap_or(1) {
            scope.spawn(|| {
                while let Some(game) = { next.lock().expect("no thread fails").next() } {
                    let rows = judge(&network, &configs, game, seed, playouts, horizon);
                    table.lock().expect("no thread fails").push_str(&rows);
                }
            });
        }
    });
    std::fs::write(output, table.into_inner()?)?;
    Ok(())
}

#[expect(clippy::too_many_lines, reason = "one game reads best in order")]
fn judge(
    network: &Arc<Network>,
    configs: &[LatentConfig],
    number: u64,
    seed: u64,
    playouts: u64,
    horizon: u32,
) -> String {
    let mut rows = String::new();
    let mut game = Game::new(&random_map(&[1, 2], seed + number)).expect("maps are valid");
    let frame = Frame::new(game.view(0, false).grid).expect("maps fit");
    let mut bots = [0, 1].map(|_| Shuai::planned(Arc::clone(network)));
    let mut observers = [0, 1].map(|player| {
        Observer::new(&game.view(player, false), frame.clone()).expect("two players")
    });
    let offset = Rng::with_seed(seed ^ number << 20).u32(..EVERY);
    while game.winning_team().is_none() && game.turn() < MAX_TURNS {
        let views = [0, 1].map(|player| game.view(player, false));
        if game.turn() > 0 {
            for (observer, view) in observers.iter_mut().zip(&views) {
                observer.update(view);
            }
        }
        if game.turn() >= 50 && game.turn() % EVERY == offset {
            let latent = network.represent(&read(&observers[0]), 1, 8, 8);
            let outputs = network.answers(&latent);
            let answer = Answer::new(&outputs);
            let mut actions: Vec<(usize, f32)> = (observers[0].actions().chain([PASS]))
                .map(|action| (action, SHARPNESS * answer.action(action)))
                .collect();
            actions.sort_by(|one, other| other.1.total_cmp(&one.1));
            let most = actions[0].1;
            let sum: f32 = actions.iter().map(|one| (one.1 - most).exp()).sum();
            actions.truncate(WIDTH);
            let chance = |logit: f32| (logit - most).exp() / sum;
            if actions.len() > 1 && chance(actions[1].1) > HESITATION {
                let codes: Vec<usize> = actions.iter().map(|one| one.0).collect();
                let found: Vec<_> = (configs.iter())
                    .map(|&config| {
                        let latent = latent.clone();
                        search_latent(
                            network,
                            latent,
                            &outputs,
                            &codes,
                            game.turn(),
                            config,
                            &|| false,
                        )
                    })
                    .collect();
                for &(action, logit) in &actions {
                    let mut halves = [0.0; 2];
                    let mut looks = [[0.0; 4]; LOOKS.len()];
                    #[expect(clippy::cast_precision_loss, reason = "playouts are few")]
                    let count = playouts as f32;
                    for one in 0..playouts {
                        let seed = seed ^ (number << 32) ^ (u64::from(game.turn()) << 12) ^ one;
                        let first = frame.attack(action);
                        let chances = play_on(network, (&game, &observers), first, horizon, seed);
                        halves[usize::from(one % 2 == 1)] += chances[LOOKS.len()][1] / count * 2.0;
                        for (look, chance) in looks.iter_mut().zip(chances) {
                            let half = usize::from(one % 2 == 1);
                            look[half] += chance[0] / count * 2.0;
                            look[2 + half] += chance[1] / count * 2.0;
                        }
                    }
                    let mut row = format!(
                        "{number},{},{action},{},{},{},{}",
                        game.turn(),
                        chance(logit),
                        sigmoid(answer.win()),
                        halves[0],
                        halves[1]
                    );
                    for look in looks {
                        for chance in look {
                            write!(row, ",{chance}").expect("a string takes all text");
                        }
                    }
                    for knows_replies in [false, true] {
                        imagine(
                            network,
                            &latent,
                            action,
                            game.turn(),
                            knows_replies,
                            &mut row,
                        );
                    }
                    for found in &found {
                        let one = (found.actions.iter())
                            .find(|one| one.action == action)
                            .expect("the search gets these actions");
                        write!(row, ",{},{},{}", one.score, one.value, found.mean_depth)
                            .expect("a string takes all text");
                    }
                    rows.push_str(&row);
                    rows.push('\n');
                }
            }
        }
        for player in 0..2 {
            let attack = bots[player].decide(&views[player]);
            observers[player].moved(attack);
            if let Some(attack) = attack {
                game.push_attack(player, attack, game.turn().into());
            }
        }
        game.tick();
    }
    rows
}
