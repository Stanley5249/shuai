//! Searches on the card, for matches between settings and for live games.

mod sample;
mod trial;

use std::collections::BTreeMap;
use std::error::Error;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use fastrand::Rng;
use serde_json::json;
use shuai_net::Network;
use shuai_search::{
    Backend, Branch, Client, Cores, Rollout, SHARPNESS, Searcher, Settings, Side, Style, Team,
    Turn, World, move_chances, requests, tick_with_moves,
};
use shuai_sim::prelude::*;

use crate::bf16::Bf16;
use crate::device::{BOARD_OUTPUTS, HALF, HALVES, Stream};
use crate::positions::{Ending, game_seed};
use crate::ppo::{SPARE_CORES, Start};
use crate::seat::Seat;
use crate::sparse::Place;

const HALF_TABLES: usize = HALF / 2;
/// Slots for observations on the card. Only learning reads them again.
const SLOTS: usize = 64;

pub struct Card {
    stream: Stream,
    team: Team,
    tick: usize,
    /// How long the host had nothing to do but wait for answers.
    waited: Duration,
}

impl Card {
    fn searcher(python: &str, network: &Network) -> Result<Searcher<Self>, Box<dyn Error>> {
        let backend = Self::start(python, network)?;
        Ok(Searcher { backend })
    }

    fn start(python: &str, network: &Network) -> Result<Self, Box<dyn Error>> {
        let cores = Cores::split(SPARE_CORES);
        cores.leave_team();
        let mut stream = Stream::start(
            python,
            network.shape(),
            network.weights(),
            SLOTS,
            None,
            false,
        )?;
        stream.device().init_optimizer(network.weights(), 0.998)?;
        Ok(Self {
            stream,
            team: Team::on(&cores),
            tick: 0,
            waited: Duration::ZERO,
        })
    }

    /// Keeps the weights of an opponent on the card for [`Self::use_rival`].
    fn load_rival(&mut self, own: &Network, rival: &Network) -> Result<(), Box<dyn Error>> {
        if own.shape() != rival.shape() {
            return Err("both networks need the same shape".into());
        }
        // The average of the optimizer has no other use here.
        let device = self.stream.device();
        device.init_optimizer(rival.weights(), 0.998)?;
        device.load(own.weights())
    }

    fn use_rival(&mut self, is_rival: bool) -> Result<(), Box<dyn Error>> {
        let device = self.stream.device();
        if is_rival {
            device.use_average()
        } else {
            device.use_weights()
        }
    }

    fn wait(&mut self) -> Result<(), Box<dyn Error>> {
        let clock = Instant::now();
        self.stream.wait()?;
        self.waited += clock.elapsed();
        Ok(())
    }

    /// Moves the branches of a half and starts to answer their new positions.
    fn show(
        &mut self,
        half: usize,
        branches: &mut [Branch],
        step: impl Fn(&mut Branch, &[Bf16]) + Sync,
    ) -> Result<(), Box<dyn Error>> {
        let (outputs, sheet) = self.stream.turn(half);
        let boards = outputs.as_chunks::<{ 2 * BOARD_OUTPUTS }>().0;
        let mut places: Vec<[Place; 2]> = (self.team).map(
            branches.iter_mut().zip(boards).enumerate(),
            |(table, (branch, outputs))| {
                step(branch, outputs);
                [0, 1].map(|player| sheet.add(2 * table + player, &branch.seats[player].observer))
            },
        );
        // Boards without a branch still need a valid place on their chip.
        for table in branches.len()..HALF_TABLES {
            places.push(
                [0, 1].map(|player| {
                    sheet.add(2 * table + player, &branches[0].seats[player].observer)
                }),
            );
        }
        self.stream
            .play(self.tick % SLOTS, half, places.as_flattened())?;
        self.tick += usize::from(half == HALVES - 1);
        Ok(())
    }
}

impl Backend for Card {
    type Output = Bf16;

    fn team(&mut self) -> &mut Team {
        &mut self.team
    }

    fn room(&self) -> usize {
        HALVES * HALF_TABLES
    }

    fn waited(&self) -> Duration {
        self.waited
    }

    fn answer(&mut self, seats: &[&Seat]) -> Result<Vec<Vec<Bf16>>, Box<dyn Error>> {
        let mut answers = Vec::with_capacity(seats.len());
        for seats in seats.chunks(HALF) {
            let (_, sheet) = self.stream.turn(0);
            // Boards without a seat still need a valid place on their chip.
            let places = self.team.map(0..HALF, |board| {
                sheet.add(board, &seats[board % seats.len()].observer)
            });
            self.stream.play(self.tick % SLOTS, 0, &places)?;
            self.tick += 1;
            self.wait()?;
            let outputs = self.stream.turn(0).0;
            answers.extend(
                (outputs.chunks(BOARD_OUTPUTS))
                    .take(seats.len())
                    .map(<[Bf16]>::to_vec),
            );
        }
        Ok(answers)
    }

    fn play(
        &mut self,
        branches: &mut [Branch],
        depth: usize,
        deadline: Option<Instant>,
        step: impl Fn(&mut Branch, &[Bf16], usize) + Sync,
    ) -> Result<(), Box<dyn Error>> {
        for branches in branches.chunks_mut(HALVES * HALF_TABLES) {
            let mut halves: Vec<&mut [Branch]> = branches.chunks_mut(HALF_TABLES).collect();
            for (half, branches) in halves.iter_mut().enumerate() {
                self.show(half, branches, |_, _| ())?;
            }
            for tick in 0..=depth {
                // Both halves finish at the same tick so candidates stay comparable.
                let is_last =
                    tick == depth || deadline.is_some_and(|limit| Instant::now() >= limit);
                for (half, branches) in halves.iter_mut().enumerate() {
                    self.wait()?;
                    if is_last {
                        let outputs = self.stream.turn(half).0;
                        let boards = outputs.as_chunks::<{ 2 * BOARD_OUTPUTS }>().0;
                        self.team
                            .map(branches.iter_mut().zip(boards), |(branch, outputs)| {
                                step(branch, outputs, depth);
                            });
                    } else {
                        self.show(half, branches, |branch, outputs| {
                            step(branch, outputs, tick);
                        })?;
                    }
                }
                if is_last {
                    break;
                }
            }
        }
        Ok(())
    }
}

struct Match {
    /// The seed of its map.
    map: u64,
    truth: World,
    /// The side with the first settings is first.
    sides: [Side; 2],
    limit: u32,
}

impl Match {
    fn is_over(&self) -> bool {
        self.truth.game.winning_team().is_some() || self.truth.game.turn() >= self.limit
    }
}

/// Land and army of both sides, summed over the games that reach each turn, and their number.
#[derive(Default)]
struct Curves(BTreeMap<u32, ([[f32; 2]; 2], f32)>);

impl Curves {
    fn add(&mut self, one: &Match) {
        let game = &one.truth.game;
        if !game.turn().is_multiple_of(50) {
            return;
        }
        let (sums, games) = self.0.entry(game.turn()).or_default();
        *games += 1.0;
        for score in game.scores() {
            let side = usize::from(score.player != one.sides[0].seat.player);
            sums[0][side] += score.land as f32;
            sums[1][side] += score.army as f32;
        }
    }

    fn print(&self) {
        for (turn, (sums, games)) in &self.0 {
            let [land, army] = sums.map(|pair| pair.map(|sum| sum / games));
            println!(
                "turn {turn:4} games {games:3} land {:5.1} {:5.1} army {:5.0} {:5.0}",
                land[0], land[1], army[0], army[1]
            );
        }
    }
}

/// Checks that switching networks on the card gives the answers of the network loaded alone.
fn check_rival(
    card: &mut Card,
    own: &Network,
    rival: &Network,
    seed: u64,
) -> Result<(), Box<dyn Error>> {
    let starts: Vec<Start> = (0..8)
        .map(|i| Start::new(seed + i, 1.0, 0.0, own.schema()))
        .collect();
    let seats: Vec<&Seat> = starts.iter().flat_map(|start| &start.seats).collect();
    let bits = |answers: Vec<Vec<Bf16>>| -> Vec<u16> {
        answers.iter().flatten().map(|n| n.to_bits()).collect()
    };
    let mut alone = Vec::new();
    for network in [own, rival] {
        (card.stream.device()).init_optimizer(network.weights(), 0.998)?;
        alone.push(bits(card.answer(&seats)?));
    }
    card.load_rival(own, rival)?;
    for is_rival in [false, true, false] {
        card.use_rival(is_rival)?;
        if bits(card.answer(&seats)?) != alone[usize::from(is_rival)] {
            return Err("switching networks changed the answers".into());
        }
    }
    if own.weights() != rival.weights() && alone[0] == alone[1] {
        return Err("both networks answer the same".into());
    }
    Ok(())
}

/// Plays `pairs` maps twice between two ways to decide with the same weights.
///
/// Games start after the planned opening, as in training. `SHUAI_TURNS` stops them early, to
/// compare how the sides grow.
#[expect(
    clippy::too_many_lines,
    reason = "keeps the paired rollout match loop together"
)]
pub fn measure(
    python: &str,
    network: &Network,
    seed: u64,
    pairs: usize,
    settings: [Settings; 2],
    rival: Option<&Network>,
) -> Result<(), Box<dyn Error>> {
    let limit = std::env::var("SHUAI_TURNS").map_or(Ok(u32::MAX), |turns| turns.parse())?;
    let mut searcher = Card::searcher(python, network)?;
    if let Some(rival) = rival {
        check_rival(&mut searcher.backend, network, rival, seed)?;
    }
    let rival_schema = rival.map_or(network.schema(), Network::schema);
    let mut matches: Vec<Match> = (0..2 * pairs)
        .map(|number| {
            let start = Start::new(seed + number as u64 / 2, 1.0, 0.0, network.schema());
            let schemas = [network.schema(), rival_schema];
            let sides = [0, 1].map(|side| {
                Side::new(
                    start.seats[(number + side) % 2]
                        .clone()
                        .with_schema(schemas[side]),
                    settings[side],
                    None,
                    Rng::with_seed((2 * number + side) as u64),
                )
            });
            Match {
                map: seed + number as u64 / 2,
                truth: World {
                    game: start.game,
                    seats: start.seats,
                },
                sides,
                limit: start.limit.min(limit),
            }
        })
        .collect();
    let clock = Instant::now();
    let mut score = [0; 3];
    let mut curves = Curves::default();
    while matches.iter().any(|one| !one.is_over()) {
        let ticking = Instant::now();
        let mut turns: [Vec<Turn<'_>>; 2] = Default::default();
        for one in matches.iter_mut().filter(|one| !one.is_over()) {
            for (turns, side) in turns.iter_mut().zip(&mut one.sides) {
                turns.push(Turn {
                    view: one.truth.game.view(side.seat.player, false),
                    side,
                    truth: Some(&one.truth),
                });
            }
        }
        let [mut own, mut others] = turns;
        let count = 2 * own.len();
        let moves = if rival.is_some() {
            let own = searcher.decide(&mut own)?;
            searcher.backend.use_rival(true)?;
            let others = searcher.decide(&mut others)?;
            searcher.backend.use_rival(false)?;
            [own, others]
        } else {
            let games = own.len();
            own.append(&mut others);
            let mut own = searcher.decide(&mut own)?;
            let others = own.split_off(games);
            [own, others]
        };
        let seconds = ticking.elapsed().as_secs_f32();
        let running = matches.iter_mut().filter(|one| !one.is_over());
        for (one, moves) in running.zip(moves[0].iter().zip(&moves[1])) {
            let mut by_player = [None; 2];
            for (side, &attack) in one.sides.iter().zip([moves.0, moves.1]) {
                by_player[side.seat.player] = attack;
            }
            let executed = tick_with_moves(&mut one.truth.game, by_player);
            for side in &mut one.sides {
                let player = side.seat.player;
                side.seat.observer.moved(executed[player]);
                side.seat.update(&one.truth.game);
                one.truth.seats[player] = side.seat.clone();
            }
            curves.add(one);
            if one.is_over() {
                let winner = one
                    .truth
                    .game
                    .winning_team()
                    .map(|team| usize::from(team - 1));
                let outcome = match winner {
                    None => 2,
                    Some(player) => usize::from(player != one.sides[0].seat.player),
                };
                score[outcome] += 1;
                let name = ["win", "loss", "draw"][outcome];
                println!(
                    "{}",
                    json!({"outcome": name, "map": one.map,
                    "player": one.sides[0].seat.player, "turns": one.truth.game.turn(),
                    "score": score, "report": one.sides[0].report, "other": one.sides[1].report,
                    "seconds": clock.elapsed().as_secs_f32(), "last_tick_s": seconds, "last_turns": count})
                );
            }
        }
    }
    curves.print();
    println!(
        "{}",
        json!({"settings": settings, "score": score, "seconds": clock.elapsed().as_secs_f32()})
    );
    Ok(())
}

/// Finishes `games` games from each world on the card, with moves that the network samples for
/// both sides. Returns them world by world.
///
/// `order` can replace the next move of one player in the game of a number.
pub fn finish(
    python: &str,
    network: &Network,
    worlds: &[&World],
    games: usize,
    seed: u64,
    order: impl Fn(usize, &Game) -> Option<(usize, Option<Attack>)> + Sync,
) -> Result<Vec<Ending>, Box<dyn Error>> {
    /// Ticks between two looks for games that are left.
    const STRETCH: usize = 100;
    let count = worlds.len() * games;
    let next = AtomicUsize::new(0);
    let start = || {
        let number = next.fetch_add(1, Ordering::Relaxed);
        (number < count).then(|| {
            let world = worlds[number / games].clone();
            let mut rng = Rng::with_seed(game_seed(seed, number));
            let branch = Branch {
                game: world.game,
                seats: world.seats,
                forced: None,
                route: Vec::new(),
                luck: [rng.fork(), rng.fork()],
                growth: (0.0, 0.0),
                value: 0.0,
                trail: Vec::new(),
            };
            (number, branch)
        })
    };
    let mut card = Card::start(python, network)?;
    let (mut numbers, mut branches): (Vec<Mutex<Option<usize>>>, Vec<Branch>) =
        std::iter::from_fn(start)
            .take(HALVES * HALF_TABLES)
            .map(|(number, branch)| (Mutex::new(Some(number)), branch))
            .unzip();
    let endings = Mutex::new(vec![Ending::default(); count]);
    while numbers
        .iter_mut()
        .any(|one| one.get_mut().is_ok_and(|one| one.is_some()))
    {
        // The branches stay in place, so the address tells which game one of them plays.
        let first = branches.as_ptr().addr();
        card.play(&mut branches, STRETCH, None, |branch, outputs, tick| {
            let index = (std::ptr::from_ref(branch).addr() - first) / size_of::<Branch>();
            let mut number = numbers[index].lock().expect("no game panics");
            let Some(playing) = *number else { return };
            if tick < STRETCH {
                branch.forced = order(playing, &branch.game);
                branch.advance(outputs, SHARPNESS);
            }
            let ending = Ending::of(&branch.game);
            if ending.is_over() {
                endings.lock().expect("no game panics")[playing] = ending;
                *number = start().map(|(number, fresh)| {
                    *branch = fresh;
                    number
                });
            }
        })?;
    }
    Ok(endings.into_inner().expect("no game panics"))
}

/// Finishes games between two networks on the card, with moves that they sample.
///
/// Each world gives `repeats` pairs of games. The first network plays for player 0 in the first
/// game of a pair and for player 1 in the second, with the same luck for each player.
pub fn compete(
    python: &str,
    [own, rival]: [&Network; 2],
    styles: [Style; 2],
    worlds: &[World],
    repeats: usize,
    seed: u64,
) -> Result<Vec<Ending>, Box<dyn Error>> {
    let count = 2 * worlds.len() * repeats;
    let mut card = Card::start(python, own)?;
    check_rival(&mut card, own, rival, seed)?;
    let mut waiting = 0..count;
    let mut running: Vec<(usize, World, [Rng; 2])> = Vec::new();
    let mut endings = vec![Ending::default(); count];
    loop {
        while running.len() < HALF
            && let Some(number) = waiting.next()
        {
            let mut rng = Rng::with_seed(game_seed(seed, number / 2));
            let world = worlds[number / (2 * repeats)].clone();
            running.push((number, world, [rng.fork(), rng.fork()]));
        }
        if running.is_empty() {
            return Ok(endings);
        }
        let mut answers = Vec::new();
        for side in 0..2 {
            card.use_rival(side == 1)?;
            let seats: Vec<&Seat> = (running.iter())
                .map(|(number, world, _)| &world.seats[(number + side) % 2])
                .collect();
            answers.push(card.answer(&seats)?);
        }
        let boards = answers[0].iter().zip(&answers[1]);
        card.team.map(
            running.iter_mut().zip(boards),
            |((number, world, luck), (first, second))| {
                let mut outputs = [(first, styles[0]), (second, styles[1])];
                outputs.rotate_left(*number % 2);
                let moves = [0, 1].map(|player| {
                    let seat = &world.seats[player];
                    let actions = seat.actions();
                    let (outputs, style) = outputs[player];
                    let mut chances = move_chances(outputs, &actions, SHARPNESS);
                    style.bend(seat, &actions, &mut chances);
                    let mut rest = luck[player].f32();
                    let choice = chances.iter().position(|&chance| {
                        rest -= chance;
                        rest < 0.0
                    });
                    let action = actions[choice.unwrap_or(actions.len() - 1)];
                    seat.observer.frame().attack(action.into())
                });
                let executed = tick_with_moves(&mut world.game, moves);
                for (seat, attack) in world.seats.iter_mut().zip(executed) {
                    seat.observer.moved(attack);
                    seat.update(&world.game);
                }
            },
        );
        running.retain(|(number, world, _)| {
            let ending = Ending::of(&world.game);
            if ending.is_over() {
                endings[*number] = ending;
            }
            !ending.is_over()
        });
    }
}

pub use trial::run as try_selectors;

/// Plays full games between two networks with a [`Style`] each and prints one line per game.
pub fn styles(
    python: &str,
    networks: [&Network; 2],
    seed: u64,
    maps: usize,
    styles: [Style; 2],
) -> Result<(), Box<dyn Error>> {
    let worlds: Vec<World> = (0..maps)
        .map(|map| {
            let start = Start::new(seed + map as u64, 1.0, 0.0, networks[0].schema());
            World {
                game: start.game,
                seats: start.seats,
            }
        })
        .collect();
    let endings = compete(python, networks, styles, &worlds, 1, seed)?;
    let mut out = std::io::stdout().lock();
    for (number, ending) in endings.iter().enumerate() {
        let is_won = ending.winner.map(|player| player == number % 2);
        writeln!(
            out,
            "{}",
            json!({"map": seed + number as u64 / 2, "seat": number % 2, "won": is_won, "end": ending.turn})
        )?;
    }
    Ok(())
}

/// Decides for live games over TCP, one connection each, until the process is stopped.
///
/// A client sends lines of JSON with whether it can move and its [`View`]. Each gets the move
/// as another line. Games that ask at the same time share the card.
pub fn serve(
    python: &str,
    network: &Network,
    address: &str,
    settings: Settings,
) -> Result<(), Box<dyn Error>> {
    let mut searcher = Card::searcher(python, network)?;
    let (client, waiting) = requests();
    let listener = TcpListener::bind(address)?;
    println!(
        "{}",
        json!({"address": listener.local_addr()?.to_string(), "settings": settings})
    );
    let schema = network.schema();
    std::thread::spawn(move || {
        for player in listener.incoming().flatten() {
            let client = client.clone();
            std::thread::spawn(move || {
                if let Err(error) = talk(player, client, settings, schema) {
                    tracing::warn!(%error, "a client left");
                }
            });
        }
    });
    searcher.serve(&waiting)
}

fn parse_serve_request(line: &str) -> Result<(bool, View, Option<Attack>), serde_json::Error> {
    if let Ok(triple) = serde_json::from_str::<(bool, View, Option<Attack>)>(line) {
        return Ok(triple);
    }
    let (moves, view) = serde_json::from_str::<(bool, View)>(line)?;
    Ok((moves, view, None))
}

fn talk(
    player: TcpStream,
    client: Client,
    settings: Settings,
    schema: shuai_net::ObservationSchema,
) -> Result<(), Box<dyn Error>> {
    player.set_nodelay(true)?;
    let mut writer = player.try_clone()?;
    let mut lines = BufReader::new(player).lines();
    let Some(first) = lines.next() else {
        return Ok(());
    };
    let (mut moves, mut view, mut executed) = parse_serve_request(&first?)?;
    let mut bot =
        Rollout::new(client, &view, settings, schema).ok_or("the card cannot take this game")?;
    let mut slowest = Duration::ZERO;
    loop {
        let clock = Instant::now();
        let mut answer = json!({ "attack": null });
        if moves {
            answer = json!({"attack": bot.decide(&view), "insight": bot.take_insight()});
        } else {
            bot.watch(&view, executed);
        }
        writeln!(writer, "{answer}")?;
        slowest = slowest.max(clock.elapsed());
        tracing::debug!(report = ?bot.report(), elapsed = ?clock.elapsed(), ?slowest, "answered");
        let Some(line) = lines.next() else { break };
        (moves, view, executed) = parse_serve_request(&line?)?;
    }
    println!(
        "{}",
        json!({"report": bot.report(), "slowest_ms": slowest.as_millis()})
    );
    Ok(())
}
