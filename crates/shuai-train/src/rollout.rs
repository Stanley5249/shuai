//! Improves a policy's moves by playing them forward.
//!
//! For each decision, every candidate starts many short games in which the policy plays both
//! sides. They start from positions that agree with all that the player knows. The mean win
//! estimate at their ends corrects the policy's own choice, so better weights also give a
//! better search.

mod bank;
mod particles;
mod track;
mod trial;

use std::collections::BTreeMap;
use std::error::Error;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{Sender, channel};
use std::time::{Duration, Instant};

use fastrand::Rng;
use serde::{Deserialize, Serialize};
use serde_json::json;
use shuai_net::{
    Answer, Belief, Network, OpeningPlan, OpeningStep, PASS, Plan, Strategy, Style, Thoughts,
    plans, tactical_move,
};
use shuai_sim::prelude::*;

use self::particles::Particle;
use crate::bf16::Bf16;
use crate::device::{BOARD_OUTPUTS, HALF, HALVES, Stream};
use crate::loss::sigmoid;
use crate::ppo::{SPARE_CORES, Start, mean_output, move_chances};
use crate::practice::tick_with_moves;
use crate::seat::Seat;
use crate::sparse::Place;
use crate::team::{Cores, Team};

const HALF_TABLES: usize = HALF / 2;
/// Slots for observations on the card. Only learning reads them again.
const SLOTS: usize = 64;
/// What PPO multiplies the logits by, so that the short games play like the policy it trained.
const SHARPNESS: f32 = 4.0;

/// How one side decides, such as `games=256,depth=16`.
///
/// Without games to play forward, a side takes its first candidate. That is the policy's
/// favorite, or the move of the hand-written strategy with `takes_advice`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each setting changes one thing"
)]
pub struct Settings {
    /// Games to play per decision at least, over all candidates. Fewer sides at once play more,
    /// because the card always answers whole batches.
    games: usize,
    /// Moves to compare at most.
    candidates: usize,
    /// Equal shares of the games, one after the other. Only the finalists play after the first.
    phases: usize,
    /// Moves that stay after the first phase.
    finalists: usize,
    /// Next moves to compare for each finalist, or 0 to let the policy go on. All worlds share
    /// them, because the player cannot tell the worlds apart.
    forks: usize,
    /// Ticks that each game plays.
    depth: usize,
    /// How much win estimate outweighs one nat of the policy.
    temperature: f32,
    /// Candidates need this share of the policy's favorite.
    least: f32,
    /// Whether to also try the move of the hand-written strategy, with the weight of the
    /// policy's favorite.
    takes_advice: bool,
    /// Whether games that try the strategy's move also follow the strategy afterwards.
    follows_advice: bool,
    /// The [`Style`] of the strategy.
    patience: f32,
    strike: f32,
    watch: f32,
    /// How much growth in land, army and cities counts next to a win. The network's win
    /// estimate notices small differences poorly.
    growth: f32,
    /// The weight of a proposed plan next to the policy's favorite, or 0 for no plans. The
    /// rest of a plan that the side already follows weighs as much as the favorite.
    plans: f32,
    /// Whether to start from the true position, which bounds what a better belief can win.
    knows_all: bool,
    /// Guesses of the hidden position to follow from tick to tick, or 0 to draw new ones for
    /// each decision.
    particles: usize,
    /// The share of the particles that new guesses replace on each tick.
    renewal: f32,
    /// Whether changes in the network's guess of the general weigh the particles.
    weighs_homes: bool,
    /// Whether every candidate also meets the same luck in the same world.
    shares_luck: bool,
    /// Milliseconds to spend on a decision. More phases follow while another one fits.
    budget: u32,
}

/// How much longer than the slowest phase so far the next one may take.
const PHASE_MARGIN: f32 = 1.25;

impl Default for Settings {
    fn default() -> Self {
        Self {
            games: 256,
            candidates: 8,
            phases: 2,
            finalists: 3,
            forks: 0,
            depth: 16,
            temperature: 0.03,
            least: 0.003,
            takes_advice: true,
            follows_advice: true,
            patience: 1.0,
            strike: 0.0,
            watch: 0.0,
            growth: 0.0,
            plans: 0.3,
            knows_all: false,
            particles: 0,
            renewal: 0.06,
            weighs_homes: false,
            shares_luck: false,
            budget: 0,
        }
    }
}

impl Settings {
    /// Changes the defaults by a list of `key=value`.
    pub fn parse(text: &str) -> Result<Self, Box<dyn Error>> {
        let mut settings = serde_json::to_value(Self::default())?;
        for item in text.split(',').filter(|item| !item.is_empty()) {
            let (key, value) = item.split_once('=').ok_or("settings need key=value")?;
            *(settings.get_mut(key)).ok_or_else(|| format!("unknown setting {key}"))? =
                serde_json::from_str(value)?;
        }
        Ok(serde_json::from_value(settings)?)
    }
}

/// How a side goes on after the first move of a short game.
#[derive(Debug, Clone)]
enum Guide {
    Policy,
    Strategy(Strategy),
    /// The policy goes on once the plan is over.
    Plan(Plan),
}

/// Returns how far player 0 leads in land, army and cities, as in the reward of PPO.
fn lead(game: &Game) -> f32 {
    let [mut land, mut army, mut cities] = [[1.0_f32; 2]; 3];
    for score in game.scores() {
        land[score.player] += score.land as f32;
        army[score.player] += score.army as f32;
    }
    for owner in game.city_owners().flatten() {
        cities[owner] += 1.0;
    }
    let ratio = |[mine, theirs]: [f32; 2]| (mine / theirs).log10().clamp(-1.0, 1.0);
    0.3 * ratio(land) + 0.3 * ratio(army) + 0.4 * ratio(cities)
}

/// A game that continues from a decision.
struct Branch {
    game: Game,
    seats: [Seat; 2],
    /// The side that searches, and the move it tries first.
    forced: Option<(usize, Option<Attack>)>,
    /// How the side that searches goes on.
    guide: (usize, Guide),
    /// The moves that follow the forced one, last first.
    next: Vec<Option<Attack>>,
    /// What the policy thinks of the next move, if a fork may follow.
    menu: Option<Vec<(Option<Attack>, f32)>>,
    /// Each player has separate luck, so that games with the same seed differ by their moves only.
    luck: [Rng; 2],
    /// The weight of growth, and the lead of player 0 at the start.
    growth: (f32, f32),
    /// The win estimate of player 0, from -1 to 1, plus growth.
    value: f32,
    /// Earlier values, for a study of the depth.
    trail: Vec<f32>,
}

impl Branch {
    /// Plays one tick with moves that the policy samples.
    fn advance(&mut self, outputs: &[Bf16], sharpness: f32) {
        if self.game.winning_team().is_some() {
            return;
        }
        let forced = self.forced.take();
        let moves = [0, 1].map(|player| match forced {
            Some((side, attack)) if side == player => {
                // The draw keeps the luck of candidates aligned.
                self.luck[player].f32();
                attack
            }
            _ => {
                let seat = &self.seats[player];
                if self.guide.0 == player {
                    match &mut self.guide.1 {
                        Guide::Policy => {}
                        Guide::Strategy(strategy) => {
                            let view = self.game.view(player, false);
                            let numbers = floats(board(outputs, player));
                            let thoughts = Thoughts::read(&seat.observer, &numbers);
                            return tactical_move(&view)
                                .or_else(|| strategy.choose(&view, &seat.observer, &thoughts));
                        }
                        Guide::Plan(plan) => {
                            if let Some(attack) = plan.step(&seat.observer) {
                                return Some(attack);
                            }
                            self.guide.1 = Guide::Policy;
                        }
                    }
                }
                let actions = seat.actions();
                let is_next = self.guide.0 == player && forced.is_none();
                if is_next
                    && let Some(attack) = self.next.pop()
                    && attack.is_none_or(|attack| seat.observer.can_play(attack))
                {
                    self.luck[player].f32();
                    return attack;
                }
                let chances = move_chances(board(outputs, player), &actions, sharpness);
                if is_next && self.menu.as_ref().is_some_and(Vec::is_empty) {
                    let frame = seat.observer.frame();
                    self.menu = Some(
                        (actions.iter().zip(&chances))
                            .filter(|&(_, &chance)| chance > 0.01)
                            .map(|(&action, &chance)| (frame.attack(action.into()), chance))
                            .collect(),
                    );
                }
                let mut rest = self.luck[player].f32();
                let choice = chances.iter().position(|&chance| {
                    rest -= chance;
                    rest < 0.0
                });
                seat.observer
                    .frame()
                    .attack(actions[choice.unwrap_or(actions.len() - 1)].into())
            }
        });
        let executed = tick_with_moves(&mut self.game, moves);
        for (seat, attack) in self.seats.iter_mut().zip(executed) {
            seat.observer.moved(attack);
            seat.update(&self.game);
        }
    }

    fn finish(&mut self, outputs: &[Bf16]) {
        let win = |player| {
            2.0 * sigmoid(mean_output(board(outputs, player), Answer::win_outputs())) - 1.0
        };
        self.value = match self.game.winning_team() {
            Some(1) => 1.0,
            Some(_) => -1.0,
            None => {
                let (weight, before) = self.growth;
                f32::midpoint(win(0), -win(1)) + weight * (lead(&self.game) - before)
            }
        };
    }
}

fn floats(outputs: &[Bf16]) -> Vec<f32> {
    outputs.iter().map(|&number| number.into()).collect()
}

fn board(outputs: &[Bf16], player: usize) -> &[Bf16] {
    &outputs[player * BOARD_OUTPUTS..][..BOARD_OUTPUTS]
}

struct Card {
    stream: Stream,
    team: Team,
    tick: usize,
    /// How long the host had nothing to do but wait for answers.
    waited: Duration,
}

impl Card {
    fn wait(&mut self) -> Result<(), Box<dyn Error>> {
        let clock = Instant::now();
        self.stream.wait()?;
        self.waited += clock.elapsed();
        Ok(())
    }

    /// Returns the outputs for each seat.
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

    /// Calls `step` with the answers for each branch, `depth + 1` times.
    ///
    /// The last call has the answers for the final positions.
    fn play(
        &mut self,
        branches: &mut [Branch],
        depth: usize,
        step: impl Fn(&mut Branch, &[Bf16], usize) + Sync,
    ) -> Result<(), Box<dyn Error>> {
        for branches in branches.chunks_mut(HALVES * HALF_TABLES) {
            let mut halves: Vec<&mut [Branch]> = branches.chunks_mut(HALF_TABLES).collect();
            for (half, branches) in halves.iter_mut().enumerate() {
                self.show(half, branches, |_, _| ())?;
            }
            for tick in 0..=depth {
                for (half, branches) in halves.iter_mut().enumerate() {
                    self.wait()?;
                    if tick == depth {
                        let outputs = self.stream.turn(half).0;
                        let boards = outputs.as_chunks::<{ 2 * BOARD_OUTPUTS }>().0;
                        self.team
                            .map(branches.iter_mut().zip(boards), |(branch, outputs)| {
                                step(branch, outputs, tick);
                            });
                    } else {
                        self.show(half, branches, |branch, outputs| {
                            step(branch, outputs, tick);
                        })?;
                    }
                }
            }
        }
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

/// A move to compare.
#[derive(Clone)]
struct Choice {
    attack: Option<Attack>,
    guide: Guide,
    chance: f32,
    /// The next moves after this one with their chances, and the games of each and their sum.
    forks: Vec<(Option<Attack>, f32, [f32; 2])>,
    /// The win estimates of its games: how many, their sum, and the sum of their squares.
    games: f32,
    sum: f32,
    squares: f32,
}

impl Choice {
    fn new(attack: Option<Attack>, chance: f32) -> Self {
        Self {
            attack,
            guide: Guide::Policy,
            chance,
            forks: Vec::new(),
            games: 0.0,
            sum: 0.0,
            squares: 0.0,
        }
    }

    fn mean(&self) -> f32 {
        self.sum / self.games.max(1.0)
    }

    /// Returns what choosing the next move by its games adds to following the policy.
    fn fork_gain(&self, temperature: f32) -> f32 {
        let played = || (self.forks.iter()).filter(|(_, _, [games, _])| *games > 0.0);
        let average = |weigh: &dyn Fn(f32, f32) -> f32| {
            let (mut sum, mut weights) = (0.0, 0.0);
            for &(_, chance, [games, total]) in played() {
                let weight = weigh(chance, total / games);
                sum += weight * total / games;
                weights += weight;
            }
            sum / weights
        };
        let Some(most) = (played().map(|(_, _, [games, sum])| sum / games)).reduce(f32::max) else {
            return 0.0;
        };
        average(&|chance, mean| chance * ((mean - most) / temperature).exp())
            - average(&|chance, _| chance)
    }

    fn error(&self) -> f32 {
        let games = self.games.max(1.0);
        ((self.squares / games - self.mean().powi(2)).max(0.0) / games).sqrt()
    }

    fn worth(&self, temperature: f32) -> f32 {
        self.chance.max(1e-9).ln() + (self.mean() + self.fork_gain(temperature)) / temperature
    }
}

/// Returns the likeliest next moves over all worlds, which the player cannot tell apart.
fn menu(games: &[Branch], count: usize) -> Vec<(Option<Attack>, f32, [f32; 2])> {
    let mut moves: Vec<(Option<Attack>, f32, [f32; 2])> = Vec::new();
    for (attack, chance) in games.iter().filter_map(|game| game.menu.as_ref()).flatten() {
        match moves.iter_mut().find(|(other, ..)| other == attack) {
            Some((_, sum, _)) => *sum += chance,
            None => moves.push((*attack, *chance, [0.0; 2])),
        }
    }
    moves.sort_by(|a, b| b.1.total_cmp(&a.1));
    moves.truncate(count);
    moves
}

/// A complete position, and what each player knows in it.
pub struct World {
    pub game: Game,
    pub seats: [Seat; 2],
}

/// One side of a running game.
pub struct Side {
    pub seat: Seat,
    settings: Settings,
    strategy: Strategy,
    opening: Option<OpeningPlan>,
    /// What is left of the plan that the last move belongs to.
    plan: Option<Plan>,
    particles: Vec<Particle>,
    /// The network's last answer.
    outputs: Vec<Bf16>,
    rng: Rng,
    pub report: Report,
}

/// What the search did over a game.
#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct Report {
    decisions: usize,
    /// Decisions that differ from the first candidate.
    changed: usize,
    /// Games played forward, over the candidates that stayed to the end.
    games: f32,
    /// Decisions that follow a plan.
    planned: usize,
    /// The sum of the win estimates gained over the first candidate.
    gain: f32,
    /// The sum of the standard errors of the first candidate.
    error: f32,
    /// Guessed positions, and those with the right general.
    worlds: usize,
    homes_found: usize,
    /// The sum of the shares of the opponent's army that the guesses put in the right area.
    overlap: f32,
    /// Turns that a live game reached before it took the last move.
    late: usize,
}

/// A side that has to move, and the true position for a side that may read it.
pub struct Turn<'a> {
    pub side: &'a mut Side,
    pub view: View,
    pub truth: Option<&'a World>,
}

impl Side {
    pub fn new(seat: Seat, settings: Settings, opening: Option<OpeningPlan>, rng: Rng) -> Self {
        Self {
            seat,
            settings,
            strategy: Strategy::new(Style {
                patience: settings.patience,
                strike: settings.strike,
                watch: settings.watch,
                ..Style::default()
            }),
            opening,
            plan: None,
            particles: Vec::new(),
            outputs: Vec::new(),
            rng,
            report: Report::default(),
        }
    }

    /// Returns the move if the opening or a direct threat decides it.
    fn quick_choice(&mut self, view: &View) -> Option<Choice> {
        if let Some(attack) = tactical_move(view) {
            self.opening = None;
            return Some(Choice::new(Some(attack), 1.0));
        }
        match self.opening.as_mut()?.step(view) {
            OpeningStep::Move(attack) => Some(Choice::new(Some(attack), 1.0)),
            OpeningStep::Wait => Some(Choice::new(None, 1.0)),
            OpeningStep::Done => {
                self.opening = None;
                None
            }
        }
    }

    /// Returns the moves to compare, best first.
    fn choices(&mut self, view: &View, outputs: &[Bf16]) -> Vec<Choice> {
        let settings = self.settings;
        let actions = self.seat.actions();
        let chances = move_chances(outputs, &actions, SHARPNESS);
        let mut choices: Vec<Choice> = (actions.iter().zip(chances))
            .map(|(&action, chance)| {
                let attack = if usize::from(action) == PASS {
                    None
                } else {
                    self.seat.observer.frame().attack(action.into())
                };
                Choice::new(attack, chance)
            })
            .collect();
        choices.sort_by(|a, b| b.chance.total_cmp(&a.chance));
        let most = choices[0].chance;
        // No position to play forward agrees with a game that is over.
        let is_decided = self.seat.observer.is_decided();
        choices.truncate(if is_decided { 1 } else { settings.candidates });
        choices.retain(|choice| choice.chance >= most * settings.least);
        if !settings.takes_advice && settings.plans == 0.0 {
            return choices;
        }
        let observer = &self.seat.observer;
        let thoughts = Thoughts::read(observer, &floats(outputs));
        if settings.takes_advice {
            let attack = self.strategy.choose(view, observer, &thoughts);
            let mut advice = Choice::new(attack, 1.001 * most);
            if settings.follows_advice {
                advice.guide = Guide::Strategy(self.strategy.clone());
            } else {
                choices.retain(|choice| choice.attack != attack);
            }
            choices.insert(0, advice);
        }
        if settings.plans > 0.0 {
            let current = (self.plan.take()).map(|plan| (plan, most));
            let new = (plans(view, observer, &thoughts).into_iter())
                .map(|plan| (plan, settings.plans * most));
            for (mut plan, chance) in current.into_iter().chain(new) {
                if let Some(attack) = plan.step(observer) {
                    let mut choice = Choice::new(Some(attack), chance);
                    choice.guide = Guide::Plan(plan);
                    choices.push(choice);
                }
            }
        }
        choices
    }

    /// Starts to follow guesses if the settings ask for it and there are none yet.
    fn start_particles(&mut self, outputs: &[Bf16]) {
        outputs.clone_into(&mut self.outputs);
        let count = self.settings.particles;
        if count == 0 || !self.particles.is_empty() || self.seat.observer.is_decided() {
            return;
        }
        if let Some(belief) = Belief::new(&self.seat.observer, &floats(outputs)) {
            self.particles = particles::start(&belief, &self.seat, count, &mut self.rng);
        }
    }

    /// Draws positions that this side cannot tell from the true one.
    fn worlds(&mut self, outputs: &[Bf16], count: usize, truth: Option<&World>) -> Vec<World> {
        let numbers: Vec<f32> = outputs.iter().map(|&number| number.into()).collect();
        let belief = if self.settings.knows_all {
            None
        } else {
            Belief::new(&self.seat.observer, &numbers)
        };
        if !self.particles.is_empty() {
            return particles::worlds(&self.particles, &self.seat, count, &mut self.rng);
        }
        let mut worlds = Vec::with_capacity(count);
        for _ in 0..count {
            let world = if let Some(belief) = &belief {
                let (game, opponent) = belief.sample(&mut self.rng);
                let mut seats = [self.seat.clone(), self.seat.opposite(opponent)];
                if self.seat.player == 1 {
                    seats.reverse();
                }
                World { game, seats }
            } else if let Some(truth) = truth.filter(|_| self.settings.knows_all) {
                World {
                    game: truth.game.clone(),
                    seats: truth.seats.clone(),
                }
            } else {
                return Vec::new();
            };
            worlds.push(world);
        }
        worlds
    }
}

impl Side {
    /// Starts a game for each choice in each world, choice by choice.
    fn branches(&mut self, worlds: &[World], choices: &[Choice]) -> Vec<Branch> {
        let player = self.seat.player;
        let shared: Vec<[u64; 2]> = (worlds.iter())
            .map(|_| [0, 1].map(|_| self.rng.u64(..)))
            .collect();
        let mut branches = Vec::with_capacity(worlds.len() * choices.len());
        for choice in choices {
            // The forks of a choice meet the same worlds too.
            let forks = choice.forks.len().max(1);
            for index in 0..worlds.len() {
                let (world, shared) = (&worlds[index / forks], shared[index / forks]);
                let seeds = if self.settings.shares_luck {
                    shared
                } else {
                    [0, 1].map(|_| self.rng.u64(..))
                };
                branches.push(Branch {
                    game: world.game.clone(),
                    seats: world.seats.clone(),
                    forced: Some((player, choice.attack)),
                    guide: (player, choice.guide.clone()),
                    next: (choice.forks.get(index % forks))
                        .map(|fork| fork.0)
                        .into_iter()
                        .collect(),
                    menu: (self.settings.forks > 0 && choice.forks.is_empty()).then(Vec::new),
                    luck: seeds.map(Rng::with_seed),
                    growth: (self.settings.growth, lead(&world.game)),
                    value: 0.0,
                    trail: Vec::new(),
                });
            }
        }
        branches
    }
}

/// Returns the share of a player's army that two positions put in the same areas of 4 by 4 tiles.
fn overlap(guess: &Game, truth: &Game, player: usize) -> f32 {
    const AREA: usize = 4;
    let areas = |game: &Game| {
        let grid = game.grid();
        let across = grid.width.div_ceil(AREA);
        let mut areas = vec![0_i32; across * grid.height.div_ceil(AREA)];
        for tile in (0..grid.size()).filter(|&tile| game.owner(tile) == Some(player)) {
            let (row, column) = (tile / grid.width, tile % grid.width);
            areas[row / AREA * across + column / AREA] += game.army(tile);
        }
        areas
    };
    let (guess, truth) = (areas(guess), areas(truth));
    let common: i32 = guess.iter().zip(&truth).map(|(a, b)| a.min(b)).sum();
    common as f32 / truth.iter().sum::<i32>().max(1) as f32
}

/// A turn to search, with the network's outputs and the moves to compare.
type Job<'a, 'b> = (&'a mut Turn<'b>, &'a [Bf16], &'a mut Vec<Choice>);

/// Decides for many games at once on one card.
pub struct Searcher {
    card: Card,
}

impl Searcher {
    pub fn start(python: &str, network: &Network) -> Result<Self, Box<dyn Error>> {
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
            card: Card {
                stream,
                team: Team::on(&cores),
                tick: 0,
                waited: Duration::ZERO,
            },
        })
    }

    /// Keeps the weights of an opponent on the card for [`Self::use_rival`].
    fn load_rival(&mut self, own: &Network, rival: &Network) -> Result<(), Box<dyn Error>> {
        if own.shape() != rival.shape() {
            return Err("both networks need the same shape".into());
        }
        // The average of the optimizer has no other use here.
        let device = self.card.stream.device();
        device.init_optimizer(rival.weights(), 0.998)?;
        device.load(own.weights())
    }

    fn use_rival(&mut self, is_rival: bool) -> Result<(), Box<dyn Error>> {
        let device = self.card.stream.device();
        if is_rival {
            device.use_average()
        } else {
            device.use_weights()
        }
    }

    /// Returns the moves for all turns.
    pub fn decide(
        &mut self,
        turns: &mut [Turn<'_>],
    ) -> Result<Vec<Option<Attack>>, Box<dyn Error>> {
        let clock = Instant::now();
        let waited = self.card.waited;
        let mut moves: Vec<Option<Choice>> = (turns.iter_mut())
            .map(|turn| turn.side.quick_choice(&turn.view))
            .collect();
        let open: Vec<usize> = (0..turns.len()).filter(|&i| moves[i].is_none()).collect();
        // The opponents of all particles are still where they chose their last move.
        let mut seats: Vec<&Seat> = open.iter().map(|&i| &turns[i].side.seat).collect();
        let followed: Vec<usize> = (0..turns.len())
            .filter(|&i| !turns[i].side.particles.is_empty())
            .collect();
        for &index in &followed {
            seats.push(&turns[index].side.seat);
            seats.extend(turns[index].side.particles.iter().map(|one| &one.opponent));
        }
        let mut answers = self.card.answer(&seats)?;
        let past = answers.split_off(open.len());
        self.follow(turns, &followed, &past);
        let mut searches: Vec<(usize, Vec<Choice>)> = Vec::new();
        let asked: Vec<&mut Turn<'_>> = (turns.iter_mut().enumerate())
            .filter(|(i, _)| moves[*i].is_none())
            .map(|(_, turn)| turn)
            .collect();
        let choices = self
            .card
            .team
            .map(asked.into_iter().zip(&answers), |(turn, outputs)| {
                turn.side.start_particles(outputs);
                turn.side.choices(&turn.view, outputs)
            });
        for ((index, choices), place) in open.iter().zip(choices).zip(0..) {
            if turns[*index].side.settings.games == 0 || choices.len() < 2 {
                moves[*index] = choices.into_iter().next();
            } else {
                searches.push((place, choices));
            }
        }
        let settings = || (searches.iter()).map(|(place, _)| turns[open[*place]].side.settings);
        let phases = settings().map(|one| one.phases).max().unwrap_or(0);
        let budget = settings().map(|one| one.budget).min().unwrap_or(0);
        let budget = Duration::from_millis(budget.into());
        let mut slowest = Duration::ZERO;
        let asked = clock.elapsed();
        let mut played = 0;
        for phase in 0.. {
            let next = clock.elapsed() + slowest.mul_f32(PHASE_MARGIN);
            if phase >= phases && next >= budget {
                break;
            }
            let start = Instant::now();
            self.compare(turns, &open, &answers, &mut searches, phase)?;
            slowest = slowest.max(start.elapsed());
            played += 1;
        }
        tracing::debug!(
            turns = turns.len(),
            searches = searches.len(),
            phases = played,
            asked_us = asked.as_micros(),
            slowest_us = slowest.as_micros(),
            waited_us = self.card.waited.saturating_sub(waited).as_micros(),
            total_us = clock.elapsed().as_micros(),
            "decided"
        );
        for (place, choices) in searches {
            let index = open[place];
            let side = &mut *turns[index].side;
            let worth = |choice: &Choice| choice.worth(side.settings.temperature);
            let best = (choices.iter())
                .max_by(|a, b| worth(a).total_cmp(&worth(b)))
                .expect("there are choices")
                .clone();
            // The first candidate may have left before the final, so compare what is left.
            let first =
                (choices.iter().max_by(|a, b| a.chance.total_cmp(&b.chance))).expect("same");
            side.report.decisions += 1;
            side.report.games += choices.iter().map(|choice| choice.games).sum::<f32>();
            side.report.changed += usize::from(best.attack != first.attack);
            side.report.gain += best.mean() - first.mean();
            side.report.error += first.error();
            side.plan = match &best.guide {
                Guide::Plan(plan) => Some(plan.clone()),
                _ => None,
            };
            side.report.planned += usize::from(side.plan.is_some());
            moves[index] = Some(best);
        }
        Ok(moves
            .into_iter()
            .map(|choice| choice.expect("all are decided").attack)
            .collect())
    }

    /// Moves all particles to the present turn. `answers` has those of each side that has
    /// particles, followed by those of its particles.
    fn follow(&mut self, turns: &mut [Turn<'_>], followed: &[usize], answers: &[Vec<Bf16>]) {
        let mut jobs = Vec::new();
        let mut rest = answers;
        for (index, turn) in turns.iter_mut().enumerate() {
            if !followed.contains(&index) {
                continue;
            }
            let (own, others) = rest.split_at(1 + turn.side.particles.len());
            rest = others;
            // No position to follow agrees with a game that is over.
            if turn.side.seat.observer.is_decided() {
                turn.side.particles.clear();
                continue;
            }
            let is_next = turn.side.particles[0].game.turn() + 1 == turn.view.turn;
            let mut old = std::mem::take(&mut turn.side.particles);
            // A live game can skip a tick. New guesses then start over.
            if !is_next {
                old.clear();
            }
            jobs.push((turn, own, old));
        }
        // Many small jobs share the threads better than one for each side.
        let mut tasks = Vec::new();
        for (index, (turn, own, old)) in jobs.iter_mut().enumerate() {
            let last = turn.side.seat.observer.last_move();
            for (particle, outputs) in old.drain(..).zip(&own[1..]) {
                tasks.push((index, particle, outputs, last, turn.side.rng.fork()));
            }
        }
        let views: Vec<&View> = jobs.iter().map(|(turn, ..)| &turn.view).collect();
        let done = (self.card.team).map(tasks, |(index, mut one, outputs, last, mut rng)| {
            one.follow(last, outputs, views[index], &mut rng)
                .then_some((index, one))
        });
        for (index, particle) in done.into_iter().flatten() {
            jobs[index].2.push(particle);
        }
        self.card.team.map(jobs, |(turn, own, mut old)| {
            let side = &mut *turn.side;
            if let Some(belief) = Belief::new(&side.seat.observer, &floats(&own[0])) {
                if side.settings.weighs_homes {
                    particles::weigh_homes(&mut old, &belief);
                }
                let settings = side.settings;
                side.particles = particles::renew(
                    &old,
                    settings.particles,
                    settings.renewal,
                    &belief,
                    &side.seat,
                    &mut side.rng,
                );
            }
        });
    }

    /// Plays one phase of the games of each search.
    fn compare(
        &mut self,
        turns: &mut [Turn<'_>],
        open: &[usize],
        answers: &[Vec<Bf16>],
        searches: &mut [(usize, Vec<Choice>)],
        phase: usize,
    ) -> Result<(), Box<dyn Error>> {
        let mut jobs: Vec<Job<'_, '_>> = Vec::new();
        let mut waiting = searches.iter_mut().peekable();
        for (index, turn) in turns.iter_mut().enumerate() {
            if let Some((place, choices)) = waiting.next_if(|(place, _)| open[*place] == index) {
                jobs.push((turn, &answers[*place], choices));
            }
        }
        let depth = (jobs.iter())
            .map(|(turn, ..)| turn.side.settings.depth)
            .max()
            .unwrap_or(0);
        let share = HALVES * HALF_TABLES / jobs.len().max(1);
        let started = self.card.team.map(jobs, |(turn, outputs, choices)| {
            let settings = turn.side.settings;
            if phase >= settings.phases && settings.budget == 0 {
                return Vec::new();
            }
            if phase == 1 {
                let worth = |choice: &Choice| choice.worth(settings.temperature);
                choices.sort_by(|a, b| worth(b).total_cmp(&worth(a)));
                choices.truncate(settings.finalists);
            }
            let games = (settings.games / settings.phases).max(share);
            let each = games / choices.len();
            let worlds = turn.side.worlds(outputs, each, turn.truth);
            if let Some(truth) = turn.truth {
                let enemy = 1 - turn.side.seat.player;
                let home = |game: &Game| game.view(enemy, false).generals[enemy];
                turn.side.report.worlds += worlds.len();
                turn.side.report.homes_found += (worlds.iter())
                    .filter(|world| home(&world.game) == home(&truth.game))
                    .count();
                turn.side.report.overlap += (worlds.iter())
                    .map(|world| overlap(&world.game, &truth.game, enemy))
                    .sum::<f32>();
            }
            // Every choice meets the same worlds, so that their luck cancels out.
            turn.side.branches(&worlds, choices)
        });
        let sizes: Vec<usize> = started.iter().map(Vec::len).collect();
        let mut branches: Vec<Branch> = started.into_iter().flatten().collect();
        self.card
            .play(&mut branches, depth, |branch, outputs, tick| {
                if tick == depth {
                    branch.finish(outputs);
                } else {
                    branch.advance(outputs, SHARPNESS);
                }
            })?;
        let mut rest = branches.as_slice();
        for ((place, choices), size) in searches.iter_mut().zip(sizes) {
            let (own, others) = rest.split_at(size);
            rest = others;
            let sign = if turns[open[*place]].side.seat.player == 0 {
                1.0
            } else {
                -1.0
            };
            let each = size / choices.len();
            let forks = turns[open[*place]].side.settings.forks;
            for (choice, games) in choices.iter_mut().zip(own.chunks(each.max(1))) {
                if !choice.forks.is_empty() {
                    // These games did not follow the policy, so they only count for their fork.
                    let count = choice.forks.len();
                    for (index, game) in games.iter().enumerate() {
                        let [played, sum] = &mut choice.forks[index % count].2;
                        *played += 1.0;
                        *sum += sign * game.value;
                    }
                    continue;
                }
                if forks > 0 {
                    choice.forks = menu(games, forks);
                }
                choice.games += games.len() as f32;
                choice.sum += games.iter().map(|game| sign * game.value).sum::<f32>();
                choice.squares += games
                    .iter()
                    .map(|game| game.value * game.value)
                    .sum::<f32>();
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
    searcher: &mut Searcher,
    own: &Network,
    rival: &Network,
    seed: u64,
) -> Result<(), Box<dyn Error>> {
    let starts: Vec<Start> = (0..8).map(|i| Start::new(seed + i, 1.0, 0.0)).collect();
    let seats: Vec<&Seat> = starts.iter().flat_map(|start| &start.seats).collect();
    let bits = |answers: Vec<Vec<Bf16>>| -> Vec<u16> {
        answers.iter().flatten().map(|n| n.to_bits()).collect()
    };
    let mut alone = Vec::new();
    for network in [own, rival] {
        (searcher.card.stream.device()).init_optimizer(network.weights(), 0.998)?;
        alone.push(bits(searcher.card.answer(&seats)?));
    }
    searcher.load_rival(own, rival)?;
    for is_rival in [false, true, false] {
        searcher.use_rival(is_rival)?;
        if bits(searcher.card.answer(&seats)?) != alone[usize::from(is_rival)] {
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
pub fn measure(
    python: &str,
    network: &Network,
    seed: u64,
    pairs: usize,
    settings: [Settings; 2],
    rival: Option<&Network>,
) -> Result<(), Box<dyn Error>> {
    let limit = std::env::var("SHUAI_TURNS").map_or(Ok(u32::MAX), |turns| turns.parse())?;
    let mut searcher = Searcher::start(python, network)?;
    if let Some(rival) = rival {
        check_rival(&mut searcher, network, rival, seed)?;
    }
    let mut matches: Vec<Match> = (0..2 * pairs)
        .map(|number| {
            let start = Start::new(seed + number as u64 / 2, 1.0, 0.0);
            let sides = [0, 1].map(|side| {
                Side::new(
                    start.seats[(number + side) % 2].clone(),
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
            searcher.use_rival(true)?;
            let others = searcher.decide(&mut others)?;
            searcher.use_rival(false)?;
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

pub use bank::fill as fill_bank;
pub use track::track;
pub use trial::run as try_selectors;

/// A request to move, and where to send the answer.
struct Request {
    side: Side,
    view: View,
    answer: Sender<(Side, Option<Attack>)>,
}

/// Decides for live games over TCP, one connection each, until the process is stopped.
///
/// A client sends lines of JSON with whether it can move and its [`View`]. Each gets the move
/// as another line. Games that
/// ask at the same time share the card.
pub fn serve(
    python: &str,
    network: &Network,
    address: &str,
    settings: Settings,
) -> Result<(), Box<dyn Error>> {
    let mut searcher = Searcher::start(python, network)?;
    let (requests, waiting) = channel::<Request>();
    let listener = TcpListener::bind(address)?;
    println!(
        "{}",
        json!({"address": listener.local_addr()?.to_string(), "settings": settings})
    );
    std::thread::spawn(move || {
        for client in listener.incoming().flatten() {
            let requests = requests.clone();
            std::thread::spawn(move || {
                if let Err(error) = talk(client, &requests, settings) {
                    tracing::warn!(%error, "a client left");
                }
            });
        }
    });
    while let Ok(first) = waiting.recv() {
        let clock = Instant::now();
        let mut asked = vec![first];
        asked.extend(waiting.try_iter());
        let mut turns: Vec<Turn<'_>> = (asked.iter_mut())
            .map(|request| Turn {
                view: request.view.clone(),
                side: &mut request.side,
                truth: None,
            })
            .collect();
        let moves = searcher.decide(&mut turns)?;
        drop(turns);
        let count = asked.len();
        for (request, attack) in asked.into_iter().zip(moves) {
            // The client may have left since.
            let _ = request.answer.send((request.side, attack));
        }
        tracing::debug!(games = count, elapsed = ?clock.elapsed(), "decided");
    }
    Ok(())
}

fn talk(
    client: TcpStream,
    requests: &Sender<Request>,
    settings: Settings,
) -> Result<(), Box<dyn Error>> {
    client.set_nodelay(true)?;
    let mut writer = client.try_clone()?;
    let mut rng = Rng::new();
    let mut side = None;
    let mut slowest = Duration::ZERO;
    for line in BufReader::new(client).lines() {
        let (moves, view): (bool, View) = serde_json::from_str(&line?)?;
        let clock = Instant::now();
        let mut own = if let Some(side) = side.take() {
            side
        } else {
            let seat = Seat::from_view(&view, &mut rng).ok_or("the card cannot take this game")?;
            Side::new(seat, settings, OpeningPlan::start(&view), rng.fork())
        };
        own.seat.watch(&view);
        if !moves {
            // The last move is still in the queue of the game.
            own.report.late += 1;
            writeln!(writer, "null")?;
            side = Some(own);
            continue;
        }
        let (answer, answered) = channel();
        requests.send(Request {
            side: own,
            view,
            answer,
        })?;
        let (mut own, attack) = answered.recv()?;
        own.seat.observer.moved(attack);
        writeln!(writer, "{}", serde_json::to_string(&attack)?)?;
        slowest = slowest.max(clock.elapsed());
        tracing::debug!(report = ?own.report, elapsed = ?clock.elapsed(), ?slowest, "answered");
        side = Some(own);
    }
    if let Some(side) = side {
        println!(
            "{}",
            json!({"report": side.report, "slowest_ms": slowest.as_millis()})
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn branch(menu: Vec<(Option<Attack>, f32)>) -> Branch {
        let start = Start::new(3, 1.0, 0.0);
        Branch {
            game: start.game,
            seats: start.seats,
            forced: None,
            guide: (0, Guide::Policy),
            next: Vec::new(),
            menu: Some(menu),
            luck: [0, 1].map(Rng::with_seed),
            growth: (0.0, 0.0),
            value: 0.0,
            trail: Vec::new(),
        }
    }

    #[test]
    fn a_menu_mixes_the_worlds_that_look_the_same() {
        let [a, b] = [1, 2].map(|end| {
            Some(Attack {
                start: 0,
                end,
                half: false,
            })
        });
        let games = [
            branch(vec![(a, 0.9), (b, 0.1)]),
            branch(vec![(None, 0.7), (b, 0.3)]),
        ];
        let found: Vec<_> = menu(&games, 2).iter().map(|fork| fork.0).collect();
        assert_eq!(found, [a, None]);
    }

    #[test]
    fn a_fork_only_gains_from_a_difference_between_next_moves() {
        let mut choice = Choice::new(None, 1.0);
        assert!(choice.fork_gain(0.03).abs() < 1e-6);
        choice.forks = vec![(None, 0.8, [4.0, 0.4]), (None, 0.2, [4.0, 0.4])];
        assert!(choice.fork_gain(0.03).abs() < 1e-6);
        choice.forks[1].2 = [4.0, 1.2];
        let gain = choice.fork_gain(0.03);
        // The likely move is worth 0.1, the other one 0.3 and their mix 0.14.
        assert!(gain > 0.15 && gain < 0.16, "{gain}");
    }

    #[test]
    fn choices_meet_the_same_worlds_and_forks_share_them() {
        let start = Start::new(5, 1.0, 0.0);
        let mut settings = Settings::parse("shares_luck=true").unwrap();
        settings.forks = 2;
        let mut side = Side::new(start.seats[0].clone(), settings, None, Rng::with_seed(1));
        let worlds: Vec<World> = (0..4)
            .map(|index| {
                let mut start = Start::new(5 + index, 1.0, 0.0);
                start.game.tick();
                World {
                    game: start.game,
                    seats: start.seats,
                }
            })
            .collect();
        let mut choices = [Choice::new(None, 0.5), Choice::new(None, 0.5)];
        choices[1].forks = vec![(None, 0.5, [0.0; 2]), (None, 0.5, [0.0; 2])];
        let mut branches = side.branches(&worlds, &choices);
        let mut draw = |index: usize| branches[index].luck[0].f32().to_bits();
        let draws: Vec<u32> = (0..8).map(&mut draw).collect();
        assert_eq!(draws[4..6], [draws[0]; 2]);
        assert_eq!(draws[6..8], [draws[1]; 2]);
        assert_ne!(draws[0], draws[1]);
    }
}
