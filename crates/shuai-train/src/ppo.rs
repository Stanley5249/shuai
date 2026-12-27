//! Trains with proximal policy optimization (PPO) on games between copies of one policy.
//!
//! Each tick needs a single forward pass for every seat. Rewards read the simulator's true
//! scores, but the policy only reads its own observations. Full maps start where the planned
//! opening ends, because the bot plays the same opening.

use std::error::Error;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use fastrand::Rng;
use parquet_derive::ParquetRecordWriter;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use shuai_net::{
    Answer, HORIZONS, Moves, Network, OpeningPlan, OpeningStep, PASS, RESOURCES, Strategy, Style,
    Thoughts, resources, tactical_move,
};
use shuai_sim::prelude::*;

use crate::bf16::Bf16;
use crate::curriculum::{Tier, build_game};
use crate::device::{
    BOARD_OUTPUTS, BOARDS, Batch, CHIPS, Dreams, HALF, HALVES, RIVAL_STRIDE, Stream, chip_of,
};
use crate::dream;
use crate::library::{self, Record, Script};
use crate::loss::{Economy, Lesson, Truth, sigmoid, softmax_in_place};
use crate::practice::recording::{GameLog, GameRecord, Recorder, Round};
use crate::practice::tick_with_moves;
use crate::save;
use crate::seat::Seat;
use crate::sparse::{Place, Sheet};
use crate::team::{Cores, Team, run_when_idle};

const TABLES: usize = BOARDS / 2;
const HALF_TABLES: usize = HALF / 2;
const AVERAGE_KEEP: f32 = 0.998;
const WARMUP_STEPS: f32 = 200.0;
const SAVE: usize = 10;
/// Turns at which a round reports the policy's land.
const GROWTH: [u32; 3] = [100, 150, 200];
/// Threads that plan the openings of the next games while the others play.
const PLANNERS: usize = 5;
/// Planned openings to choose from. New ones keep replacing others.
const SHELF: usize = 2048;
/// Cores that the team leaves to the threads of TTNN, which wait for the card, and to planners.
pub const SPARE_CORES: usize = 8;
/// Decisions that a thread grades at a time.
const GRADED: usize = 8;

/// What one run may change. `SHUAI_PPO="gamma=0.999,epochs=2"` overrides the defaults.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct Settings {
    /// Ticks that all games play between two learning rounds.
    ticks: usize,
    /// How often a round learns from each decision.
    epochs: usize,
    /// Percentage of decisions kept by absolute normalized advantage.
    #[serde(default = "all_decisions")]
    keep_percent: usize,
    gamma: f32,
    /// How far the advantage looks past the critic's estimate.
    lambda: f32,
    /// The largest change of a move's probability that still earns a gradient.
    clip: f32,
    entropy: f32,
    /// The critic's weight. Its gradient shares the trunk, so a large one harms the policy.
    value: f32,
    win: f32,
    /// The weight of predicting what the fog hides.
    truth: f32,
    /// How much a lead in land, army and cities counts next to a win.
    shaping: f32,
    rate: f32,
    grad_clip: f32,
    /// Multiplies the logits of the moves, which makes a flat first policy more decisive.
    sharpness: f32,
    /// Scales the share of small maps. A first policy that already wins full maps needs few.
    small_maps: f32,
    /// Ticks that the games play before the first round, so that they reach different stages.
    burn_in: usize,
    /// Rounds in which only the critic learns, because a random critic misleads the policy.
    /// The policy stays close to the one that played.
    critic_rounds: usize,
    /// The share of games against the hand-written strategy, which plays unlike the policy.
    /// PPO cannot learn from its moves.
    #[serde(default)]
    rival: f32,
    /// The share of games that the strategy plays against itself.
    #[serde(default)]
    lesson: f32,
    /// How strongly the policy imitates the moves of the strategy, or 0 to leave them out.
    #[serde(default)]
    imitate: f32,
    /// The share of the strategy's moves to imitate. Below `keep_percent=100` they come before
    /// the policy's own moves.
    #[serde(default = "a_quarter")]
    imitated: f32,
    /// The share of games that repeat a game of people from `SHUAI_HUMANS`.
    #[serde(default)]
    humans: f32,
    /// The share of every second table's games in which an earlier snapshot plays one seat.
    #[serde(default)]
    league: f32,
    /// The weight of predicting the economy, which only shapes what the trunk knows.
    #[serde(default)]
    economy: f32,
    /// The boards of each batch that learn to imagine, and for how many ticks.
    #[serde(default)]
    dreams: usize,
    #[serde(default)]
    dream_steps: usize,
    #[serde(default)]
    dream_policy: f32,
    #[serde(default)]
    dream_other: f32,
    #[serde(default)]
    dream_win: f32,
    /// The weight of agreeing with the critic at the position that followed.
    #[serde(default)]
    dream_critic: f32,
    /// The weight of matching the latent position that followed.
    #[serde(default)]
    dream_latent: f32,
    #[serde(default)]
    dream_board: f32,
    #[serde(default)]
    dream_economy: f32,
    /// Ends a short test after this round but keeps the schedule of the whole run.
    last_round: usize,
}

const fn a_quarter() -> f32 {
    0.25
}

const fn all_decisions() -> usize {
    100
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            ticks: 64,
            epochs: 1,
            keep_percent: all_decisions(),
            gamma: 1.0,
            lambda: 0.95,
            clip: 0.2,
            entropy: 0.003,
            value: 5.0,
            win: 5.0,
            truth: 0.05,
            shaping: 1.0,
            rate: 3e-5,
            grad_clip: 0.5,
            sharpness: 1.0,
            small_maps: 1.0,
            burn_in: 600,
            critic_rounds: 10,
            rival: 0.0,
            lesson: 0.0,
            imitate: 0.0,
            imitated: a_quarter(),
            humans: 0.0,
            league: 0.0,
            economy: 0.0,
            dreams: 0,
            dream_steps: 5,
            dream_policy: 0.1,
            dream_other: 0.5,
            dream_win: 2.0,
            dream_critic: 0.0,
            dream_latent: 0.0,
            dream_board: 2.0,
            dream_economy: 5.0,
            last_round: usize::MAX,
        }
    }
}

impl Settings {
    fn from_env() -> Result<Self, Box<dyn Error>> {
        let mut settings = serde_json::to_value(Self::default())?;
        if let Ok(text) = std::env::var("SHUAI_PPO") {
            for item in text.split(',').filter(|item| !item.is_empty()) {
                let (key, number) = item.split_once('=').ok_or("SHUAI_PPO needs key=number")?;
                let known = settings
                    .get_mut(key)
                    .ok_or_else(|| format!("unknown PPO setting {key}"))?;
                *known = serde_json::from_str(number)?;
            }
        }
        let settings: Self = serde_json::from_value(settings)?;
        if settings.ticks == 0 || settings.epochs == 0 {
            return Err("PPO needs at least one tick and one epoch".into());
        }
        if !matches!(settings.keep_percent, 25 | 50 | 100)
            || !settings.ticks.is_multiple_of(100 / settings.keep_percent)
        {
            return Err("keep_percent must be 25, 50 or 100 and retain whole batches".into());
        }
        Ok(settings)
    }

    fn dreams(&self) -> Option<Dreams> {
        (self.dreams > 0).then_some(Dreams {
            steps: self.dream_steps,
            boards: self.dreams,
            latent: self.dream_latent,
        })
    }

    fn dream_weights(&self) -> dream::Weights {
        dream::Weights {
            policy: self.dream_policy,
            other: self.dream_other,
            win: self.dream_win,
            critic: self.dream_critic,
            board: self.dream_board,
            economy: self.dream_economy,
            blind: 0.5,
        }
    }

    /// Rewards a step between two potentials. A finished game has none, so that the sum over a
    /// game only depends on its start and shaping cannot change which play is best.
    fn shape(&self, before: f32, after: f32) -> f32 {
        self.shaping * (self.gamma * after - before)
    }
}

/// A game at the first decision that the network has to make.
pub struct Start {
    seed: u64,
    setup: Setup,
    log: Option<GameLog>,
    tier: Tier,
    pub game: Game,
    homes: [usize; 2],

    pub seats: [Seat; 2],
    pub limit: u32,
    /// The game of people that this one repeats.
    script: Option<Script>,
}

impl Start {
    /// Repeats a game of people from its first turn.
    fn repeat(library: &[Arc<Record>], rng: &mut Rng) -> Self {
        let script = Script::pick(library, rng);
        let setup = script.setup().clone();
        let game = Game::new(&setup).expect("the library plays its games");
        Self {
            seed: 0,
            log: None,
            tier: Tier::Full,
            homes: [setup.generals[0], setup.generals[1]],
            seats: [0, 1].map(|player| Seat::new(&game, player, rng)),
            limit: script.turns(),
            script: Some(script),
            setup,
            game,
        }
    }

    pub fn new(seed: u64, progress: f32, small_maps: f32) -> Self {
        let mut rng = Rng::with_seed(seed);
        let tier = pick_tier(progress, small_maps, &mut rng);
        let (setup, _, mut game, homes, limit) = build_game(tier, &mut rng);
        let mut seats = [0, 1].map(|player| Seat::new(&game, player, &mut rng));
        if tier == Tier::Full {
            // Some games leave the plan early, because contact can interrupt it in play too.
            let end = if rng.f32() < 0.85 {
                u32::MAX
            } else {
                rng.u32(0..50)
            };
            play_opening(&mut game, &mut seats, end);
        }
        Self {
            tier,

            seed,
            setup,
            log: None,
            game,
            homes,
            seats,
            limit,
            script: None,
        }
    }

    /// Starts the same game once more.
    fn again(&self) -> Self {
        Self {
            seed: self.seed,
            setup: self.setup.clone(),
            log: None,
            tier: self.tier,
            game: self.game.clone(),
            homes: self.homes,
            seats: self.seats.clone(),
            limit: self.limit,
            script: None,
        }
    }

    /// Measures the lead of player 0 in land, army and cities.
    fn potential(&self) -> f32 {
        let mut land = [1.0_f32; 2];
        let mut army = [1.0_f32; 2];
        for score in self.game.scores() {
            land[score.player] += score.land as f32;
            army[score.player] += score.army as f32;
        }
        let mut cities = [1.0_f32; 2];
        for city in self.setup.cities.iter().map(|c| c.tile) {
            if let Some(owner) = self.game.owner(city) {
                cities[owner] += 1.0;
            }
        }
        let lead = |[mine, theirs]: [f32; 2]| ((mine / theirs).log10()).clamp(-1.0, 1.0);
        0.3 * lead(land) + 0.3 * lead(army) + 0.4 * lead(cities)
    }
}

/// Starts with small maps, where random moves already meet and capture generals.
fn pick_tier(progress: f32, small_maps: f32, rng: &mut Rng) -> Tier {
    let (tactical, medium) = if progress < 0.05 {
        (0.40, 0.35)
    } else if progress < 0.15 {
        (0.20, 0.30)
    } else {
        (0.05, 0.10)
    };
    let (tactical, medium) = (small_maps * tactical, small_maps * medium);
    let roll = rng.f32();
    if roll < tactical {
        Tier::Tactical
    } else if roll < tactical + medium {
        Tier::Medium
    } else {
        Tier::Full
    }
}

fn play_opening(game: &mut Game, seats: &mut [Seat; 2], end: u32) {
    let mut plans = [0, 1].map(|player| OpeningPlan::start(&game.view(player, false)));
    while game.turn() < end {
        let mut moves = [None; 2];
        for (player, plan) in plans.iter_mut().enumerate() {
            let Some(plan) = plan else { return };
            match plan.step(&game.view(player, false)) {
                OpeningStep::Move(attack) => moves[player] = Some(attack),
                OpeningStep::Wait => {}
                OpeningStep::Done => return,
            }
        }
        let executed = tick_with_moves(game, moves);
        for (seat, attack) in seats.iter_mut().zip(executed) {
            seat.observer.moved(attack);
            seat.update(game);
        }
    }
}

struct Table {
    now: Start,
    rng: Rng,
    potential: f32,
    /// Land of the policy's seats at the turns of [`GROWTH`], and how many seats that sums.
    growth: [[f32; 2]; GROWTH.len()],
    /// The seats that the hand-written strategy plays in this game.
    strategies: [Option<Strategy>; 2],
    /// Whether the rival answers for the last seat at this table, and whether it plays this game.
    has_rival: bool,
    meets_rival: bool,
}

impl Table {
    fn new(planners: &Planners, settings: Settings, has_rival: bool, mut rng: Rng) -> Self {
        let now = planners.next(settings, &mut rng);
        let meets_rival = has_rival && now.script.is_none() && rng.f32() < settings.league;
        Self {
            strategies: now.strategies(settings, meets_rival, &mut rng),
            has_rival,
            meets_rival,
            potential: now.potential(),
            growth: Default::default(),
            now,
            rng,
        }
    }

    /// Writes what both seats see before their next moves. `table` counts within the half.
    fn show(&self, table: usize, sheet: &Sheet<'_>) -> [Place; 2] {
        [0, 1].map(|seat| sheet.add(2 * table + seat, &self.now.seats[seat].observer))
    }

    fn restart(&mut self, planners: &Planners, settings: Settings) {
        self.now = planners.next(settings, &mut self.rng);
        self.potential = self.now.potential();
        self.growth = Default::default();
        self.meets_rival =
            self.has_rival && self.now.script.is_none() && self.rng.f32() < settings.league;
        self.strategies = (self.now).strategies(settings, self.meets_rival, &mut self.rng);
    }
}

impl Start {
    fn strategies(
        &self,
        settings: Settings,
        meets_rival: bool,
        rng: &mut Rng,
    ) -> [Option<Strategy>; 2] {
        if self.script.is_some() || meets_rival {
            [None, None]
        } else {
            pick_strategies(settings, rng)
        }
    }
}

fn pick_strategies(settings: Settings, rng: &mut Rng) -> [Option<Strategy>; 2] {
    let roll = rng.f32();
    let rival = rng.usize(0..2);
    [0, 1].map(|player| {
        let is_played =
            roll < settings.lesson || player == rival && roll < settings.lesson + settings.rival;
        is_played.then(|| Strategy::new(pick_style(rng)))
    })
}

/// Draws how a rival plays, so that beating one style is not enough.
fn pick_style(rng: &mut Rng) -> Style {
    let mut between = |least: f32, most: f32| least + rng.f32() * (most - least);
    Style {
        patience: between(0.6, 2.0),
        caution: between(0.5, 2.5),
        growth: between(0.7, 2.2),
        reach: between(0.7, 2.0),
        cities: between(0.0, 2.0),
        // A part of the rivals never does these.
        watch: between(-8.0, 24.0).max(0.0),
        strike: between(-15.0, 35.0).max(0.0),
    }
}

/// Threads that keep a shelf of games past their planned opening.
///
/// Planning takes longer than some rounds, so a table takes any game from the shelf instead of
/// waiting. A game that comes twice still goes another way, because the policy samples.
struct Planners {
    library: Vec<Arc<Record>>,
    shelf: Arc<Shelf>,
    threads: Vec<JoinHandle<()>>,
}

struct Shelf {
    starts: Mutex<Vec<Arc<Start>>>,
    /// The bits of how far the run is, from 0 to 1.
    progress: AtomicU32,
    is_over: AtomicBool,
}

impl Planners {
    fn start(library: Vec<Arc<Record>>, progress: f32, small_maps: f32, rng: &mut Rng) -> Self {
        let seeds: Vec<u64> = (0..TABLES).map(|_| rng.u64(..)).collect();
        let starts = (seeds.into_par_iter())
            .map(|seed| Arc::new(Start::new(seed, progress, small_maps)))
            .collect();
        let shelf = Arc::new(Shelf {
            starts: Mutex::new(starts),
            progress: AtomicU32::new(progress.to_bits()),
            is_over: AtomicBool::new(false),
        });
        let threads = (0..PLANNERS)
            .map(|_| {
                let (shelf, rng) = (Arc::clone(&shelf), rng.fork());
                std::thread::spawn(move || {
                    run_when_idle();
                    shelf.fill(small_maps, rng);
                })
            })
            .collect();
        Self {
            library,
            shelf,
            threads,
        }
    }

    fn next(&self, settings: Settings, rng: &mut Rng) -> Start {
        if !self.library.is_empty() && rng.f32() < settings.humans {
            Start::repeat(&self.library, rng)
        } else {
            self.take(rng)
        }
    }

    fn take(&self, rng: &mut Rng) -> Start {
        let start = {
            let starts = self.shelf.starts.lock().expect("no planner panics");
            Arc::clone(&starts[rng.usize(..starts.len())])
        };
        start.again()
    }

    fn set_progress(&self, progress: f32) {
        (self.shelf.progress).store(progress.to_bits(), Ordering::Relaxed);
    }
}

impl Shelf {
    fn fill(&self, small_maps: f32, mut rng: Rng) {
        let mut place = rng.usize(..SHELF);
        while !self.is_over.load(Ordering::Relaxed) {
            let progress = f32::from_bits(self.progress.load(Ordering::Relaxed));
            let start = Arc::new(Start::new(rng.u64(..), progress, small_maps));
            let mut starts = self.starts.lock().expect("no planner panics");
            if starts.len() < SHELF {
                starts.push(start);
            } else {
                starts[place] = start;
                place = (place + 1) % SHELF;
            }
        }
    }
}

impl Drop for Planners {
    fn drop(&mut self) {
        self.shelf.is_over.store(true, Ordering::Relaxed);
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

/// Who made a decision, which tells what it can teach.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Policy,
    /// The hand-written strategy, whose move the policy imitates.
    Teacher,
    /// The hand-written strategy, without a lesson.
    Rival,
}

/// One decision, with what the critic thought of it.
pub struct Decision {
    pub actions: Vec<u16>,
    pub choice: usize,
    /// The chance of each action when it was played.
    pub chances: Vec<f32>,
    pub truth: Truth,
    turn: u32,
    /// The moves of both players on the seat's board, even if they did not come from the policy.
    own_action: usize,
    pub other_action: Option<usize>,
    /// The slot and scaled army of each owned tile. The opponent's are negative.
    pub board: Vec<(u16, f32)>,
    /// The resources before the tick, and what the network expected of their future.
    pub economy: [f32; RESOURCES],
    pub expected: Economy,
    pub economy_target: Economy,
    value: f32,
    win: f32,
    /// The shaped reward of the tick and the reward of its result.
    rewards: [f32; 2],
    pub is_last: bool,
    pub source: Source,
    advantage: f32,
    pub value_target: f32,
    pub win_target: f32,
}

impl Decision {
    /// Returns what both players did, or only the own move for a dream that is `blind`.
    pub fn moves(&self, blind: bool) -> Moves {
        Moves {
            own: self.own_action,
            other: self.other_action.filter(|_| !blind),
            turn: self.turn,
        }
    }

    /// Returns the chance of winning that the critic saw.
    pub fn win_chance(&self) -> f32 {
        f32::midpoint(self.win, 1.0)
    }

    /// Returns the chance of having won after the last tick of a game, if somebody did.
    pub fn result(&self) -> Option<f32> {
        (self.rewards[1] != 0.0).then_some(f32::midpoint(self.rewards[1], 1.0))
    }
}

#[derive(Default, Clone, Copy)]
struct Tally {
    /// Games against the rival, and how many of them the policy won.
    rival: [usize; 2],
    decided: usize,
    open: usize,
    ticks: u64,
}

#[derive(Default)]
struct Rollout {
    growth: [[f32; 2]; GROWTH.len()],
    tally: [Tally; 3],
    /// Games against earlier snapshots, and how many of them the policy won.
    league: [usize; 2],
    games: Vec<GameRecord>,
    recording: bool,
    timing: Option<PlayTiming>,
}

#[derive(Default)]
struct PlayTiming {
    answer: Duration,
    simulate: Duration,
}

#[derive(ParquetRecordWriter)]
struct PpoUpdate {
    round_id: usize,
    optimizer_step: usize,
    epoch: usize,
    learning_rate: f32,
    gradient_norm: f32,
    grad_clip: f32,
    samples: f32,
    policy_loss: f32,
    entropy: f32,
    uniform_entropy: f32,
    kl: f32,
    ratio_outside_clip: f32,
    value_mse: f32,
    win_mse: f32,
    hidden_samples: usize,
    policy_logit_span: f32,
    policy_grad_rms: f32,
    hidden_nll_sum: f32,
    critic_only: bool,
    learn_ms: f32,
    grade_ms: f32,
    step_ms: f32,
}

/// Averages over the decisions of a round.
#[derive(Default, Clone, Copy)]
struct Score {
    boards: f32,
    /// Decisions to imitate, and the sum of the policy's chances for them.
    taught: f32,
    taught_chance: f32,
    policy_loss: f32,
    kl: f32,
    clipped: f32,
    entropy: f32,
    /// The entropy of picking any legal action with equal chance.
    uniform_entropy: f32,
    value_error: f32,
    win_error: f32,
    /// The error of the predicted economy over each horizon, and of expecting no change.
    economy_error: [f32; HORIZONS.len()],
    still_error: [f32; HORIZONS.len()],
    hidden: usize,
    logit_span: f32,
    policy_gradient_sq: f32,
    hidden_nll: f32,
}

impl Score {
    fn plus(self, other: Self) -> Self {
        Self {
            boards: self.boards + other.boards,
            taught: self.taught + other.taught,
            taught_chance: self.taught_chance + other.taught_chance,
            policy_loss: self.policy_loss + other.policy_loss,
            kl: self.kl + other.kl,
            clipped: self.clipped + other.clipped,
            entropy: self.entropy + other.entropy,
            uniform_entropy: self.uniform_entropy + other.uniform_entropy,
            value_error: self.value_error + other.value_error,
            win_error: self.win_error + other.win_error,
            economy_error: std::array::from_fn(|i| self.economy_error[i] + other.economy_error[i]),
            still_error: std::array::from_fn(|i| self.still_error[i] + other.still_error[i]),
            hidden: self.hidden + other.hidden,
            logit_span: self.logit_span + other.logit_span,
            policy_gradient_sq: self.policy_gradient_sq + other.policy_gradient_sq,
            hidden_nll: self.hidden_nll + other.hidden_nll,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Progress {
    seed: u64,
    rounds: usize,
    round: usize,
    updates: usize,
    shape: [usize; 5],
    settings: Settings,
}

enum RecordJob {
    Metrics(serde_json::Value),
    Gradients {
        round: usize,
        step: usize,
        rows: Vec<crate::device::MatrixGradient>,
        line: serde_json::Value,
    },
    Publish {
        round: Round,
        batches: Vec<PpoUpdate>,
        games: Vec<GameRecord>,
        line: serde_json::Value,
    },
    Flush(SyncSender<()>),
}

struct BackgroundRecorder {
    run_id: String,
    attempt_id: usize,
    sender: Option<SyncSender<RecordJob>>,
    handle: Option<JoinHandle<()>>,
}

impl BackgroundRecorder {
    fn start(mut recorder: Recorder) -> Self {
        let run_id = recorder.run_id.clone();
        let attempt_id = recorder.attempt_id;
        let (sender, receiver) = sync_channel::<RecordJob>(8);
        let handle = std::thread::spawn(move || {
            let mut active = true;
            for job in receiver {
                match job {
                    RecordJob::Metrics(line) => {
                        if active {
                            recorder.log_metrics(&line);
                        }
                    }
                    RecordJob::Gradients {
                        round,
                        step,
                        rows,
                        line,
                    } => {
                        if active {
                            recorder.log_metrics(&line);
                            recorder.record_gradients(round, step, rows);
                        }
                    }
                    RecordJob::Publish {
                        round,
                        batches,
                        games,
                        line,
                    } => {
                        if active {
                            if let Err(error) = recorder.publish_round(&round, &batches, games) {
                                eprintln!("recording stopped at round {}: {error}", round.id);
                                active = false;
                            } else {
                                recorder.log_metrics(&line);
                            }
                        }
                    }
                    RecordJob::Flush(done) => {
                        let _ = done.send(());
                    }
                }
            }
        });
        Self {
            run_id,
            attempt_id,
            sender: Some(sender),
            handle: Some(handle),
        }
    }

    fn send(&self, job: RecordJob) {
        if let Some(sender) = &self.sender {
            let _ = sender.send(job);
        }
    }

    fn flush(&self) {
        if let Some(sender) = &self.sender {
            let (tx, rx) = sync_channel(1);
            if sender.send(RecordJob::Flush(tx)).is_ok() {
                let _ = rx.recv();
            }
        }
    }
}

impl Drop for BackgroundRecorder {
    fn drop(&mut self) {
        self.sender = None;
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Trains from `first` for a fixed number of rounds.
///
/// `SHUAI_CHECKPOINT` stores the optimizer. A run that resumes from it with `SHUAI_RESUME`
/// keeps its schedule but starts new games. `SHUAI_RECORD` receives Parquet rounds and `metrics.jsonl`.
#[expect(clippy::too_many_lines, reason = "keeps the training loop together")]
pub fn train(
    python: &str,
    first: &Network,
    output: &Path,
    rounds: NonZeroUsize,
    mut rng: Rng,
) -> Result<(), Box<dyn Error>> {
    let settings = Settings::from_env()?;
    let path = |name: &str| std::env::var_os(name).map(PathBuf::from);
    let (checkpoint, resume) = (path("SHUAI_CHECKPOINT"), path("SHUAI_RESUME"));
    let (snapshots, record) = (path("SHUAI_SNAPSHOTS"), path("SHUAI_RECORD"));
    for folder in [&snapshots, &record].into_iter().flatten() {
        fs::create_dir_all(folder)?;
    }
    let gradient_interval =
        std::env::var("SHUAI_GRADIENT_INTERVAL").map_or(Ok(64_usize), |value| value.parse())?;
    let shape = first.shape();
    let mut state = Progress {
        seed: rng.get_seed(),
        rounds: rounds.get(),
        round: 0,
        updates: 0,
        shape: [
            shape.width,
            shape.layers,
            shape.heads,
            shape.hidden,
            shape.dynamics,
        ],
        settings,
    };
    let cores = Cores::split(SPARE_CORES);
    cores.leave_team();
    let mut stream = Stream::start(
        python,
        shape,
        first.weights(),
        settings.ticks,
        settings.dreams(),
        settings.league > 0.0,
    )?;
    if let Some(path) = &resume {
        let saved: Progress = serde_json::from_slice(&fs::read(schedule_path(path))?)?;
        if saved.shape != state.shape || saved.rounds != state.rounds || saved.seed != state.seed {
            return Err("resume with the original seed, shape and total rounds".into());
        }
        state = Progress { settings, ..saved };
        state.updates = stream.device().load_checkpoint(path)?;
        rng = Rng::with_seed(state.seed ^ state.round as u64);
    } else {
        stream
            .device()
            .init_optimizer(first.weights(), AVERAGE_KEEP)?;
    }
    let recorder = record
        .map(|root| {
            let config = json!({"schema": 2, "trainer": "ppo", "seed": state.seed, "rounds": state.rounds,
                "shape": state.shape, "tables": TABLES});
            if state.round == 0 && root.join("metrics.jsonl").exists() {
                return Err("choose a fresh SHUAI_RECORD directory for PPO".into());
            }
            Recorder::open(root, state.round + 1, &config).map(BackgroundRecorder::start)
        })
        .transpose()?;
    if let Some(writer) = &recorder {
        writer.send(RecordJob::Metrics(json!({
            "run": &state,
            "run_id": writer.run_id,
            "attempt_id": writer.attempt_id,
        })));
    }

    let begin = state.round as f32 / state.rounds as f32;
    let library = match path("SHUAI_HUMANS") {
        Some(folder) if settings.humans > 0.0 => library::read(&folder)?,
        _ => Vec::new(),
    };
    let planners = Planners::start(library, begin, settings.small_maps, &mut rng);
    let rngs: Vec<Rng> = (0..TABLES).map(|_| rng.fork()).collect();
    let mut tables: Vec<Table> = (rngs.into_par_iter().enumerate())
        .map(|(index, rng)| {
            let has_rival = (2 * index + 2).is_multiple_of(RIVAL_STRIDE);
            Table::new(&planners, settings, has_rival, rng)
        })
        .collect();
    let mut team = Team::on(&cores);
    let mut league = League::open(snapshots.as_deref(), state.round, first)?;
    if settings.league > 0.0 {
        stream.load_rival(league.pick(&mut rng))?;
    }
    play(
        &mut stream,
        &mut team,
        &mut tables,
        &planners,
        settings,
        settings.burn_in,
        &mut Rollout::default(),
    )?;
    let profile = std::env::var("SHUAI_PROFILE").as_deref() == Ok("1");
    let started = Instant::now();
    let last_round = state.rounds.min(settings.last_round);
    while state.round < last_round {
        let progress = state.round as f32 / state.rounds as f32;
        planners.set_progress(progress);
        if settings.league > 0.0 && state.round.is_multiple_of(League::ROUNDS) {
            stream.load_rival(league.pick(&mut rng))?;
        }
        state.round += 1;
        let clock = Instant::now();
        let _span = recorder.as_ref().map(|writer| {
            stream.device().trace_round(&writer.run_id, writer.attempt_id, state.round);
            tracing::info_span!("ppo", run_id=%writer.run_id, attempt_id=writer.attempt_id, round_id=state.round).entered()
        });
        let mut rollout = Rollout {
            recording: recorder.is_some(),
            timing: profile.then(PlayTiming::default),
            ..Rollout::default()
        };
        let mut batches = Vec::new();
        let (mut decisions, last) = play(
            &mut stream,
            &mut team,
            &mut tables,
            &planners,
            settings,
            settings.ticks,
            &mut rollout,
        )?;
        if let Some(timing) = &rollout.timing {
            eprintln!(
                "[ppo {}] answer={:?} simulate+encode={:?}",
                state.round, timing.answer, timing.simulate
            );
        }
        let teaches_policy = state.round > settings.critic_rounds;
        judge(&mut decisions, &last, settings);
        let played = clock.elapsed().as_secs_f32();

        let decisions: Vec<Decision> = decisions.into_iter().flatten().collect();
        let (mean, deviation) = spread(&decisions);
        let grader = Grader {
            settings,
            teaches_policy,
            mean,
            deviation,
        };
        let mut pools = training_pools(&decisions, mean, deviation, settings.keep_percent);
        let mut total = Score::default();
        let mut dreamt = vec![dream::Score::default(); settings.dream_steps + 1];
        let mut norms = 0.0;
        let mut first_kl = None;
        let before = state.updates;
        for epoch in 1..=settings.epochs {
            let order = batches_of(&mut pools, &mut rng);
            stream.set_order(&order);
            if let Some(room) = stream.dream_plan() {
                let batches = order.len() / BOARDS;
                let blind = settings.dream_weights().blind;
                dream::plan(&mut team, &decisions, batches, blind, &mut rng, room);
            }
            let batches_in_order = order.as_chunks::<BOARDS>().0;
            for (index, batch) in batches_in_order.iter().enumerate() {
                if index == 0 {
                    stream.device().trace_update(state.updates + 1);
                    stream.learn(index)?;
                }
                let mut part = Score::default();
                let (mut waited, mut grading) = (Duration::ZERO, Duration::ZERO);
                for (half, wanted) in batch.as_chunks::<HALF>().0.iter().enumerate() {
                    let clock = Instant::now();
                    stream.wait()?;
                    waited += clock.elapsed();
                    let clock = Instant::now();
                    part =
                        part.plus(grader.grade(&mut team, &decisions, wanted, stream.batch(half)));
                    stream.backward(half)?;
                    grading += clock.elapsed();
                }
                if settings.dreams > 0 {
                    let clock = Instant::now();
                    stream.wait()?;
                    waited += clock.elapsed();
                    let clock = Instant::now();
                    if let Some((starts, Batch { outputs, slopes })) = stream.dream(index) {
                        let how = (settings.dream_weights(), settings.sharpness);
                        let steps = settings.dream_steps;
                        let scores = dream::grade(
                            &mut team, &decisions, starts, steps, how, outputs, slopes,
                        );
                        for (sum, one) in dreamt.iter_mut().zip(scores) {
                            *sum = sum.plus(one);
                        }
                    }
                    stream.backward(HALVES)?;
                    grading += clock.elapsed();
                }
                total = total.plus(part);
                first_kl.get_or_insert(part.kl / part.boards);
                state.updates += 1;
                let warmup = (state.updates as f32 / WARMUP_STEPS).min(1.0);
                let fall = 0.1 + 0.9 * (0.5 + 0.5 * (std::f32::consts::PI * progress).cos());
                let sample = recorder.is_some()
                    && gradient_interval != 0
                    && state.updates.is_multiple_of(gradient_interval);
                let learning_rate = settings.rate * warmup * fall;
                let stepping = Instant::now();
                stream.update(learning_rate, settings.grad_clip, AVERAGE_KEEP, sample)?;
                // The card starts the next batch without waiting for the host to read the norm.
                if index + 1 < batches_in_order.len() {
                    stream.device().trace_update(state.updates + 1);
                    stream.learn(index + 1)?;
                }
                let (norm, rows) = stream.norm(sample)?;
                if !norm.is_finite() {
                    return Err(format!("gradient norm {norm} in round {}", state.round).into());
                }
                norms += norm;
                if let Some(writer) = &recorder {
                    tracing::debug!(
                        optimizer_step = state.updates,
                        epoch,
                        gradient_norm = norm,
                        learning_rate,
                        "optimizer update"
                    );
                    batches.push(PpoUpdate {
                        round_id: state.round,
                        optimizer_step: state.updates,
                        epoch,
                        learning_rate,
                        gradient_norm: norm,
                        grad_clip: settings.grad_clip,
                        samples: part.boards,
                        policy_loss: part.policy_loss / part.boards,
                        entropy: part.entropy / part.boards,
                        uniform_entropy: part.uniform_entropy / part.boards,
                        kl: part.kl / part.boards,
                        ratio_outside_clip: part.clipped / part.boards,
                        value_mse: part.value_error / part.boards,
                        win_mse: part.win_error / part.boards,
                        hidden_samples: part.hidden,
                        policy_logit_span: part.logit_span / part.boards,
                        policy_grad_rms: (part.policy_gradient_sq / part.boards).sqrt(),
                        hidden_nll_sum: part.hidden_nll,
                        critic_only: !teaches_policy,
                        learn_ms: waited.as_secs_f32() * 1000.0,
                        grade_ms: grading.as_secs_f32() * 1000.0,
                        step_ms: stepping.elapsed().as_secs_f32() * 1000.0,
                    });
                    if sample {
                        let line = json!({"round": state.round, "step": state.updates, "gradients": rows,
                            "run_id": writer.run_id, "attempt_id": writer.attempt_id});
                        writer.send(RecordJob::Gradients {
                            round: state.round,
                            step: state.updates,
                            rows,
                            line,
                        });
                    }
                }
            }
        }

        let updates = (state.updates - before) as f32;
        let mean_of = |sum: f32| sum / total.boards.max(1.0);
        let games = |tier: Tier| {
            let one = rollout.tally[tier as usize];
            let ticks = one.ticks.checked_div(one.decided as u64).unwrap_or(0);
            json!({"decided": one.decided, "open": one.open, "ticks": ticks,
                "rival_games": one.rival[0], "rival_beaten": one.rival[1]})
        };
        stream.device().end_round();
        let learned = clock.elapsed().as_secs_f32() - played;
        let value_explained = explained(&decisions);
        let line = json!({
            "run_id": recorder.as_ref().map(|w| &w.run_id),
            "attempt_id": recorder.as_ref().map(|w| w.attempt_id),
            "round": state.round,
            "seconds": started.elapsed().as_secs_f32(),
            "played_s": played,
            "learned_s": learned,
            "updates": updates,
            "step": state.updates,
            "policy_loss": mean_of(total.policy_loss),
            "kl": mean_of(total.kl),
            "first_kl": first_kl,
            "clipped": mean_of(total.clipped),
            "entropy": mean_of(total.entropy),
            "uniform_entropy": mean_of(total.uniform_entropy),
            "value_mse": mean_of(total.value_error),
            "win_mse": mean_of(total.win_error),
            "economy_mse": total.economy_error.map(mean_of),
            "still_economy_mse": total.still_error.map(mean_of),
            "dream": dreamt.iter().map(|one| one.show()).collect::<Vec<_>>(),
            "hidden_nll": total.hidden_nll / total.hidden.max(1) as f32,
            "advantage_deviation": deviation,
            "value_explained": value_explained,
            "land": rollout.growth.map(|[land, seats]| land / seats.max(1.0)),
            "taught_chance": total.taught_chance / total.taught.max(1.0),
            "gradient_norm": norms / updates.max(1.0),
            "tactical": games(Tier::Tactical),
            "medium": games(Tier::Medium),
            "full": games(Tier::Full),
            "league": {"rival_round": league.now, "games": rollout.league[0], "won": rollout.league[1]},
        });
        println!("{line}");
        if let Some(writer) = &recorder {
            let round = Round {
                id: state.round,
                played_s: played,
                learned_s: learned,
                environment_steps: TABLES * settings.ticks,
                buffer_games: 0,
                value_explained: Some(value_explained),
                advantage_deviation: Some(deviation),
            };
            writer.send(RecordJob::Publish {
                round,
                batches,
                games: rollout.games,
                line,
            });
        }

        if state.round.is_multiple_of(SAVE) || state.round == last_round {
            if let Some(writer) = &recorder {
                writer.flush();
            }
            let average = stream.device().export_average()?.to_vec();
            save(output, shape, &average)?;
            if state.round.is_multiple_of(5 * SAVE) {
                league.past.push((state.round, average.clone()));
            }
            if let Some(folder) = &snapshots
                && (state.round.is_multiple_of(5 * SAVE) || state.round == last_round)
            {
                let path = folder.join(format!("round-{:05}.safetensors", state.round));
                save(&path, shape, &average)?;
            }
            if let Some(path) = &checkpoint {
                stream.device().save_checkpoint(path)?;
                fs::write(schedule_path(path), serde_json::to_vec(&state)?)?;
            }
        }
        if profile {
            eprintln!("[ppo {}] through save={:?}", state.round, clock.elapsed());
        }
    }
    drop(recorder);
    Ok(())
}

fn schedule_path(checkpoint: &Path) -> PathBuf {
    checkpoint.with_extension("schedule.json")
}

/// The snapshots of a run that its policy keeps playing, so that it does not forget how to beat
/// what it beat before.
struct League {
    past: Vec<(usize, Vec<f32>)>,
    /// Frozen networks from `SHUAI_LEAGUE`, which may play in other ways than this run.
    guests: Vec<(String, Vec<f32>)>,
    /// The round of the snapshot that plays, or the name of the guest.
    now: serde_json::Value,
}

impl League {
    /// Rounds that a snapshot plays before another one takes its seats.
    const ROUNDS: usize = 10;

    fn open(folder: Option<&Path>, round: usize, first: &Network) -> Result<Self, Box<dyn Error>> {
        let mut past = vec![(0, first.weights().to_vec())];
        for number in (5 * SAVE..=round).step_by(5 * SAVE) {
            if let Some(folder) = folder
                && let Ok(file) = fs::read(folder.join(format!("round-{number:05}.safetensors")))
            {
                past.push((number, Network::decode(&file)?.weights().to_vec()));
            }
        }
        let mut guests = Vec::new();
        if let Some(folder) = std::env::var_os("SHUAI_LEAGUE") {
            let mut paths = (fs::read_dir(folder)?)
                .map(|file| file.map(|file| file.path()))
                .collect::<Result<Vec<_>, _>>()?;
            paths.sort();
            for path in paths {
                let mut guest = Network::decode(&fs::read(&path)?)?;
                if guest.shape().dynamics == 0 {
                    // It only plays, so its dynamics do not matter.
                    guest = guest.with_dynamics(first.shape().dynamics, &mut Rng::new());
                }
                if guest.shape() != first.shape() {
                    return Err(format!("{} has another shape", path.display()).into());
                }
                let name = path.file_stem().unwrap_or_default().to_string_lossy();
                guests.push((name.into_owned(), guest.weights().to_vec()));
            }
        }
        Ok(Self {
            past,
            guests,
            now: 0.into(),
        })
    }

    /// Takes a guest a third of the time, and otherwise any snapshot or a late one with equal
    /// chance.
    fn pick(&mut self, rng: &mut Rng) -> &[f32] {
        if !self.guests.is_empty() && rng.usize(..3) == 0 {
            let (name, weights) = &self.guests[rng.usize(..self.guests.len())];
            self.now = name.as_str().into();
            return weights;
        }
        let count = self.past.len();
        let least = if rng.bool() { 0 } else { count * 3 / 4 };
        let (round, weights) = &self.past[rng.usize(least..count)];
        self.now = (*round).into();
        weights
    }
}

type Played = (Vec<Vec<Decision>>, Vec<([f32; 2], Economy)>);

/// Plays `ticks` ticks of all games.
///
/// Returns the decisions of each tick, and the critic's estimates for the positions after them.
/// While the card answers one half of the games, the host moves the other half.
fn play(
    stream: &mut Stream,
    team: &mut Team,
    tables: &mut [Table],
    planners: &Planners,
    settings: Settings,
    ticks: usize,
    rollout: &mut Rollout,
) -> Result<Played, Box<dyn Error>> {
    let slot = |tick: usize| {
        // The ticks before the first round only need a place to run from.
        if tick == ticks {
            settings.ticks
        } else {
            tick % settings.ticks
        }
    };
    for (half, tables) in tables
        .as_chunks_mut::<HALF_TABLES>()
        .0
        .iter_mut()
        .enumerate()
    {
        let (_, sheet) = stream.turn(half);
        let places = team.map(tables.iter_mut().enumerate(), |(index, table)| {
            table.show(index, &sheet)
        });
        stream.play(slot(0), half, places.as_flattened())?;
    }
    let mut rounds = Vec::with_capacity(ticks);
    for tick in 0..ticks {
        let mut decisions = Vec::with_capacity(BOARDS);
        let (halves, _) = tables.as_chunks_mut::<HALF_TABLES>();
        for (half, tables) in halves.iter_mut().enumerate() {
            let start = Instant::now();
            stream.wait()?;
            if settings.league > 0.0 {
                // Every second table has a seat for the rival.
                let seats = tables.iter().skip(1).step_by(2);
                stream.take_rival(half, seats.map(|table| table.meets_rival));
            }
            let answered = Instant::now();
            let (outputs, sheet) = stream.turn(half);
            let outputs = outputs.as_chunks::<{ 2 * BOARD_OUTPUTS }>().0;
            let games = tables.iter_mut().zip(outputs).enumerate();
            let played = team.map(games, |(index, (table, outputs))| {
                let (pair, finish) =
                    play_table(table, outputs, planners, settings, rollout.recording);
                (pair, finish, table.show(index, &sheet))
            });
            let places: Vec<[Place; 2]> = played.iter().map(|&(_, _, places)| places).collect();
            stream.play(slot(tick + 1), half, places.as_flattened())?;
            for (pair, finish, _) in played {
                decisions.extend(pair);
                if let Some(finish) = finish {
                    rollout.finish(finish);
                }
            }
            if let Some(timing) = &mut rollout.timing {
                timing.answer += answered - start;
                timing.simulate += answered.elapsed();
            }
        }
        rounds.push(decisions);
    }
    let mut last = Vec::with_capacity(BOARDS);
    for half in 0..HALVES {
        stream.wait()?;
        let tables = &tables[half * HALF_TABLES..][..HALF_TABLES];
        let present = tables.iter().flat_map(|table| {
            let (lands, armies) = count_resources(&table.now.game);
            [0, 1].map(|player| {
                resources(
                    [lands[player], lands[1 - player]],
                    [armies[player], armies[1 - player]],
                )
            })
        });
        last.extend(
            stream
                .turn(half)
                .0
                .as_chunks::<BOARD_OUTPUTS>()
                .0
                .iter()
                .zip(present)
                .map(|(outputs, economy)| {
                    (
                        [
                            mean_output(outputs, Answer::value_outputs()),
                            2.0 * sigmoid(mean_output(outputs, Answer::win_outputs())) - 1.0,
                        ],
                        read_economy(outputs, &economy),
                    )
                }),
        );
    }
    Ok((rounds, last))
}

impl Rollout {
    fn finish(&mut self, finish: Finish) {
        if let Some(game) = finish.record {
            self.games.push(*game);
        }
        for (sum, add) in self.growth.iter_mut().zip(finish.growth) {
            sum[0] += add[0];
            sum[1] += add[1];
        }
        if let Some(is_won) = finish.beat_past {
            self.league[0] += 1;
            self.league[1] += usize::from(is_won);
        }
        let one = &mut self.tally[finish.tier as usize];
        if let Some(is_won) = finish.beat_rival {
            one.rival[0] += 1;
            one.rival[1] += usize::from(is_won);
        }
        if finish.is_decided {
            one.decided += 1;
            one.ticks += u64::from(finish.ticks);
        } else {
            one.open += 1;
        }
    }
}

struct Finish {
    growth: [[f32; 2]; GROWTH.len()],
    /// Whether the policy beat the rival, if it played one.
    beat_rival: Option<bool>,
    /// Whether the policy beat an earlier snapshot, if it played one.
    beat_past: Option<bool>,
    record: Option<Box<GameRecord>>,
    tier: Tier,
    is_decided: bool,
    ticks: u32,
}

/// Sums the land of the policy's seats, and counts them.
fn policy_land(game: &Game, strategies: &[Option<Strategy>; 2]) -> [f32; 2] {
    (game.scores().iter())
        .filter(|score| strategies[score.player].is_none())
        .fold([0.0, 0.0], |[land, seats], score| {
            [land + score.land as f32, seats + 1.0]
        })
}

/// Returns the move of the strategy for a seat, with the network's outputs to guide it.
fn ask(strategy: &mut Strategy, game: &Game, seat: &Seat, outputs: &[Bf16]) -> Option<Attack> {
    let numbers: Vec<f32> = outputs.iter().map(|&number| number.into()).collect();
    let view = game.view(seat.player, false);
    let thoughts = Thoughts::read(&seat.observer, &numbers);
    tactical_move(&view).or_else(|| strategy.choose(&view, &seat.observer, &thoughts))
}

#[expect(clippy::too_many_lines, reason = "one tick reads best in order")]
fn play_table(
    table: &mut Table,
    outputs: &[Bf16],
    planners: &Planners,
    settings: Settings,
    recording: bool,
) -> ([Decision; 2], Option<Finish>) {
    let now = &mut table.now;
    if recording && now.log.is_none() {
        now.log = Some(GameLog::new(now.tier, now.seed, now.game.turn()));
    }
    let mut chosen = [None; 2];
    let script = now.script.as_mut().map(|script| script.moves(&now.game));
    let (lands, armies) = count_resources(&now.game);
    let mut decisions = [0, 1].map(|player| {
        let seat = &now.seats[player];
        let outputs = &outputs[player * BOARD_OUTPUTS..][..BOARD_OUTPUTS];
        let actions = seat.actions();
        let chances = move_chances(outputs, &actions, settings.sharpness);
        let mut rest = table.rng.f32();
        let mut choice = chances
            .iter()
            .position(|&chance| {
                rest -= chance;
                rest < 0.0
            })
            .unwrap_or(actions.len() - 1);
        chosen[player] = seat.observer.frame().attack(actions[choice].into());
        let mut source = Source::Policy;
        if let Some(strategy) = &mut table.strategies[player] {
            chosen[player] = ask(strategy, &now.game, seat, outputs);
            let code =
                chosen[player].map_or(Some(PASS), |attack| seat.observer.frame().action(attack));
            let place = actions
                .iter()
                .position(|&one| Some(usize::from(one)) == code);
            source = Source::Rival;
            if let Some(place) = place
                && settings.imitate > 0.0
                && table.rng.f32() < settings.imitated
            {
                choice = place;
                source = Source::Teacher;
            }
        }
        if let Some(moves) = script {
            chosen[player] = moves[player];
            let code =
                chosen[player].map_or(Some(PASS), |attack| seat.observer.frame().action(attack));
            let place = (actions.iter()).position(|&one| Some(usize::from(one)) == code);
            source = Source::Rival;
            if let Some(place) = place
                && settings.imitate > 0.0
                && (chosen[player].is_some() || Script::waits(&now.game))
            {
                choice = place;
                source = Source::Teacher;
            }
        }
        if table.meets_rival && player == 1 {
            source = Source::Rival;
        }
        if let Some(log) = &mut now.log {
            log.choose(now.game.turn(), player, chosen[player], actions.len());
        }
        let economy = resources(
            [lands[player], lands[1 - player]],
            [armies[player], armies[1 - player]],
        );
        Decision {
            chances,
            choice,
            truth: seat.truth(&now.game, now.homes[1 - player]),
            turn: now.game.turn(),
            own_action: PASS,
            other_action: None,
            board: seat.board(&now.game),
            economy,
            expected: read_economy(outputs, &economy),
            economy_target: Economy::default(),
            value: mean_output(outputs, Answer::value_outputs()),
            win: 2.0 * sigmoid(mean_output(outputs, Answer::win_outputs())) - 1.0,
            rewards: [0.0; 2],
            is_last: false,
            source,
            advantage: 0.0,
            value_target: 0.0,
            win_target: 0.0,
            actions,
        }
    });
    for (player, decision) in decisions.iter_mut().enumerate() {
        let frame = now.seats[player].observer.frame();
        let code = |attack: Option<Attack>| attack.map_or(Some(PASS), |one| frame.action(one));
        decision.own_action = code(chosen[player]).unwrap_or(PASS);
        decision.other_action = code(chosen[1 - player]);
    }
    let executed = tick_with_moves(&mut now.game, chosen);
    for (seat, attack) in now.seats.iter_mut().zip(executed) {
        seat.observer.moved(attack);
    }
    let mut winner = now.game.winning_team().map(|team| usize::from(team - 1));
    if let Some(script) = &now.script
        && now.game.turn() >= now.limit
    {
        winner = Some(script.winner());
    }
    let ticks = now.game.turn();
    let is_last = winner.is_some() || ticks >= now.limit;
    if let Some(place) = GROWTH.iter().position(|&turn| turn == ticks) {
        table.growth[place] = policy_land(&now.game, &table.strategies);
    }
    let result = match winner {
        Some(0) => 1.0,
        Some(_) => -1.0,
        None => 0.0,
    };
    let potential = if is_last { 0.0 } else { now.potential() };
    let shaped = result + settings.shape(table.potential, potential);
    table.potential = potential;
    for (decision, sign) in decisions.iter_mut().zip([1.0, -1.0]) {
        decision.rewards = [sign * shaped, sign * result];
        decision.is_last = is_last;
    }
    if is_last {
        // The winner takes everything, which is where the economy ends.
        let (lands, armies) = count_resources(&now.game);
        for (player, decision) in decisions.iter_mut().enumerate() {
            let (all_land, all_army) = (lands[0] + lands[1], armies[0] + armies[1]);
            let (land, army) = match winner {
                Some(one) if one == player => ([all_land, 0], [all_army, 0]),
                Some(_) => ([0, all_land], [0, all_army]),
                None => (
                    [lands[player], lands[1 - player]],
                    [armies[player], armies[1 - player]],
                ),
            };
            decision.economy_target = [resources(land, army); HORIZONS.len()];
        }
    }
    let finish = is_last.then(|| Finish {
        growth: table.growth,
        beat_rival: match &table.strategies {
            [None, Some(_)] => Some(winner == Some(0)),
            [Some(_), None] => Some(winner == Some(1)),
            _ => None,
        },
        beat_past: table.meets_rival.then_some(winner == Some(0)),
        record: now
            .log
            .take()
            .map(|log| Box::new(log.finish(&now.setup, &now.game, &now.seats))),
        tier: now.tier,
        is_decided: winner.is_some(),
        ticks,
    });
    if is_last {
        table.restart(planners, settings);
    } else {
        for seat in &mut now.seats {
            seat.update(&now.game);
        }
    }
    (decisions, finish)
}

/// Returns the land and army of both players.
fn count_resources(game: &Game) -> ([u32; 2], [i64; 2]) {
    let (mut lands, mut armies) = ([0; 2], [0; 2]);
    for score in game.scores() {
        lands[score.player] = score.land;
        armies[score.player] = score.army;
    }
    (lands, armies)
}

/// Returns the economy that the network expects, given the present one.
fn read_economy(outputs: &[Bf16], now: &[f32; RESOURCES]) -> Economy {
    std::array::from_fn(|horizon| {
        std::array::from_fn(|resource| {
            let sum: f32 = Answer::economy_outputs(horizon, resource)
                .map(|output| f32::from(outputs[output]))
                .sum();
            now[resource] + sum * Answer::ECONOMY_SHARE
        })
    })
}

pub fn mean_output(outputs: &[Bf16], indices: impl Iterator<Item = usize>) -> f32 {
    indices.map(|i| f32::from(outputs[i])).sum::<f32>() * Answer::SHARE
}

pub fn move_chances(outputs: &[Bf16], actions: &[u16], sharpness: f32) -> Vec<f32> {
    let logits = actions
        .iter()
        .map(|&action| {
            let action = usize::from(action);
            if action == PASS {
                mean_output(outputs, Answer::pass_outputs())
            } else {
                outputs[Answer::action_output(action)].into()
            }
        })
        .collect();
    probabilities(logits, sharpness)
}

fn probabilities(mut logits: Vec<f32>, sharpness: f32) -> Vec<f32> {
    for logit in &mut logits {
        *logit *= sharpness;
    }
    softmax_in_place(&mut logits);
    logits
}

/// Fills in the advantages and targets with generalized advantage estimation.
fn judge(rounds: &mut [Vec<Decision>], last: &[([f32; 2], Economy)], settings: Settings) {
    let mut next: Vec<[f32; 2]> = last.iter().map(|one| one.0).collect();
    foresee_economy(rounds, last);
    let mut advantages = vec![[0.0_f32; 2]; last.len()];
    for decisions in rounds.iter_mut().rev() {
        for ((decision, next), advantages) in
            decisions.iter_mut().zip(&mut next).zip(&mut advantages)
        {
            let now = [decision.value, decision.win];
            for kind in 0..2 {
                let keep = if decision.is_last {
                    0.0
                } else {
                    settings.gamma
                };
                let surprise = decision.rewards[kind] + keep * next[kind] - now[kind];
                advantages[kind] = surprise + keep * settings.lambda * advantages[kind];
            }
            decision.advantage = advantages[0];
            decision.value_target = advantages[0] + now[0];
            decision.win_target = ((advantages[1] + now[1] + 1.0) / 2.0).clamp(0.0, 1.0);
            *next = now;
        }
    }
}

/// Fills in the average economy over each horizon, which later predictions continue.
fn foresee_economy(rounds: &mut [Vec<Decision>], last: &[([f32; 2], Economy)]) {
    /// How much a target trusts what came later over the next prediction.
    const TRUST: f32 = 0.97;
    // The resources, predictions and targets after the tick.
    let mut later: Vec<(Option<[f32; RESOURCES]>, Economy, Economy)> =
        last.iter().map(|one| (None, one.1, one.1)).collect();
    for decisions in rounds.iter_mut().rev() {
        for (decision, (now, expected, target)) in decisions.iter_mut().zip(&mut later) {
            if !decision.is_last {
                // The last tick of a round has no later resources to read.
                let reached = now.unwrap_or(decision.economy);
                for (horizon, ticks) in HORIZONS.into_iter().enumerate() {
                    let keep = 1.0 - 1.0 / ticks;
                    for resource in 0..RESOURCES {
                        let future = (1.0 - TRUST) * expected[horizon][resource]
                            + TRUST * target[horizon][resource];
                        decision.economy_target[horizon][resource] =
                            (1.0 - keep) * reached[resource] + keep * future;
                    }
                }
            }
            *now = Some(decision.economy);
            *expected = decision.expected;
            *target = decision.economy_target;
        }
    }
}

/// Returns the decisions to learn from, apart for each chip that keeps their observations.
///
/// Below 100 percent, each chip keeps its share with the largest normalized advantages.
fn training_pools(
    decisions: &[Decision],
    mean: f32,
    deviation: f32,
    percent: usize,
) -> [Vec<u32>; CHIPS] {
    let mut pools = [const { Vec::new() }; CHIPS];
    for index in 0..decisions.len() {
        pools[chip_of(index)].push(u32::try_from(index).expect("a round fits in u32"));
    }
    if percent < 100 {
        let magnitude = |i: u32| {
            let decision = &decisions[i as usize];
            match decision.source {
                Source::Policy => ((decision.advantage - mean) / deviation).abs(),
                Source::Teacher => f32::INFINITY,
                Source::Rival => -1.0,
            }
        };
        for pool in &mut pools {
            let keep = pool.len() / (100 / percent);
            pool.select_nth_unstable_by(keep, |&i, &j| {
                magnitude(j).total_cmp(&magnitude(i)).then(i.cmp(&j))
            });
            pool.truncate(keep);
        }
    }
    pools
}

/// Shuffles the decisions of each chip and deals them out in equal runs.
fn batches_of(pools: &mut [Vec<u32>; CHIPS], rng: &mut Rng) -> Vec<u32> {
    const RUN: usize = HALF / CHIPS;
    for pool in pools.iter_mut() {
        rng.shuffle(pool);
    }
    let runs = pools[0].len() / RUN;
    (0..runs)
        .flat_map(|run| pools.iter().flat_map(move |pool| &pool[run * RUN..][..RUN]))
        .copied()
        .collect()
}

fn spread(decisions: &[Decision]) -> (f32, f32) {
    let own = || decisions.iter().filter(|one| one.source == Source::Policy);
    let count = own().count().max(1) as f32;
    let mean = own().map(|one| one.advantage).sum::<f32>() / count;
    let square = own().map(|one| (one.advantage - mean).powi(2)).sum::<f32>();
    (mean, (square / count).sqrt().max(1e-6))
}

/// Returns the share of the variance of the returns that the critic predicted.
fn explained(decisions: &[Decision]) -> f32 {
    let count = decisions.len().max(1) as f32;
    let mean = decisions.iter().map(|one| one.value_target).sum::<f32>() / count;
    let (missed, spread) = (decisions.iter()).fold((0.0, 0.0), |(missed, spread), one| {
        (
            missed + (one.value_target - one.value).powi(2),
            spread + (one.value_target - mean).powi(2),
        )
    });
    1.0 - missed / f32::max(spread, 1e-9)
}

#[derive(Default)]
struct GradeScratch {
    lesson: Lesson,
    chances: Vec<f32>,
    logs: Vec<f32>,
}

/// What the policy learns from each decision of a round.
#[derive(Clone, Copy)]
struct Grader {
    settings: Settings,
    teaches_policy: bool,
    /// The spread of the advantages.
    mean: f32,
    deviation: f32,
}

impl Grader {
    fn grade(
        self,
        team: &mut Team,
        decisions: &[Decision],
        batch: &[u32],
        Batch { outputs, slopes }: Batch<'_>,
    ) -> Score {
        let boards = (batch.chunks(GRADED))
            .zip(outputs.chunks(GRADED * BOARD_OUTPUTS))
            .zip(slopes.chunks_mut(GRADED * BOARD_OUTPUTS));
        let scores = team.map(boards, |((batch, outputs), slopes)| {
            let scratch = &mut GradeScratch::default();
            (batch.iter())
                .zip(outputs.as_chunks::<BOARD_OUTPUTS>().0)
                .zip(slopes.as_chunks_mut::<BOARD_OUTPUTS>().0)
                .map(|((&index, outputs), slopes)| {
                    self.grade_one(&decisions[index as usize], outputs, slopes, scratch)
                })
                .fold(Score::default(), Score::plus)
        });
        scores.into_iter().fold(Score::default(), Score::plus)
    }

    /// Writes the gradient of the loss of one decision into `slopes`.
    #[expect(
        clippy::too_many_lines,
        reason = "the lessons of a decision share a scratch"
    )]
    fn grade_one(
        self,
        decision: &Decision,
        outputs: &[Bf16],
        slopes: &mut [Bf16],
        scratch: &mut GradeScratch,
    ) -> Score {
        let Self {
            settings,
            teaches_policy,
            mean,
            deviation,
        } = self;
        let lesson = &mut scratch.lesson;
        lesson.reset(outputs);
        let answer = lesson.answer();
        scratch.chances.clear();
        let mut min_raw = f32::INFINITY;
        let mut max_raw = f32::NEG_INFINITY;
        for &action in &decision.actions {
            let value = answer.action(action.into());
            min_raw = min_raw.min(value);
            max_raw = max_raw.max(value);
            scratch.chances.push(value * settings.sharpness);
        }
        let logit_span = max_raw - min_raw;
        softmax_in_place(&mut scratch.chances);
        let mut policy_gradient_sq = 0.0;
        scratch.logs.clear();
        let mut entropy = 0.0;
        for &chance in &scratch.chances {
            let log = chance.max(1e-9).ln();
            scratch.logs.push(log);
            entropy -= chance * log;
        }
        let is_taught = decision.source == Source::Teacher;
        let advantage = (decision.advantage - mean) / deviation;
        let change =
            scratch.logs[decision.choice] - decision.chances[decision.choice].max(1e-9).ln();
        let ratio = change.clamp(-10.0, 10.0).exp();
        let cut = ratio.clamp(1.0 - settings.clip, 1.0 + settings.clip);
        let is_clipped = cut * advantage < ratio * advantage;
        let pull = if is_clipped { 0.0 } else { advantage * ratio };
        let mut kl = 0.0;
        for (number, (&action, (&chance, &log))) in (decision
            .actions
            .iter()
            .zip(scratch.chances.iter().zip(&scratch.logs)))
        .enumerate()
        {
            let before = decision.chances[number];
            kl += before * (before.max(1e-9).ln() - log);
            let is_choice = f32::from(u8::from(number == decision.choice));
            let slope = if decision.source == Source::Rival {
                0.0
            } else if is_taught {
                settings.imitate * (chance - is_choice)
            } else if teaches_policy {
                pull * (chance - is_choice) + settings.entropy * chance * (log + entropy)
            } else {
                chance - before
            };
            let scaled = settings.sharpness * slope;
            policy_gradient_sq += scaled * scaled;
            lesson.push_action(action.into(), scaled);
        }
        let value_error = lesson.learn_value(decision.value_target, settings.value);
        let win_error = lesson.learn_win(decision.win_target, settings.win);
        let economy_error = lesson.learn_economy(
            &decision.economy_target,
            &decision.economy,
            settings.economy,
        );
        let still_error = decision.economy_target.map(|target| {
            let errors = target.iter().zip(&decision.economy);
            errors.map(|(a, b)| (a - b).powi(2)).sum::<f32>() / RESOURCES as f32
        });
        let found = lesson.learn_truth(&decision.truth, settings.truth);
        lesson.finish(1.0 / BOARDS as f32, slopes);
        let is_hidden = f32::from(u8::from(!decision.truth.is_known));
        if decision.source == Source::Rival {
            return Score {
                boards: 1.0,
                value_error,
                win_error,
                economy_error,
                still_error,
                ..Score::default()
            };
        }
        if is_taught {
            // Its chance says nothing about how far the policy moved.
            return Score {
                boards: 1.0,
                taught: 1.0,
                taught_chance: scratch.chances[decision.choice],
                value_error,
                win_error,
                economy_error,
                still_error,
                ..Score::default()
            };
        }
        Score {
            taught: 0.0,
            taught_chance: 0.0,
            boards: 1.0,
            policy_loss: -(ratio * advantage).min(cut * advantage),
            kl,
            clipped: f32::from(u8::from((ratio - 1.0).abs() > settings.clip)),
            entropy,
            uniform_entropy: (scratch.chances.len() as f32).ln(),
            value_error,
            win_error,
            economy_error,
            still_error,
            hidden: usize::from(!decision.truth.is_known),
            logit_span,
            policy_gradient_sq,
            hidden_nll: -is_hidden * found.max(1e-9).ln(),
        }
    }
}

const _: () = assert!(PASS <= u16::MAX as usize);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loss::logits;

    fn decision(value: f32, reward: f32, is_last: bool) -> Decision {
        Decision {
            actions: vec![0, u16::try_from(PASS).unwrap()],
            choice: 0,
            chances: vec![0.5; 2],
            truth: Truth {
                general: 0,
                is_known: false,
                valid_slots: [0, 1].into(),
                land: vec![],
                enemy_army_patch: [0.0; shuai_net::TOKENS],
            },
            turn: 50,
            own_action: PASS,
            other_action: None,
            board: vec![],
            economy: [0.0; RESOURCES],
            expected: Economy::default(),
            economy_target: Economy::default(),
            value,
            win: value,
            rewards: [reward; 2],
            is_last,
            source: Source::Policy,
            advantage: 0.0,
            value_target: 0.0,
            win_target: 0.0,
        }
    }

    #[test]
    fn dreams_learn_the_slope_of_their_loss() {
        const STEPS: usize = 2;
        let mut rng = Rng::with_seed(5);
        let answers = BOARD_OUTPUTS;
        let sights = shuai_net::TOKENS * shuai_net::FORESIGHT;
        let decisions: Vec<Decision> = (0..(STEPS + 1) * BOARDS)
            .map(|index| Decision {
                other_action: Some(index % 3 * 77),
                board: vec![(0, 0.5), (1, -0.25)],
                economy: [0.1, 0.2, 0.3, 0.4],
                ..decision(0.0, 0.0, false)
            })
            .collect();
        let outputs: Vec<Bf16> = (0..sights + STEPS * (answers + sights))
            .map(|_| Bf16::from(rng.f32() - 0.5))
            .collect();
        let mut team = Team::on(&Cores::split(SPARE_CORES));
        let weights = dream::Weights {
            policy: 1.0,
            other: 1.0,
            win: 0.0,
            critic: 0.0,
            board: 64.0,
            economy: 1.0,
            blind: 0.0,
        };
        let mut measure = |outputs: &[Bf16]| {
            let mut slopes = vec![Bf16::default(); outputs.len()];
            let how = (weights, 4.0);
            let scores = dream::grade(
                &mut team,
                &decisions,
                &[3],
                STEPS,
                how,
                outputs,
                &mut slopes,
            );
            let loss: f32 = (scores.iter())
                .map(|one| {
                    one.policy + one.other + f32::midpoint(one.army, RESOURCES as f32 * one.economy)
                })
                .sum();
            (loss / STEPS as f32, slopes)
        };
        let (_, slopes) = measure(&outputs);
        let army = shuai_net::Foresight::army_output(1);
        let now = shuai_net::Foresight::now_outputs(2).next().unwrap();
        let second = sights + answers;
        for place in [
            77,
            army,
            second + army,
            second + now,
            sights,
            sights + 9,
            second + 154,
        ] {
            let sides = [-0.0625, 0.0625].map(|step| {
                let mut moved = outputs.clone();
                moved[place] = Bf16::from(f32::from(moved[place]) + step);
                (f32::from(moved[place]), measure(&moved).0)
            });
            let slope = (sides[1].1 - sides[0].1) / (sides[1].0 - sides[0].0);
            let given = f32::from(slopes[place]);
            assert!(
                (slope - given).abs() < 1e-3 + 0.05 * slope.abs(),
                "{place}: {slope} and {given}"
            );
        }
    }

    #[test]
    fn sparse_reads_match_a_full_answer() {
        let mut rng = Rng::with_seed(47);
        let outputs: Vec<Bf16> = (0..BOARD_OUTPUTS)
            .map(|_| Bf16::from(rng.f32() - 0.5))
            .collect();
        let numbers: Vec<f32> = outputs.iter().copied().map(f32::from).collect();
        let answer = Answer::new(&numbers);
        let actions: Vec<u16> = (0..=u16::try_from(PASS).unwrap()).collect();
        let settings = Settings::default();
        assert_eq!(
            move_chances(&outputs, &actions, settings.sharpness),
            probabilities(logits(answer, &actions), settings.sharpness)
        );
        assert_eq!(
            mean_output(&outputs, Answer::value_outputs()).to_bits(),
            answer.value().to_bits()
        );
        assert_eq!(
            mean_output(&outputs, Answer::win_outputs()).to_bits(),
            answer.win().to_bits()
        );
    }

    #[test]
    fn filtering_ranks_both_tails_after_centering() {
        let pattern = [3.0, 4.0, 0.0, 9.0, 4.0, 3.0, 4.0, 4.0];
        let decisions: Vec<Decision> = (0..BOARDS)
            .map(|index| Decision {
                advantage: pattern[index % 8],
                ..decision(0.0, 0.0, false)
            })
            .collect();
        let (mean, deviation) = spread(&decisions);
        for (percent, places) in [
            (100, &[0, 1, 2, 3, 4, 5, 6, 7][..]),
            (50, &[0, 2, 3, 5]),
            (25, &[2, 3]),
        ] {
            let pools = training_pools(&decisions, mean, deviation, percent);
            for (chip, mut pool) in pools.into_iter().enumerate() {
                pool.sort_unstable();
                let wanted: Vec<u32> = (0..u32::try_from(BOARDS).unwrap())
                    .filter(|&i| chip_of(i as usize) == chip && places.contains(&(i % 8)))
                    .collect();
                assert_eq!(pool, wanted);
            }
        }
    }

    #[test]
    fn batches_visit_every_decision_once_on_its_own_chip() {
        let decisions: Vec<Decision> = (0..3 * BOARDS).map(|_| decision(0.0, 0.0, false)).collect();
        let mut pools = training_pools(&decisions, 0.0, 1.0, 100);
        let mut order = batches_of(&mut pools, &mut Rng::with_seed(9));
        for (place, &index) in order.iter().enumerate() {
            assert_eq!(chip_of(index as usize), chip_of(place));
        }
        order.sort_unstable();
        assert!(order.into_iter().map(|i| i as usize).eq(0..decisions.len()));
    }

    #[test]
    fn old_schedules_keep_every_decision() {
        let mut old = serde_json::to_value(Settings::default()).unwrap();
        old.as_object_mut().unwrap().remove("keep_percent");
        assert_eq!(
            serde_json::from_value::<Settings>(old).unwrap(),
            Settings::default()
        );
    }

    #[test]
    fn advantages_stop_at_the_end_of_a_game() {
        let settings = Settings {
            gamma: 0.5,
            lambda: 0.5,
            ..Settings::default()
        };
        let mut rounds = [
            vec![decision(0.2, 0.0, false)],
            vec![decision(0.4, 1.0, true)],
            vec![decision(-0.5, 0.0, false)],
        ];
        judge(&mut rounds, &[([0.8, 0.8], Economy::default())], settings);
        let close = |a: f32, b: f32| assert!((a - b).abs() < 1e-6, "{a} {b}");
        close(rounds[2][0].advantage, 0.5 * 0.8 + 0.5);
        close(rounds[1][0].advantage, 0.6);
        close(rounds[0][0].advantage, 0.5 * 0.4 - 0.2 + 0.25 * 0.6);
        close(rounds[1][0].value_target, 1.0);
        close(rounds[1][0].win_target, 1.0);
    }

    #[test]
    fn shaping_sums_to_the_start_of_the_game_only() {
        for gamma in [1.0, 0.99] {
            let settings = Settings {
                gamma,
                ..Settings::default()
            };
            let total = |potentials: &[f32]| {
                let steps = potentials.windows(2).zip(0..);
                steps
                    .map(|(pair, step)| gamma.powi(step) * settings.shape(pair[0], pair[1]))
                    .sum::<f32>()
            };
            assert!((total(&[0.2, 0.9, 0.4, 0.0]) + 0.2).abs() < 1e-6);
            assert!((total(&[0.2, -0.7, -0.9, 0.0]) + 0.2).abs() < 1e-6);
        }
    }

    #[test]
    fn a_good_move_gains_probability_until_the_clip() {
        let settings = Settings {
            entropy: 0.0,
            ..Settings::default()
        };
        let mut good = decision(0.0, 0.0, false);
        good.advantage = 1.0;
        let action = Answer::action_output(0);
        let slope_at = |logit: f32| {
            let mut outputs = vec![Bf16::default(); BOARD_OUTPUTS];
            outputs[action] = logit.into();
            let mut slopes = vec![Bf16::default(); BOARD_OUTPUTS];
            let batch = Batch {
                outputs: &outputs,
                slopes: &mut slopes,
            };
            let grader = Grader {
                settings,
                teaches_policy: true,
                mean: 0.0,
                deviation: 1.0,
            };
            grader.grade(&mut Team::new(1), std::slice::from_ref(&good), &[0], batch);
            f32::from(slopes[action])
        };
        assert!(slope_at(0.0) < 0.0);
        assert_eq!(slope_at(1.0), 0.0);
    }

    #[test]
    fn only_a_teacher_shows_the_policy_a_move() {
        let action = Answer::action_output(0);
        let slope_from = |source: Source| {
            let mut shown = decision(0.0, 0.0, false);
            shown.source = source;
            shown.advantage = -5.0;
            let outputs = vec![Bf16::default(); BOARD_OUTPUTS];
            let mut slopes = vec![Bf16::default(); BOARD_OUTPUTS];
            let batch = Batch {
                outputs: &outputs,
                slopes: &mut slopes,
            };
            let grader = Grader {
                settings: Settings {
                    imitate: 1.0,
                    ..Settings::default()
                },
                teaches_policy: true,
                mean: 0.0,
                deviation: 1.0,
            };
            grader.grade(&mut Team::new(1), std::slice::from_ref(&shown), &[0], batch);
            f32::from(slopes[action])
        };
        assert!(slope_from(Source::Teacher) < 0.0);
        assert_eq!(slope_from(Source::Rival), 0.0);
        assert!(slope_from(Source::Policy) > 0.0);
    }

    #[test]
    fn critic_rounds_pull_the_policy_back_to_the_moves_it_played() {
        let mut played = decision(0.0, 0.0, false);
        played.advantage = 5.0;
        let action = Answer::action_output(0);
        let slope_at = |logit: f32| {
            let mut outputs = vec![Bf16::default(); BOARD_OUTPUTS];
            outputs[action] = logit.into();
            let mut slopes = vec![Bf16::default(); BOARD_OUTPUTS];
            let batch = Batch {
                outputs: &outputs,
                slopes: &mut slopes,
            };
            let one = std::slice::from_ref(&played);
            let grader = Grader {
                settings: Settings::default(),
                teaches_policy: false,
                mean: 0.0,
                deviation: 1.0,
            };
            let score = grader.grade(&mut Team::new(1), one, &[0], batch);
            (f32::from(slopes[action]), score.kl)
        };
        assert_eq!(slope_at(0.0), (0.0, 0.0));
        assert!(slope_at(1.0).0 > 0.0 && slope_at(1.0).1 > 0.0);
        assert!(slope_at(-1.0).0 < 0.0);
    }

    #[test]
    fn full_games_start_after_the_opening_with_matching_observers() {
        let start = (0..40)
            .map(|seed| Start::new(seed, 1.0, 1.0))
            .find(|start| start.tier == Tier::Full && start.game.turn() == 50)
            .expect("most games play the whole opening");
        for seat in &start.seats {
            let land = (0..start.game.grid().size())
                .filter(|&tile| start.game.owner(tile) == Some(seat.player))
                .count();
            assert!(land > 15, "{land}");
            assert!(seat.actions().len() > 1);
        }
        assert!(start.potential().abs() < 0.3);
    }
}
