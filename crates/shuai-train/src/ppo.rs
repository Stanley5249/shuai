//! Trains with proximal policy optimization (PPO) on games between copies of one policy.
//!
//! Each tick needs a single forward pass for every seat. Rewards read the simulator's true
//! scores, but the policy only reads its own observations. Full maps start where the planned
//! opening ends, because the bot plays the same opening.

use std::error::Error;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use fastrand::Rng;
use parquet_derive::ParquetRecordWriter;
use rayon::prelude::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView, serialize_to_file};
use serde::{Deserialize, Serialize};
use serde_json::json;
use shuai_net::{
    Answer, HORIZONS, Moves, Network, ObservationSchema, OpeningPlan, OpeningStep, PASS, RESOURCES,
    Strategy, StrategySnapshot, Style, Thoughts, resources, tactical_move,
};
use shuai_sim::prelude::*;

use crate::bf16::Bf16;
use crate::curriculum::{DISTANCE_STAGES, Tier, build_distance_game, build_game};
use crate::device::{
    BOARD_OUTPUTS, BOARDS, Batch, CHIPS, Dreams, HALF, HALVES, RIVAL_STRIDE, Stream, chip_of,
};
use crate::dream;
use crate::library::{self, Record, Script};
use crate::loss::{Economy, Lesson, Truth};
use crate::practice::recording::{GameLog, GameRecord, Recorder, Round};
use crate::save;
use crate::seat::{Labels, Seat};
use crate::sparse::{Place, Sheet};
use shuai_search::tick_with_moves;
use shuai_search::{Cores, Team};
use shuai_search::{mean_output, sigmoid};

const TABLES: usize = BOARDS / 2;
const HALF_TABLES: usize = HALF / 2;
const AVERAGE_KEEP: f32 = 0.998;
const WARMUP_STEPS: f32 = 200.0;
const SAVE: usize = 10;
/// The most ticks that a late player loses. It stays even, because generals grow on even ticks.
const LATEST: usize = 20;
/// The ticks of a planned opening.
const OPENING: usize = 50;
/// Turns at which a round reports the policy's land.
const GROWTH: [u32; 3] = [100, 150, 200];
/// Cores that the team leaves to the threads of TTNN, which wait for the card.
pub const SPARE_CORES: usize = 8;
/// Decisions that a thread grades at a time.
const GRADED: usize = 8;

/// What one run may change. `SHUAI_PPO="gamma=0.999,epochs=2"` overrides the defaults.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each switch is one independent choice of a run"
)]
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
    /// Optional legacy ablation flag: treat time-limit truncations as 0-value terminals.
    /// Defaults to `false` (mask truncated boundary steps so earlier steps bootstrap cleanly).
    #[serde(default)]
    truncate_as_terminal: bool,
    /// Enable Average-Joe-style generals-distance curriculum on realistic boards (17..23).
    #[serde(default)]
    distance_curriculum: bool,
    /// Move the generals apart when most games end with a winner, and closer when few do. Without
    /// this, each distance gets the same share of the run.
    #[serde(default)]
    gated_curriculum: bool,
    /// Start full maps from turn 0 instead of playing the 50-turn scripted opening.
    #[serde(default)]
    skip_opening: bool,
    /// The share of full games in which one player starts its opening up to [`LATEST`] ticks late,
    /// which leaves it behind in land and army.
    #[serde(default)]
    late_start: f32,
    /// The share of full games whose neutral cities cost only a part of their army.
    #[serde(default)]
    cheap_cities: f32,
    /// Optional final entropy bonus for smooth cosine decay across training progress.
    #[serde(default)]
    entropy_end: Option<f32>,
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
            truncate_as_terminal: false,
            distance_curriculum: false,
            gated_curriculum: false,
            skip_opening: false,
            late_start: 0.0,
            cheap_cities: 0.0,
            entropy_end: None,
            last_round: usize::MAX,
        }
    }
}

impl Settings {
    fn from_env() -> Result<Self, Box<dyn Error>> {
        Self::parse(std::env::var("SHUAI_PPO").ok().as_deref().unwrap_or(""))
    }

    fn parse(text: &str) -> Result<Self, Box<dyn Error>> {
        let mut settings = serde_json::to_value(Self::default())?;
        for item in text.split(',').filter(|item| !item.is_empty()) {
            let (key, number) = item.split_once('=').ok_or("SHUAI_PPO needs key=number")?;
            let known = settings
                .get_mut(key)
                .ok_or_else(|| format!("unknown PPO setting {key}"))?;
            *known = serde_json::from_str(number)?;
        }
        let settings: Self = serde_json::from_value(settings)?;
        settings.validate()?;
        Ok(settings)
    }

    fn validate(&self) -> Result<(), Box<dyn Error>> {
        if self.ticks == 0 || self.epochs == 0 {
            return Err("PPO needs at least one tick and one epoch".into());
        }
        if !matches!(self.keep_percent, 25 | 50 | 100)
            || !self.ticks.is_multiple_of(100 / self.keep_percent)
        {
            return Err("keep_percent must be 25, 50 or 100 and retain whole batches".into());
        }
        if !(0.0..=1.0).contains(&self.gamma) || self.gamma == 0.0 {
            return Err("gamma must be in (0, 1]".into());
        }
        if !(0.0..=1.0).contains(&self.lambda) {
            return Err("lambda must be in [0, 1]".into());
        }
        if self.clip <= 0.0 || !self.clip.is_finite() {
            return Err("clip must be positive and finite".into());
        }
        if self.rate <= 0.0 || !self.rate.is_finite() {
            return Err("rate must be positive and finite".into());
        }
        if self.grad_clip <= 0.0 || !self.grad_clip.is_finite() {
            return Err("grad_clip must be positive and finite".into());
        }
        if self.sharpness <= 0.0 || !self.sharpness.is_finite() {
            return Err("sharpness must be positive and finite".into());
        }
        if self.entropy < 0.0 || !self.entropy.is_finite() {
            return Err("entropy must be non-negative and finite".into());
        }
        if let Some(end) = self.entropy_end
            && (end < 0.0 || !end.is_finite())
        {
            return Err("entropy_end must be non-negative and finite".into());
        }
        if self.gated_curriculum && !self.distance_curriculum {
            return Err("gated_curriculum needs distance_curriculum".into());
        }
        if self.lesson < 0.0 || self.rival < 0.0 || self.lesson + self.rival > 1.0 {
            return Err("lesson and rival must be non-negative with lesson + rival <= 1".into());
        }
        if !(0.0..=1.0).contains(&self.humans) || !(0.0..=1.0).contains(&self.league) {
            return Err("humans and league must be in [0, 1]".into());
        }
        if !(0.0..=1.0).contains(&self.late_start) || !(0.0..=1.0).contains(&self.cheap_cities) {
            return Err("late_start and cheap_cities must be in [0, 1]".into());
        }
        if self.late_start > 0.0 && (self.skip_opening || self.distance_curriculum) {
            return Err("late_start needs the planned opening".into());
        }
        if self.dreams > 0
            && (self.dream_steps == 0
                || self.ticks <= self.dream_steps
                || !self.dreams.is_multiple_of(CHIPS)
                || self.dreams > BOARDS)
        {
            return Err(
                "dreams requires 0 < dream_steps < ticks and dreams divisible by CHIPS and <= BOARDS"
                    .into(),
            );
        }
        Ok(())
    }

    /// Returns whether two configs agree on all training-affecting fields (ignoring `last_round`).
    fn matches_for_resume(&self, other: &Self) -> bool {
        Self {
            last_round: 0,
            ..*self
        } == Self {
            last_round: 0,
            ..*other
        }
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

    /// Returns the effective entropy coefficient at `progress in [0.0, 1.0]`.
    fn entropy_at(&self, progress: f32) -> f32 {
        match self.entropy_end {
            Some(end) => {
                let t = f32::midpoint(1.0, (std::f32::consts::PI * progress.clamp(0.0, 1.0)).cos());
                end + (self.entropy - end) * t
            }
            None => self.entropy,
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
    /// Repeats a specific recorded game from its first turn.
    fn repeat_at(
        library: &[Arc<Record>],
        index: usize,
        schema: ObservationSchema,
        rng: &mut Rng,
    ) -> Self {
        let script = Script::at(library, index);
        let setup = script.setup().clone();
        let game = Game::new(&setup).expect("the library plays its games");
        Self {
            seed: 0,
            log: None,
            tier: Tier::Full,
            homes: [setup.generals[0], setup.generals[1]],
            seats: [0, 1].map(|player| Seat::new(&game, player, rng).with_schema(schema)),
            limit: script.turns(),
            script: Some(script),
            setup,
            game,
        }
    }

    pub fn new(seed: u64, progress: f32, small_maps: f32, schema: ObservationSchema) -> Self {
        Self::with_rules(seed, progress, small_maps, schema, &StartRules::default())
    }

    fn with_rules(
        seed: u64,
        progress: f32,
        small_maps: f32,
        schema: ObservationSchema,
        rules: &StartRules,
    ) -> Self {
        let mut rng = Rng::with_seed(seed);
        let maps = rules.pool.as_ref().map(|pool| pool.maps.as_slice());
        let mut planned = None;
        let (tier, mut setup, mut game, homes, limit, min_dist) = if rules.distance_curriculum {
            let (setup, _, game, homes, limit, min_dist) =
                build_distance_game(maps, progress, &mut rng);
            (Tier::Full, setup, game, homes, limit, Some(min_dist))
        } else {
            let tier = pick_tier(progress, small_maps, &mut rng);
            let (setup, _, game, homes, limit) = if tier == Tier::Full
                && let Some(pool) = &rules.pool
            {
                let index = rng.usize(..pool.maps.len());
                let is_swapped = rng.bool();
                let setup = pool.setup(index, is_swapped);
                planned = Some(pool.opening(index, is_swapped));
                let game = Game::new(&setup).expect("train pool maps are valid");
                let homes = [setup.generals[0], setup.generals[1]];
                (setup, 0, game, homes, tier.max_turns())
            } else {
                build_game(tier, &mut rng)
            };
            (tier, setup, game, homes, limit, None)
        };
        if tier == Tier::Full && rules.cheap_cities > 0.0 && rng.f32() < rules.cheap_cities {
            let price = rng.f32();
            for city in &mut setup.cities {
                #[expect(clippy::cast_possible_truncation, reason = "cities hold small armies")]
                let army = (city.army as f32 * price) as i32;
                city.army = army;
            }
            game = Game::new(&setup).expect("cheaper cities leave the map valid");
        }
        let mut seats = [0, 1].map(|player| {
            Seat::new(&game, player, &mut rng)
                .with_schema(schema)
                .with_min_general_distance(min_dist)
        });
        if tier == Tier::Full && !rules.distance_curriculum && !rules.skip_opening {
            // Some games leave the plan early, because contact can interrupt it in play too.
            let end = if rng.f32() < 0.85 {
                u32::MAX
            } else {
                rng.u32(0..50)
            };
            let own;
            let opening = if let Some(opening) = planned {
                opening
            } else {
                own = plan_opening(&setup);
                &own
            };
            let mut delays = [0; 2];
            if rules.late_start > 0.0 && rng.f32() < rules.late_start {
                delays[rng.usize(..2)] = 2 * rng.usize(1..=LATEST / 2);
            }
            play_opening(&mut game, &mut seats, opening, delays, end);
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

/// The orders of both players on each tick, until one of them leaves its plan.
type Opening = Vec<[Option<Attack>; 2]>;

/// Plans both openings of a map, which only depend on the map.
fn plan_opening(setup: &Setup) -> Opening {
    let mut game = Game::new(setup).expect("training maps are valid");
    let mut plans = [0, 1].map(|player| OpeningPlan::start(&game.view(player, false)));
    let mut opening = Vec::with_capacity(OPENING);
    loop {
        let mut moves = [None; 2];
        for (player, plan) in plans.iter_mut().enumerate() {
            let Some(plan) = plan else { return opening };
            match plan.step(&game.view(player, false)) {
                OpeningStep::Move(attack) => moves[player] = Some(attack),
                OpeningStep::Wait => {}
                OpeningStep::Done => return opening,
            }
        }
        opening.push(moves);
        tick_with_moves(&mut game, moves);
    }
}

/// Plays an opening until turn `end`. A player with a delay waits first and repeats its plan
/// that many ticks later, so it has not finished when the network takes over.
fn play_opening(
    game: &mut Game,
    seats: &mut [Seat; 2],
    opening: &Opening,
    delays: [usize; 2],
    end: u32,
) {
    for tick in 0..opening.len() {
        if game.turn() >= end {
            return;
        }
        let moves = [0, 1].map(|player| {
            let planned = tick.checked_sub(delays[player])?;
            // A late wave can find a tile that the opponent took meanwhile.
            opening[planned][player].filter(|&attack| {
                game.owner(attack.start) == Some(player) && game.army(attack.start) > 1
            })
        });
        let executed = tick_with_moves(game, moves);
        for (seat, attack) in seats.iter_mut().zip(executed) {
            seat.observer.moved(attack);
            seat.update(game);
        }
    }
}

/// The training maps, with the planned opening of each.
struct MapPool {
    maps: Vec<Setup>,
    /// The openings of each map as it is and with swapped players, once somebody needed them.
    openings: Vec<[OnceLock<Opening>; 2]>,
}

impl MapPool {
    /// Returns `None` without maps.
    fn new(maps: Vec<Setup>) -> Option<Self> {
        let openings = maps.iter().map(|_| Default::default()).collect();
        (!maps.is_empty()).then_some(Self { maps, openings })
    }

    fn setup(&self, index: usize, is_swapped: bool) -> Setup {
        let mut setup = self.maps[index].clone();
        if is_swapped {
            setup.generals.swap(0, 1);
        }
        setup
    }

    fn opening(&self, index: usize, is_swapped: bool) -> &Opening {
        self.openings[index][usize::from(is_swapped)]
            .get_or_init(|| plan_opening(&self.setup(index, is_swapped)))
    }

    /// Plans every opening ahead. A plan takes about 40 ms, and the card would wait for it.
    fn plan_all(&self) {
        (0..self.maps.len()).into_par_iter().for_each(|index| {
            for is_swapped in [false, true] {
                self.opening(index, is_swapped);
            }
        });
    }
}

/// How the games of a run start.
#[derive(Default)]
struct StartRules {
    pool: Option<MapPool>,
    distance_curriculum: bool,
    skip_opening: bool,
    late_start: f32,
    cheap_cities: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
enum TableOrigin {
    Generated {
        seed: u64,
        progress_bits: u32,
        small_maps_bits: u32,
    },
    Script {
        index: usize,
        seat_seed: u64,
    },
}

struct Table {
    origin: TableOrigin,
    now: Start,
    moves: [Vec<Option<Attack>>; 2],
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
    fn new(starts: &StartSource, settings: Settings, has_rival: bool, mut rng: Rng) -> Self {
        let (now, origin) = starts.next(settings, &mut rng);
        let meets_rival = has_rival && now.script.is_none() && rng.f32() < settings.league;
        Self {
            origin,
            strategies: now.strategies(settings, meets_rival, &mut rng),
            has_rival,
            meets_rival,
            potential: now.potential(),
            growth: Default::default(),
            moves: [Vec::new(), Vec::new()],
            now,
            rng,
        }
    }

    /// Writes what both seats see before their next moves. `table` counts within the half.
    fn show(&self, table: usize, sheet: &Sheet<'_>) -> [Place; 2] {
        [0, 1].map(|seat| sheet.add(2 * table + seat, &self.now.seats[seat].observer))
    }

    fn restart(&mut self, starts: &StartSource, settings: Settings) {
        let (now, origin) = starts.next(settings, &mut self.rng);
        self.origin = origin;
        self.now = now;
        self.moves[0].clear();
        self.moves[1].clear();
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

/// Deterministic generator of new PPO games, replacing the old nondeterministic background shelf.
struct StartSource {
    library: Vec<Arc<Record>>,
    small_maps: f32,
    rules: StartRules,
    schema: ObservationSchema,
    /// The bits of how far the run is, from 0 to 1 (updated only between rounds).
    progress: AtomicU32,
}

impl StartSource {
    fn new(
        library: Vec<Arc<Record>>,
        train_maps: Vec<Setup>,
        progress: f32,
        settings: Settings,
        schema: ObservationSchema,
    ) -> Self {
        Self {
            library,
            small_maps: settings.small_maps,
            rules: StartRules {
                pool: MapPool::new(train_maps),
                distance_curriculum: settings.distance_curriculum,
                skip_opening: settings.skip_opening,
                late_start: settings.late_start,
                cheap_cities: settings.cheap_cities,
            },
            schema,
            progress: AtomicU32::new(progress.to_bits()),
        }
    }

    /// Plans the openings that the games of this run will play.
    fn plan_openings(&self) {
        if let Some(pool) = &self.rules.pool
            && !self.rules.distance_curriculum
            && !self.rules.skip_opening
        {
            let clock = Instant::now();
            pool.plan_all();
            tracing::info!(maps = pool.maps.len(), elapsed = ?clock.elapsed(), "planned openings");
        }
    }

    fn next(&self, settings: Settings, rng: &mut Rng) -> (Start, TableOrigin) {
        if !self.library.is_empty() && rng.f32() < settings.humans {
            let index = rng.usize(..self.library.len());
            let seat_seed = rng.u64(..);
            let start = Start::repeat_at(
                &self.library,
                index,
                self.schema,
                &mut Rng::with_seed(seat_seed),
            );
            (start, TableOrigin::Script { index, seat_seed })
        } else {
            let seed = rng.u64(..);
            let progress_bits = self.progress.load(Ordering::Relaxed);
            let start = Start::with_rules(
                seed,
                f32::from_bits(progress_bits),
                self.small_maps,
                self.schema,
                &self.rules,
            );
            (
                start,
                TableOrigin::Generated {
                    seed,
                    progress_bits,
                    small_maps_bits: self.small_maps.to_bits(),
                },
            )
        }
    }

    fn rebuild(&self, origin: TableOrigin) -> Result<Start, String> {
        match origin {
            TableOrigin::Generated {
                seed,
                progress_bits,
                small_maps_bits,
            } => Ok(Start::with_rules(
                seed,
                f32::from_bits(progress_bits),
                f32::from_bits(small_maps_bits),
                self.schema,
                &self.rules,
            )),
            TableOrigin::Script { index, seat_seed } => {
                if index >= self.library.len() {
                    return Err(
                        "checkpoint references a human replay missing from SHUAI_HUMANS".to_owned(),
                    );
                }
                Ok(Start::repeat_at(
                    &self.library,
                    index,
                    self.schema,
                    &mut Rng::with_seed(seat_seed),
                ))
            }
        }
    }

    fn set_progress(&self, progress: f32) {
        self.progress.store(progress.to_bits(), Ordering::Relaxed);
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
    /// Exact log-probability of the chosen action when it was played.
    pub old_log_prob: f32,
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
    /// True when the game ended with a natural winner/loser on this tick.
    pub is_terminated: bool,
    /// True when the game hit its turn limit without a winner on this tick.
    pub is_truncated: bool,
    pub source: Source,
    advantage: f32,
    pub value_target: f32,
    pub win_target: f32,
}

impl Decision {
    /// Returns whether this tick ended the episode (naturally or by time limit).
    #[must_use]
    pub const fn is_last(&self) -> bool {
        self.is_terminated || self.is_truncated
    }

    /// Returns the turn of this decision.
    #[must_use]
    pub const fn turn(&self) -> u32 {
        self.turn
    }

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
    run_id: String,
    attempt_id: usize,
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
    /// Active `Source::Policy` (non-truncated) decisions that received PPO policy metrics.
    policy_boards: f32,
    /// On-policy decisions that received critic (`value`/`win`) updates.
    critic_boards: f32,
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
            policy_boards: self.policy_boards + other.policy_boards,
            critic_boards: self.critic_boards + other.critic_boards,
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

/// How far apart the generals start, when results decide that instead of the schedule.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Gate {
    /// The index in [`DISTANCE_STAGES`].
    stage: usize,
    /// The recent share of games with a winner.
    decided: f32,
}

impl Default for Gate {
    fn default() -> Self {
        Self {
            stage: 0,
            decided: Self::START,
        }
    }
}

impl Gate {
    const ADVANCE: f32 = 0.75;
    const RETREAT: f32 = 0.35;
    /// The share assumed in a new stage, between both limits.
    const START: f32 = 0.55;
    /// How many ended games it takes to forget most of the older ones.
    const MEMORY: f32 = 1000.0;

    /// Returns the point of a timed run in the middle of this stage.
    fn progress(self) -> f32 {
        (self.stage as f32 + 0.5) / DISTANCE_STAGES.len() as f32
    }

    /// Learns the results of a round, and changes the stage if they are clear.
    fn count(&mut self, decided: usize, open: usize) {
        let games = (decided + open) as f32;
        if games == 0.0 {
            return;
        }
        let share = decided as f32 / games;
        self.decided += (share - self.decided) * (1.0 - (-games / Self::MEMORY).exp());
        let stage = if self.decided >= Self::ADVANCE {
            (self.stage + 1).min(DISTANCE_STAGES.len() - 1)
        } else if self.decided <= Self::RETREAT {
            self.stage.saturating_sub(1)
        } else {
            return;
        };
        if stage != self.stage {
            *self = Self {
                stage,
                decided: Self::START,
            };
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
    #[serde(default)]
    spatial: bool,
    #[serde(default = "default_legacy_obs")]
    obs: String,
    settings: Settings,
    #[serde(default)]
    rng: u64,
    #[serde(default)]
    gate: Gate,
}

fn default_legacy_obs() -> String {
    ObservationSchema::LegacyTurnLog
        .as_metadata_str()
        .to_owned()
}

#[derive(Serialize, Deserialize)]
struct SavedStyle {
    patience: f32,
    caution: f32,
    growth: f32,
    reach: f32,
    cities: f32,
    watch: f32,
    strike: f32,
}

impl From<Style> for SavedStyle {
    fn from(s: Style) -> Self {
        Self {
            patience: s.patience,
            caution: s.caution,
            growth: s.growth,
            reach: s.reach,
            cities: s.cities,
            watch: s.watch,
            strike: s.strike,
        }
    }
}

impl From<SavedStyle> for Style {
    fn from(s: SavedStyle) -> Self {
        Self {
            patience: s.patience,
            caution: s.caution,
            growth: s.growth,
            reach: s.reach,
            cities: s.cities,
            watch: s.watch,
            strike: s.strike,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct SavedStrategy {
    style: SavedStyle,
    attack_tile: Option<usize>,
    city_target: Option<usize>,
    rally_tile: Option<usize>,
    gathering: Option<(Vec<Attack>, usize, usize)>,
}

impl From<StrategySnapshot> for SavedStrategy {
    fn from(s: StrategySnapshot) -> Self {
        Self {
            style: s.style.into(),
            attack_tile: s.attack_tile,
            city_target: s.city_target,
            rally_tile: s.rally_tile,
            gathering: s.gathering,
        }
    }
}

impl From<SavedStrategy> for Strategy {
    fn from(s: SavedStrategy) -> Self {
        Self::from_snapshot(StrategySnapshot {
            style: s.style.into(),
            attack_tile: s.attack_tile,
            city_target: s.city_target,
            rally_tile: s.rally_tile,
            gathering: s.gathering,
        })
    }
}

#[derive(Serialize, Deserialize)]
struct SavedTable {
    origin: TableOrigin,
    moves: [Vec<Option<Attack>>; 2],
    rng: u64,
    potential: f32,
    growth: [[f32; 2]; GROWTH.len()],
    strategies: [Option<SavedStrategy>; 2],
    has_rival: bool,
    meets_rival: bool,
}

#[derive(Serialize, Deserialize)]
struct SavedLeague {
    now: serde_json::Value,
    past_rounds: Vec<usize>,
}

#[derive(Serialize, Deserialize)]
struct PpoCheckpoint {
    progress: Progress,
    tables: Vec<SavedTable>,
    league: SavedLeague,
}

type LoadedCheckpoint = (PpoCheckpoint, Option<Vec<f32>>);

impl PpoCheckpoint {
    fn capture(progress: &Progress, tables: &[Table], league: &League) -> Self {
        Self {
            progress: Progress {
                seed: progress.seed,
                rounds: progress.rounds,
                round: progress.round,
                updates: progress.updates,
                shape: progress.shape,
                spatial: progress.spatial,
                obs: progress.obs.clone(),
                settings: progress.settings,
                rng: progress.rng,
                gate: progress.gate,
            },
            tables: tables
                .iter()
                .map(|table| SavedTable {
                    origin: table.origin,
                    moves: table.moves.clone(),
                    rng: table.rng.get_seed(),
                    potential: table.potential,
                    growth: table.growth,
                    strategies: table
                        .strategies
                        .each_ref()
                        .map(|s| s.as_ref().map(|one| one.snapshot().into())),
                    has_rival: table.has_rival,
                    meets_rival: table.meets_rival,
                })
                .collect(),
            league: SavedLeague {
                now: league.now.clone(),
                past_rounds: league.past.iter().map(|&(round, _)| round).collect(),
            },
        }
    }

    fn save_atomic(
        &self,
        path: &Path,
        stream: &mut Stream,
        rival_weights: Option<&[f32]>,
    ) -> Result<(), Box<dyn Error>> {
        let mut staging_name = path.file_name().unwrap_or_default().to_os_string();
        staging_name.push(format!(".pending.{}", std::process::id()));
        let staging = path.with_file_name(staging_name);
        stream.device().save_checkpoint(&staging)?;
        let bytes = fs::read(&staging)?;
        let (_, header) = SafeTensors::read_metadata(&bytes)?;
        let mut tensors = SafeTensors::deserialize(&bytes)?.tensors();
        let data = serde_json::to_vec(self)?;
        tensors.push((
            "ppo_v1".into(),
            TensorView::new(Dtype::U8, vec![data.len()], &data)?,
        ));
        let rival_bytes: Vec<u8>;
        if let Some(weights) = rival_weights {
            rival_bytes = weights.iter().flat_map(|w| w.to_le_bytes()).collect();
            tensors.push((
                "league_rival".into(),
                TensorView::new(Dtype::F32, vec![weights.len()], &rival_bytes)?,
            ));
        }
        serialize_to_file(tensors, header.metadata().clone(), &staging)?;
        fs::rename(&staging, path)?;
        Ok(())
    }

    fn load(path: &Path) -> Result<LoadedCheckpoint, Box<dyn Error>> {
        let bytes = fs::read(path)?;
        let safetensors = SafeTensors::deserialize(&bytes)?;
        let tensor = safetensors.tensor("ppo_v1").map_err(|_| {
            "PPO resume requires an atomic ppo_v1 checkpoint (not raw optimizer state or weights)"
        })?;
        let checkpoint: Self = serde_json::from_slice(tensor.data())?;
        let rival = match safetensors.tensor("league_rival") {
            Ok(tensor) if tensor.dtype() == Dtype::F32 => {
                let (chunks, _) = tensor.data().as_chunks::<4>();
                Some(chunks.iter().map(|&b| f32::from_le_bytes(b)).collect())
            }
            _ => None,
        };
        Ok((checkpoint, rival))
    }

    fn restore_tables(
        self,
        starts: &StartSource,
    ) -> Result<(Progress, Vec<Table>, SavedLeague), Box<dyn Error>> {
        if self.tables.len() != TABLES {
            return Err(format!(
                "checkpoint has {} tables, expected {TABLES}",
                self.tables.len()
            )
            .into());
        }
        let tables: Result<Vec<Table>, String> = self
            .tables
            .into_par_iter()
            .map(|saved| -> Result<Table, String> {
                if saved.moves[0].len() != saved.moves[1].len() {
                    return Err("unequal move counts in saved PPO table".to_owned());
                }
                let mut now = starts.rebuild(saved.origin)?;
                for (&m0, &m1) in saved.moves[0].iter().zip(&saved.moves[1]) {
                    let executed = tick_with_moves(&mut now.game, [m0, m1]);
                    for (player, seat) in now.seats.iter_mut().enumerate() {
                        seat.observer.moved(executed[player]);
                    }
                    if now.game.winning_team().is_some() || now.game.turn() >= now.limit {
                        return Err("checkpoint contains a finished active PPO table".to_owned());
                    }
                    for seat in &mut now.seats {
                        seat.update(&now.game);
                    }
                }
                if let Some(script) = &mut now.script {
                    script.advance_to(now.game.turn());
                }
                Ok(Table {
                    origin: saved.origin,
                    now,
                    moves: saved.moves,
                    rng: Rng::with_seed(saved.rng),
                    potential: saved.potential,
                    growth: saved.growth,
                    strategies: saved.strategies.map(|s| s.map(Strategy::from)),
                    has_rival: saved.has_rival,
                    meets_rival: saved.meets_rival,
                })
            })
            .collect();
        Ok((self.progress, tables?, self.league))
    }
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
            let pending = recorder.pending_metrics();
            let mut events = Vec::new();
            let append = |events: &mut Vec<String>, line: &serde_json::Value| {
                use std::io::Write;
                let text = line.to_string();
                if let Err(error) = fs::File::options()
                    .append(true)
                    .create(true)
                    .open(&pending)
                    .and_then(|mut file| writeln!(file, "{text}"))
                {
                    eprintln!("could not journal metrics: {error}");
                }
                events.push(text);
            };
            for job in receiver {
                match job {
                    RecordJob::Metrics(line) => {
                        if active {
                            append(&mut events, &line);
                        }
                    }
                    RecordJob::Gradients {
                        round,
                        step,
                        rows,
                        line,
                    } => {
                        if active {
                            append(&mut events, &line);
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
                            append(&mut events, &line);
                            if let Err(error) = recorder.publish_round(
                                &round,
                                &batches,
                                games,
                                std::mem::take(&mut events),
                            ) {
                                eprintln!("recording stopped at round {}: {error}", round.id);
                                active = false;
                            } else if let Err(error) = fs::remove_file(&pending) {
                                eprintln!("could not clear published metrics: {error}");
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
/// `SHUAI_CHECKPOINT` stores an atomic single-file checkpoint (`ppo_v1` + optimizer tensors).
/// Resuming with `SHUAI_RESUME` restores the exact optimizer, RNGs, active games, and schedule.
/// `SHUAI_RECORD` receives Parquet rounds and measurements.
#[expect(clippy::too_many_lines, reason = "keeps the training loop together")]
pub fn train(
    python: &str,
    first: &Network,
    output: &Path,
    rounds: NonZeroUsize,
    mut rng: Rng,
    origin: &serde_json::Value,
) -> Result<(), Box<dyn Error>> {
    let settings = Settings::from_env()?;
    let path = |name: &str| std::env::var_os(name).map(PathBuf::from);
    let (checkpoint, resume) = (path("SHUAI_CHECKPOINT"), path("SHUAI_RESUME"));
    if checkpoint.as_deref() == Some(output) || resume.as_deref() == Some(output) {
        return Err("use separate paths for inference weights and PPO checkpoints".into());
    }
    let (snapshots, record) = (path("SHUAI_SNAPSHOTS"), path("SHUAI_RECORD"));
    for folder in [&snapshots, &record].into_iter().flatten() {
        fs::create_dir_all(folder)?;
    }
    let gradient_interval =
        std::env::var("SHUAI_GRADIENT_INTERVAL").map_or(Ok(64_usize), |value| value.parse())?;
    let shape = first.shape();
    let schema = first.schema();
    let last_round = rounds.get().min(settings.last_round);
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
        spatial: shape.spatial,
        obs: schema.as_metadata_str().to_owned(),
        settings,
        rng: rng.get_seed(),
        gate: Gate::default(),
    };
    let library = match path("SHUAI_HUMANS") {
        Some(folder) if settings.humans > 0.0 => library::read(&folder)?,
        _ => Vec::new(),
    };
    let train_maps: Vec<Setup> = match path("SHUAI_TRAIN_MAPS") {
        Some(pool_path) => {
            let entries: Vec<shuai_sim::ladder::Map> =
                serde_json::from_slice(&fs::read(&pool_path)?)?;
            entries
                .iter()
                .map(|m| m.text.parse::<Setup>())
                .collect::<Result<Vec<_>, _>>()?
        }
        None => Vec::new(),
    };
    let loaded_checkpoint = if let Some(path) = &resume {
        let (ckpt, rival_weights) = PpoCheckpoint::load(path)?;
        let saved = &ckpt.progress;
        if saved.shape != state.shape
            || saved.spatial != state.spatial
            || saved.obs != state.obs
            || saved.rounds != state.rounds
            || saved.seed != state.seed
            || !saved.settings.matches_for_resume(&settings)
            || saved.round == 0
            || saved.round >= saved.rounds
            || saved.round >= last_round
        {
            return Err(
                "incompatible or complete PPO checkpoint: use the original seed, shape, obs schema, settings, and total rounds"
                    .into(),
            );
        }
        Some((ckpt, rival_weights))
    } else {
        None
    };

    let starts = StartSource::new(library, train_maps, 0.0, settings, schema);
    starts.plan_openings();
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
    let mut league = League::open(snapshots.as_deref(), 0, first)?;
    let (mut tables, resumed) = if let (Some(path), Some((ckpt, rival_weights))) =
        (&resume, loaded_checkpoint)
    {
        let opt_steps = stream.device().load_checkpoint(path)?;
        if opt_steps != ckpt.progress.updates {
            return Err("PPO optimizer step mismatch between checkpoint tensors and state".into());
        }
        let (saved_progress, restored_tables, saved_league) = ckpt.restore_tables(&starts)?;
        state = Progress {
            settings,
            ..saved_progress
        };
        rng = Rng::with_seed(state.rng);
        league = League::open(snapshots.as_deref(), state.round, first)?;
        league.now = saved_league.now;
        if let Some(weights) = rival_weights {
            if settings.league > 0.0 {
                stream.load_rival(&weights)?;
            }
            league.current_weights = Some(weights);
        }
        (restored_tables, true)
    } else {
        stream
            .device()
            .init_optimizer(first.weights(), AVERAGE_KEEP)?;
        let rngs: Vec<Rng> = (0..TABLES).map(|_| rng.fork()).collect();
        let tables: Vec<Table> = (rngs.into_par_iter().enumerate())
            .map(|(index, rng)| {
                let has_rival = (2 * index + 2).is_multiple_of(RIVAL_STRIDE);
                Table::new(&starts, settings, has_rival, rng)
            })
            .collect();
        (tables, false)
    };
    let recorder = record
        .map(|root| {
            let config = json!({
                "schema": 2,
                "trainer": "ppo",
                "seed": state.seed,
                "rounds": state.rounds,
                "shape": state.shape,
                "spatial": state.spatial,
                "obs": state.obs,
                "tables": TABLES,
            });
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

    let mut team = Team::on(&cores);
    if !resumed {
        if settings.league > 0.0 {
            let rival = league.pick(&mut rng).to_vec();
            stream.load_rival(&rival)?;
            league.current_weights = Some(rival);
        }
        if settings.burn_in > 0 {
            play(
                &mut stream,
                &mut team,
                &mut tables,
                &starts,
                settings,
                settings.burn_in,
                &mut Rollout::default(),
            )?;
        }
    }
    let profile = std::env::var("SHUAI_PROFILE").as_deref() == Ok("1");
    let started = Instant::now();
    while state.round < last_round {
        let progress = state.round as f32 / state.rounds as f32;
        starts.set_progress(if settings.gated_curriculum {
            state.gate.progress()
        } else {
            progress
        });
        if settings.league > 0.0 && state.round > 0 && state.round.is_multiple_of(League::ROUNDS) {
            let rival = league.pick(&mut rng).to_vec();
            stream.load_rival(&rival)?;
            league.current_weights = Some(rival);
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
            &starts,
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
        let (mean, deviation) = spread(&decisions, settings);
        let grader = Grader {
            settings: Settings {
                entropy: settings.entropy_at(progress),
                ..settings
            },
            teaches_policy,
            mean,
            deviation,
        };
        let mut pools =
            training_pools(&decisions, mean, deviation, settings.keep_percent, settings);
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
                let policy_denom = part.policy_boards.max(1.0);
                let critic_denom = part.critic_boards.max(1.0);
                if part.policy_boards > 0.0 {
                    first_kl.get_or_insert(part.kl / policy_denom);
                }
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
                        run_id: writer.run_id.clone(),
                        attempt_id: writer.attempt_id,
                        round_id: state.round,
                        optimizer_step: state.updates,
                        epoch,
                        learning_rate,
                        gradient_norm: norm,
                        grad_clip: settings.grad_clip,
                        samples: part.policy_boards,
                        policy_loss: part.policy_loss / policy_denom,
                        entropy: part.entropy / policy_denom,
                        uniform_entropy: part.uniform_entropy / policy_denom,
                        kl: part.kl / policy_denom,
                        ratio_outside_clip: part.clipped / policy_denom,
                        value_mse: part.value_error / critic_denom,
                        win_mse: part.win_error / critic_denom,
                        hidden_samples: part.hidden,
                        policy_logit_span: part.logit_span / policy_denom,
                        policy_grad_rms: (part.policy_gradient_sq / policy_denom).sqrt(),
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

        if settings.gated_curriculum {
            let (decided, open) = (rollout.tally.iter()).fold((0, 0), |(decided, open), one| {
                (decided + one.decided, open + one.open)
            });
            state.gate.count(decided, open);
        }

        let updates = (state.updates - before) as f32;
        let policy_mean = |sum: f32| sum / total.policy_boards.max(1.0);
        let critic_mean = |sum: f32| sum / total.critic_boards.max(1.0);
        let games = |tier: Tier| {
            let one = rollout.tally[tier as usize];
            let ticks = one.ticks.checked_div(one.decided as u64).unwrap_or(0);
            json!({"decided": one.decided, "open": one.open, "ticks": ticks,
                "rival_games": one.rival[0], "rival_beaten": one.rival[1]})
        };
        stream.device().end_round();
        let learned = clock.elapsed().as_secs_f32() - played;
        let value_explained = explained(&decisions, settings);
        let line = json!({
            "run_id": recorder.as_ref().map(|w| &w.run_id),
            "attempt_id": recorder.as_ref().map(|w| w.attempt_id),
            "round": state.round,
            "seconds": started.elapsed().as_secs_f32(),
            "played_s": played,
            "learned_s": learned,
            "updates": updates,
            "step": state.updates,
            "policy_share": total.policy_boards / total.boards.max(1.0),
            "taught_share": total.taught / total.boards.max(1.0),
            "policy_loss": policy_mean(total.policy_loss),
            "kl": policy_mean(total.kl),
            "first_kl": first_kl,
            "clipped": policy_mean(total.clipped),
            "entropy": policy_mean(total.entropy),
            "uniform_entropy": policy_mean(total.uniform_entropy),
            "value_mse": critic_mean(total.value_error),
            "win_mse": critic_mean(total.win_error),
            "economy_mse": total.economy_error.map(critic_mean),
            "still_economy_mse": total.still_error.map(critic_mean),
            "dream": dreamt.iter().map(|one| one.show()).collect::<Vec<_>>(),
            "hidden_nll": total.hidden_nll / total.hidden.max(1) as f32,
            "stage": settings.gated_curriculum.then_some(state.gate.stage),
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

        if state.round == 1 || state.round.is_multiple_of(SAVE) || state.round == last_round {
            if let Some(writer) = &recorder {
                writer.flush();
            }
            let average = stream.device().export_average()?.to_vec();
            let mut origin = origin.clone();
            origin["settings"] = serde_json::json!(settings);
            origin["round"] = serde_json::json!(state.round);
            origin["run_id"] = serde_json::json!(recorder.as_ref().map(|writer| &writer.run_id));
            let snapshot = state.round.is_multiple_of(5 * SAVE);
            let retain = state.round == last_round || (snapshot && snapshots.is_some());
            save(output, shape, schema, &average, origin, retain)?;
            if snapshot {
                league.past.push((state.round, average));
            }
            if let Some(folder) = &snapshots
                && (state.round.is_multiple_of(5 * SAVE) || state.round == last_round)
            {
                let path = folder.join(format!("round-{:05}.safetensors", state.round));
                shuai_store::models::link_output(
                    &shuai_store::directory().map_err(|e| e.to_string())?,
                    output,
                    &path,
                )
                .map_err(|e| e.to_string())?;
            }
            if let Some(path) = &checkpoint {
                state.rng = rng.get_seed();
                let ckpt = PpoCheckpoint::capture(&state, &tables, &league);
                ckpt.save_atomic(path, &mut stream, league.current_weights.as_deref())?;
            }
        }
        if profile {
            eprintln!("[ppo {}] through save={:?}", state.round, clock.elapsed());
        }
    }
    drop(recorder);
    Ok(())
}

/// The snapshots of a run that its policy keeps playing, so that it does not forget how to beat
/// what it beat before.
struct League {
    past: Vec<(usize, Vec<f32>)>,
    /// Frozen networks from `SHUAI_LEAGUE`, which may play in other ways than this run.
    guests: Vec<(String, Vec<f32>)>,
    /// The round of the snapshot that plays, or the name of the guest.
    now: serde_json::Value,
    /// Currently loaded rival weights on device, persisted in checkpoints for bit-exact resume.
    current_weights: Option<Vec<f32>>,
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
                let net = Network::decode(&file)?;
                if net.schema() != first.schema() {
                    return Err(
                        format!("snapshot round {number} has incompatible obs schema").into(),
                    );
                }
                past.push((number, net.weights().to_vec()));
            }
        }
        let mut guests = Vec::new();
        if let Some(folder) = std::env::var_os("SHUAI_LEAGUE") {
            let mut paths = (fs::read_dir(folder)?)
                .map(|file| file.map(|file| file.path()))
                .collect::<Result<Vec<_>, _>>()?;
            paths.sort();
            for path in paths {
                if path.extension().is_some_and(|ext| ext == "json") {
                    continue;
                }
                let mut guest = Network::decode(&fs::read(&path)?)?;
                if guest.schema() != first.schema() {
                    return Err(format!("{} has incompatible obs schema", path.display()).into());
                }
                if guest.shape().dynamics == 0 {
                    // It only plays, so its dynamics do not matter.
                    guest = guest.with_dynamics(first.shape().dynamics, &mut Rng::with_seed(0));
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
            current_weights: None,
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

type Played = (
    Vec<Vec<Decision>>,
    Vec<([f32; 2], [f32; RESOURCES], Economy)>,
);

/// Plays `ticks` ticks of all games.
///
/// Returns the decisions of each tick, and the critic's estimates + resources for the positions
/// after them. While the card answers one half of the games, the host moves the other half.
fn play(
    stream: &mut Stream,
    team: &mut Team,
    tables: &mut [Table],
    starts: &StartSource,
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
                    play_table(table, outputs, starts, settings, rollout.recording);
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
                        economy,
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

/// Computes exact `(probs, log_probs)` from scaled `logits` in `f64` without probability floors.
fn log_softmax_into(logits: &[f32], probs: &mut Vec<f32>, logs: &mut Vec<f32>) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f64;
    for &logit in logits {
        sum += f64::from(logit - max).exp();
    }
    let lse = f64::from(max) + sum.ln();
    probs.clear();
    logs.clear();
    probs.reserve(logits.len());
    logs.reserve(logits.len());
    for &logit in logits {
        #[expect(clippy::cast_possible_truncation, reason = "log-softmax fits in f32")]
        let log_p = (f64::from(logit) - lse) as f32;
        logs.push(log_p);
        probs.push(log_p.exp());
    }
}

/// Computes exact `(probs, log_probs)` for `actions` from BF16 outputs.
fn action_distribution(outputs: &[Bf16], actions: &[u16], sharpness: f32) -> (Vec<f32>, Vec<f32>) {
    let scaled: Vec<f32> = actions
        .iter()
        .map(|&action| {
            let raw = if usize::from(action) == PASS {
                mean_output(outputs, Answer::pass_outputs())
            } else {
                f32::from(outputs[Answer::action_output(action.into())])
            };
            raw * sharpness
        })
        .collect();
    let (mut probs, mut logs) = (
        Vec::with_capacity(actions.len()),
        Vec::with_capacity(actions.len()),
    );
    log_softmax_into(&scaled, &mut probs, &mut logs);
    (probs, logs)
}

#[expect(clippy::too_many_lines, reason = "one tick reads best in order")]
fn play_table(
    table: &mut Table,
    outputs: &[Bf16],
    starts: &StartSource,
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
        let (chances, log_probs) = action_distribution(outputs, &actions, settings.sharpness);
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
        let old_log_prob = log_probs[choice];
        Decision {
            chances,
            old_log_prob,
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
            is_terminated: false,
            is_truncated: false,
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
        table.moves[player].push(chosen[player]);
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
    let is_terminated = winner.is_some();
    let is_truncated = !is_terminated && ticks >= now.limit;
    let is_last = is_terminated || is_truncated;
    if let Some(place) = GROWTH.iter().position(|&turn| turn == ticks) {
        table.growth[place] = policy_land(&now.game, &table.strategies);
    }
    let result = match winner {
        Some(0) => 1.0,
        Some(_) => -1.0,
        None => 0.0,
    };
    let collapse_potential = is_terminated || (is_truncated && settings.truncate_as_terminal);
    let potential = if collapse_potential {
        0.0
    } else {
        now.potential()
    };
    let shaped = result + settings.shape(table.potential, potential);
    table.potential = potential;
    for (decision, sign) in decisions.iter_mut().zip([1.0, -1.0]) {
        decision.rewards = [sign * shaped, sign * result];
        decision.is_terminated = is_terminated;
        decision.is_truncated = is_truncated;
    }
    if is_terminated {
        // The winner takes everything, which is where the economy ends.
        let (lands, armies) = count_resources(&now.game);
        for (player, decision) in decisions.iter_mut().enumerate() {
            let (all_land, all_army) = (lands[0] + lands[1], armies[0] + armies[1]);
            let (land, army) = match winner {
                Some(one) if one == player => ([all_land, 0], [all_army, 0]),
                _ => ([0, all_land], [0, all_army]),
            };
            decision.economy_target = [resources(land, army); HORIZONS.len()];
        }
    } else if is_truncated {
        for decision in &mut decisions {
            decision.economy_target = decision.expected;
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
        is_decided: is_terminated,
        ticks,
    });
    if is_last {
        table.restart(starts, settings);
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

/// Fills in the advantages and targets with generalized advantage estimation.
fn judge(
    rounds: &mut [Vec<Decision>],
    last: &[([f32; 2], [f32; RESOURCES], Economy)],
    settings: Settings,
) {
    let mut next: Vec<[f32; 2]> = last.iter().map(|one| one.0).collect();
    foresee_economy(rounds, last);
    let mut advantages = vec![[0.0_f32; 2]; last.len()];
    for decisions in rounds.iter_mut().rev() {
        for ((decision, next), advantages) in
            decisions.iter_mut().zip(&mut next).zip(&mut advantages)
        {
            let now = [decision.value, decision.win];
            if decision.is_truncated && !settings.truncate_as_terminal {
                // Masked truncation boundary (Average Joe convention): do not bootstrap from
                // the restarted game's state and do not treat timeout as a 0-value terminal.
                // Setting `advantages = 0` and `*next = now` lets step `t - 1` bootstrap cleanly
                // from `V(s_t)` while step `t` itself is masked out of policy/critic loss.
                advantages[0] = 0.0;
                advantages[1] = 0.0;
                decision.advantage = 0.0;
                decision.value_target = now[0];
                decision.win_target = f32::midpoint(now[1], 1.0).clamp(0.0, 1.0);
                *next = now;
                continue;
            }
            for kind in 0..2 {
                let keep = if decision.is_last() {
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
fn foresee_economy(rounds: &mut [Vec<Decision>], last: &[([f32; 2], [f32; RESOURCES], Economy)]) {
    /// How much a target trusts what came later over the next prediction.
    const TRUST: f32 = 0.97;
    // The resources, predictions and targets after the tick.
    let mut later: Vec<([f32; RESOURCES], Economy, Economy)> =
        last.iter().map(|one| (one.1, one.2, one.2)).collect();
    for decisions in rounds.iter_mut().rev() {
        for (decision, (reached, expected, target)) in decisions.iter_mut().zip(&mut later) {
            if !decision.is_last() {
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
            *reached = decision.economy;
            *expected = decision.expected;
            *target = decision.economy_target;
        }
    }
}

/// Returns whether a decision is eligible for on-policy PPO updates and advantage stats.
fn is_active_policy(decision: &Decision, settings: Settings) -> bool {
    decision.source == Source::Policy && (!decision.is_truncated || settings.truncate_as_terminal)
}

/// Returns the decisions to learn from, apart for each chip that keeps their observations.
///
/// Below 100 percent, each chip keeps its proportional share of teacher decisions and fills
/// the rest with the policy decisions that have the largest `|normalized advantage|`, preventing
/// teacher decisions from starving policy learning.
fn training_pools(
    decisions: &[Decision],
    mean: f32,
    deviation: f32,
    percent: usize,
    settings: Settings,
) -> [Vec<u32>; CHIPS] {
    let mut pools = [const { Vec::new() }; CHIPS];
    for index in 0..decisions.len() {
        pools[chip_of(index)].push(u32::try_from(index).expect("a round fits in u32"));
    }
    if percent < 100 {
        for pool in &mut pools {
            let keep = pool.len() / (100 / percent);
            let mut policy = Vec::new();
            let mut teacher = Vec::new();
            let mut other = Vec::new();
            for &i in pool.iter() {
                let d = &decisions[i as usize];
                if is_active_policy(d, settings) {
                    policy.push(i);
                } else if d.source == Source::Teacher {
                    teacher.push(i);
                } else {
                    other.push(i);
                }
            }
            let keep_teacher = (teacher.len() * percent / 100).min(keep);
            let keep_policy = (keep - keep_teacher).min(policy.len());
            if keep_policy < policy.len() {
                let magnitude =
                    |i: u32| ((decisions[i as usize].advantage - mean) / deviation).abs();
                policy.select_nth_unstable_by(keep_policy, |&i, &j| {
                    magnitude(j).total_cmp(&magnitude(i)).then(i.cmp(&j))
                });
                policy.truncate(keep_policy);
            }
            pool.clear();
            pool.extend_from_slice(&policy);
            if keep_teacher > 0 {
                let stride = teacher.len();
                for k in 0..keep_teacher {
                    pool.push(teacher[k * stride / keep_teacher]);
                }
            }
            if pool.len() < keep {
                let need = keep - pool.len();
                let extra_teacher: Vec<u32> = teacher
                    .iter()
                    .copied()
                    .filter(|i| !pool.contains(i))
                    .take(need)
                    .collect();
                pool.extend(extra_teacher);
            }
            if pool.len() < keep {
                let need = keep - pool.len();
                pool.extend(other.into_iter().take(need));
            }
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

fn spread(decisions: &[Decision], settings: Settings) -> (f32, f32) {
    let own = || {
        decisions
            .iter()
            .filter(|one| is_active_policy(one, settings))
    };
    let count = own().count().max(1) as f32;
    let mean = own().map(|one| one.advantage).sum::<f32>() / count;
    let square = own().map(|one| (one.advantage - mean).powi(2)).sum::<f32>();
    (mean, (square / count).sqrt().max(1e-6))
}

/// Returns the share of the variance of the returns that the critic predicted on policy decisions.
fn explained(decisions: &[Decision], settings: Settings) -> f32 {
    let own = || {
        decisions
            .iter()
            .filter(|one| is_active_policy(one, settings))
    };
    let count = own().count().max(1) as f32;
    let mean = own().map(|one| one.value_target).sum::<f32>() / count;
    let (missed, spread) = own().fold((0.0, 0.0), |(missed, spread), one| {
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
    scaled: Vec<f32>,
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
        if decision.source == Source::Rival
            || (decision.is_truncated && !settings.truncate_as_terminal)
        {
            lesson.finish(0.0, slopes);
            return Score {
                boards: 1.0,
                ..Score::default()
            };
        }
        let answer = lesson.answer();
        scratch.scaled.clear();
        let mut min_raw = f32::INFINITY;
        let mut max_raw = f32::NEG_INFINITY;
        for &action in &decision.actions {
            let value = answer.action(action.into());
            min_raw = min_raw.min(value);
            max_raw = max_raw.max(value);
            scratch.scaled.push(value * settings.sharpness);
        }
        let logit_span = max_raw - min_raw;
        log_softmax_into(&scratch.scaled, &mut scratch.chances, &mut scratch.logs);
        let mut policy_gradient_sq = 0.0;
        let mut entropy = 0.0;
        for (&chance, &log) in scratch.chances.iter().zip(&scratch.logs) {
            if chance > 0.0 {
                entropy -= chance * log;
            }
        }
        let is_taught = decision.source == Source::Teacher;
        let advantage = (decision.advantage - mean) / deviation;
        let change = scratch.logs[decision.choice] - decision.old_log_prob;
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
            if before > 0.0 {
                kl += before * (before.ln() - log);
            }
            let is_choice = f32::from(u8::from(number == decision.choice));
            let slope = if is_taught {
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
        let found = lesson.learn_truth(&decision.truth, settings.truth);
        if is_taught {
            lesson.finish(1.0 / BOARDS as f32, slopes);
            return Score {
                boards: 1.0,
                taught: 1.0,
                taught_chance: scratch.chances[decision.choice],
                ..Score::default()
            };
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
        lesson.finish(1.0 / BOARDS as f32, slopes);
        let is_hidden = f32::from(u8::from(!decision.truth.is_known));
        Score {
            boards: 1.0,
            policy_boards: 1.0,
            critic_boards: 1.0,
            taught: 0.0,
            taught_chance: 0.0,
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
    use crate::curriculum::distance_stage;
    use shuai_search::softmax;

    use crate::loss::logits;

    fn decision(value: f32, reward: f32, is_last: bool) -> Decision {
        Decision {
            actions: vec![0, u16::try_from(PASS).unwrap()],
            choice: 0,
            chances: vec![0.5; 2],
            old_log_prob: 0.5_f32.ln(),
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
            is_terminated: is_last,
            is_truncated: false,
            source: Source::Policy,
            advantage: 0.0,
            value_target: 0.0,
            win_target: 0.0,
        }
    }

    #[test]
    fn the_gate_follows_the_share_of_decided_games() {
        let mut gate = Gate::default();
        for _ in 0..40 {
            gate.count(50, 50);
        }
        assert_eq!(gate.stage, 0);
        for _ in 0..200 {
            gate.count(90, 10);
        }
        assert_eq!(gate.stage, DISTANCE_STAGES.len() - 1);
        for (stage, &expected) in DISTANCE_STAGES.iter().enumerate() {
            let gate = Gate {
                stage,
                decided: 0.0,
            };
            assert_eq!(distance_stage(gate.progress()), expected);
        }
        gate.count(0, 0);
        assert_eq!(gate.stage, DISTANCE_STAGES.len() - 1);
        for _ in 0..200 {
            gate.count(0, 100);
        }
        assert_eq!(gate.stage, 0);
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
        let sharp: Vec<f32> = (logits(answer, &actions).iter())
            .map(|logit| logit * settings.sharpness)
            .collect();
        let (probs, logs) = action_distribution(&outputs, &actions, settings.sharpness);
        let expected = softmax(&sharp);
        assert_eq!(probs.len(), expected.len());
        for ((&p, &lp), &exp_p) in probs.iter().zip(&logs).zip(&expected) {
            assert!((p - exp_p).abs() < 1e-6, "p={p} exp={exp_p}");
            assert!((lp.exp() - p).abs() < 1e-7, "lp={lp} p={p}");
        }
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
        let (mean, deviation) = spread(&decisions, Settings::default());
        for (percent, places) in [
            (100, &[0, 1, 2, 3, 4, 5, 6, 7][..]),
            (50, &[0, 2, 3, 5]),
            (25, &[2, 3]),
        ] {
            let pools = training_pools(&decisions, mean, deviation, percent, Settings::default());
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
        let mut pools = training_pools(&decisions, 0.0, 1.0, 100, Settings::default());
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
        judge(
            &mut rounds,
            &[([0.8, 0.8], [0.0; RESOURCES], Economy::default())],
            settings,
        );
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
            .map(|seed| Start::new(seed, 1.0, 1.0, ObservationSchema::SeatTiePriority))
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

    #[test]
    fn truncation_masks_boundary_and_preserves_prior_step_bootstrap() {
        let settings = Settings {
            gamma: 0.9,
            lambda: 0.5,
            truncate_as_terminal: false,
            ..Settings::default()
        };
        let mut trunc = decision(0.7, 0.0, false);
        trunc.is_truncated = true;
        let mut rounds = [
            vec![decision(0.2, 0.1, false)],
            vec![trunc],
            // Restarted game on same table has completely unrelated value -0.9.
            vec![decision(-0.9, 0.0, false)],
        ];
        judge(
            &mut rounds,
            &[([0.0, 0.0], [0.0; RESOURCES], Economy::default())],
            settings,
        );
        // Step 1 (truncated boundary) is masked: zero advantage, value_target == V(s_1).
        assert_eq!(rounds[1][0].advantage, 0.0);
        assert_eq!(rounds[1][0].value_target, 0.7);
        // Step 0 bootstraps cleanly from V(s_1) = 0.7 without leaking the restarted game's -0.9!
        let expected_a0 = 0.1 + 0.9 * 0.7 - 0.2;
        assert!((rounds[0][0].advantage - expected_a0).abs() < 1e-6);
    }

    #[test]
    fn teacher_does_not_starve_policy_under_keep_percent_25() {
        // Replicate Group D's ~24% teacher mix under keep_percent=25: previously teachers filled
        // 96% of the kept batch! With proportional reservation, teachers stay at ~24%.
        let decisions: Vec<Decision> = (0..BOARDS)
            .map(|i| {
                let mut d = decision(0.0, 0.0, false);
                d.source = if i % 4 == 0 {
                    Source::Teacher
                } else {
                    Source::Policy
                };
                d.advantage = (i % 17) as f32;
                d
            })
            .collect();
        let settings = Settings::default();
        let (mean, deviation) = spread(&decisions, settings);
        let pools = training_pools(&decisions, mean, deviation, 25, settings);
        let kept: Vec<&Decision> = pools
            .iter()
            .flatten()
            .map(|&idx| &decisions[idx as usize])
            .collect();
        let policy_kept = kept.iter().filter(|d| d.source == Source::Policy).count();
        let teacher_kept = kept.iter().filter(|d| d.source == Source::Teacher).count();
        assert_eq!(kept.len(), BOARDS / 4);
        assert_eq!(teacher_kept, (BOARDS / 4) / 4);
        assert_eq!(policy_kept, kept.len() - teacher_kept);
    }

    #[test]
    fn mixed_batch_reports_true_policy_entropy_and_zeroes_rival_and_truncated_gradients() {
        let settings = Settings {
            imitate: 1.0,
            entropy: 0.01,
            value: 1.0,
            win: 1.0,
            truth: 0.1,
            ..Settings::default()
        };
        let mut policy = decision(0.0, 0.0, false);
        policy.advantage = 0.5;
        let mut teacher = decision(0.0, 0.0, false);
        teacher.source = Source::Teacher;
        let mut rival = decision(0.0, 0.0, false);
        rival.source = Source::Rival;
        let mut trunc = decision(0.0, 0.0, false);
        trunc.is_truncated = true;
        let decisions = [policy, teacher, rival, trunc];

        let outputs = vec![Bf16::default(); 4 * BOARD_OUTPUTS];
        let mut slopes = vec![Bf16::default(); 4 * BOARD_OUTPUTS];
        let grader = Grader {
            settings,
            teaches_policy: true,
            mean: 0.0,
            deviation: 1.0,
        };
        let score = grader.grade(
            &mut Team::new(1),
            &decisions,
            &[0, 1, 2, 3],
            Batch {
                outputs: &outputs,
                slopes: &mut slopes,
            },
        );
        assert_eq!(score.boards, 4.0);
        assert_eq!(score.policy_boards, 1.0);
        assert_eq!(score.critic_boards, 1.0);
        assert_eq!(score.taught, 1.0);
        // True policy entropy on 2 uniform actions is ln(2) ≈ 0.693, NOT diluted by 4x!
        assert!((score.entropy / score.policy_boards - 2.0_f32.ln()).abs() < 1e-5);
        // Rival (board 2) and truncated (board 3) must receive exact zero gradients.
        assert!(
            slopes[2 * BOARD_OUTPUTS..4 * BOARD_OUTPUTS]
                .iter()
                .all(|&s| f32::from(s) == 0.0)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies finite differences across policy, entropy, value and win heads"
    )]
    fn ppo_grader_matches_finite_differences_for_policy_entropy_value_and_win() {
        let settings = Settings {
            clip: 0.2,
            entropy: 0.05,
            value: 2.0,
            win: 1.5,
            truth: 0.0,
            economy: 0.0,
            sharpness: 1.5,
            ..Settings::default()
        };
        let mut rng = Rng::with_seed(123);
        let mut outputs = vec![Bf16::default(); BOARD_OUTPUTS];
        let actions = vec![0, 1, 2, u16::try_from(PASS).unwrap()];
        for &a in &actions {
            let v = Bf16::from(rng.f32() - 0.5);
            if usize::from(a) == PASS {
                for slot in Answer::pass_outputs() {
                    outputs[slot] = v;
                }
            } else {
                outputs[Answer::action_output(a.into())] = v;
            }
        }
        let (chances, log_probs) = action_distribution(&outputs, &actions, settings.sharpness);
        let mut d = decision(0.1, 0.0, false);
        d.actions = actions;
        d.choice = 1;
        d.chances = chances;
        d.old_log_prob = log_probs[1];
        d.advantage = 0.7;
        d.value_target = 0.4;
        d.win_target = 0.8;

        // Slightly shift logits so ratio != 1.0 while staying unclipped.
        let mut shifted = outputs.clone();
        shifted[Answer::action_output(1)] =
            Bf16::from(f32::from(shifted[Answer::action_output(1)]) + 0.05);
        let mut slopes = vec![Bf16::default(); BOARD_OUTPUTS];
        let grader = Grader {
            settings,
            teaches_policy: true,
            mean: 0.0,
            deviation: 1.0,
        };
        grader.grade(
            &mut Team::new(1),
            std::slice::from_ref(&d),
            &[0],
            Batch {
                outputs: &shifted,
                slopes: &mut slopes,
            },
        );

        let total_loss = |buf: &[Bf16]| -> f64 {
            let scaled: Vec<f32> = d
                .actions
                .iter()
                .map(|&a| {
                    let raw = if usize::from(a) == PASS {
                        mean_output(buf, Answer::pass_outputs())
                    } else {
                        f32::from(buf[Answer::action_output(a.into())])
                    };
                    raw * settings.sharpness
                })
                .collect();
            let (mut probs, mut logs) = (Vec::new(), Vec::new());
            log_softmax_into(&scaled, &mut probs, &mut logs);
            let ratio = f64::from((logs[d.choice] - d.old_log_prob).clamp(-10.0, 10.0).exp());
            let adv = f64::from(d.advantage);
            let clip = f64::from(settings.clip);
            let ppo = -(ratio * adv).min(ratio.clamp(1.0 - clip, 1.0 + clip) * adv);
            let ent: f64 = probs
                .iter()
                .zip(&logs)
                .map(|(&p, &lp)| -f64::from(p) * f64::from(lp))
                .sum();
            let val = f64::from(mean_output(buf, Answer::value_outputs()));
            let val_loss =
                0.5 * f64::from(settings.value) * (val - f64::from(d.value_target)).powi(2);
            let win_logit = f64::from(mean_output(buf, Answer::win_outputs()));
            let win_p = 1.0 / (1.0 + (-win_logit).exp());
            let wt = f64::from(d.win_target);
            let win_loss =
                -f64::from(settings.win) * (wt * win_p.ln() + (1.0 - wt) * (1.0 - win_p).ln());
            (ppo - f64::from(settings.entropy) * ent + val_loss + win_loss) / BOARDS as f64
        };

        let eps = 1.0 / 64.0_f32;
        for slot in [
            Answer::action_output(0),
            Answer::action_output(1),
            Answer::value_outputs().next().unwrap(),
            Answer::win_outputs().next().unwrap(),
        ] {
            let mut hi = shifted.clone();
            let mut lo = shifted.clone();
            hi[slot] = Bf16::from(f32::from(shifted[slot]) + eps);
            lo[slot] = Bf16::from(f32::from(shifted[slot]) - eps);
            let dx = f64::from(f32::from(hi[slot]) - f32::from(lo[slot]));
            let fd = (total_loss(&hi) - total_loss(&lo)) / dx;
            let got = f64::from(f32::from(slopes[slot]));
            assert!(
                (fd - got).abs() < 2e-5 + 0.05 * fd.abs(),
                "slot {slot}: fd={fd} got={got}"
            );
        }
    }

    #[test]
    fn settings_validation_rejects_invalid_hyperparameters() {
        for bad in [
            "ticks=0",
            "epochs=0",
            "clip=0.0",
            "rate=-1e-4",
            "grad_clip=0.0",
            "sharpness=0.0",
            "gamma=0.0",
            "gamma=1.1",
            "lambda=-0.1",
            "lesson=0.6,rival=0.5",
            "dreams=16,dream_steps=64,ticks=64",
        ] {
            assert!(Settings::parse(bad).is_err(), "expected error for `{bad}`");
        }
        Settings::parse("ticks=64,keep_percent=25,lesson=0.35,rival=0.25").unwrap();
    }

    #[test]
    fn ppo_checkpoint_round_trips_active_tables_and_strategies_bit_for_bit() {
        let starts = StartSource::new(
            Vec::new(),
            Vec::new(),
            0.25,
            Settings::default(),
            ObservationSchema::SeatTiePriority,
        );
        let settings = Settings {
            lesson: 0.5,
            rival: 0.5,
            ..Settings::default()
        };
        let mut rng = Rng::with_seed(99);
        let mut table = Table::new(&starts, settings, true, rng.fork());
        for _ in 0..6 {
            let chosen = [0, 1].map(|p| {
                table.now.seats[p]
                    .observer
                    .actions()
                    .next()
                    .and_then(|a| table.now.seats[p].observer.frame().attack(a))
            });
            for p in 0..2 {
                table.moves[p].push(chosen[p]);
            }
            let executed = tick_with_moves(&mut table.now.game, chosen);
            for (p, seat) in table.now.seats.iter_mut().enumerate() {
                seat.observer.moved(executed[p]);
                seat.update(&table.now.game);
            }
            if table.now.game.winning_team().is_some() {
                break;
            }
        }
        let saved = SavedTable {
            origin: table.origin,
            moves: table.moves.clone(),
            rng: table.rng.get_seed(),
            potential: table.potential,
            growth: table.growth,
            strategies: table
                .strategies
                .each_ref()
                .map(|s| s.as_ref().map(|one| one.snapshot().into())),
            has_rival: table.has_rival,
            meets_rival: table.meets_rival,
        };
        let json = serde_json::to_vec(&saved).unwrap();
        let restored_saved: SavedTable = serde_json::from_slice(&json).unwrap();
        let mut now = starts.rebuild(restored_saved.origin).unwrap();
        for (&m0, &m1) in restored_saved.moves[0].iter().zip(&restored_saved.moves[1]) {
            let executed = tick_with_moves(&mut now.game, [m0, m1]);
            for (p, seat) in now.seats.iter_mut().enumerate() {
                seat.observer.moved(executed[p]);
                seat.update(&now.game);
            }
        }
        for p in 0..2 {
            let (mut a, mut b) = (
                vec![Bf16::default(); crate::device::BOARD_INPUTS],
                vec![Bf16::default(); crate::device::BOARD_INPUTS],
            );
            table.now.seats[p].encode(&mut a);
            now.seats[p].encode(&mut b);
            assert_eq!(a, b);
        }
        let [s0, _] = restored_saved.strategies;
        assert_eq!(
            table.strategies[0].as_ref().map(Strategy::snapshot),
            s0.map(Strategy::from).as_ref().map(Strategy::snapshot)
        );
    }

    fn first_maps(count: u64) -> Vec<Setup> {
        (0..count).map(|seed| random_map(&[1, 2], seed)).collect()
    }

    #[test]
    fn a_late_player_is_behind_after_the_opening() {
        let rules = StartRules {
            pool: MapPool::new(first_maps(2)),
            late_start: 1.0,
            ..StartRules::default()
        };
        let mut gaps = Vec::new();
        for seed in 0..40 {
            let start = Start::with_rules(seed, 1.0, 0.0, ObservationSchema::default(), &rules);
            if start.game.turn() == 50 {
                let (lands, armies) = count_resources(&start.game);
                gaps.push(lands[0].abs_diff(lands[1]));
                // Waiting costs land, but no player loses the army of its general.
                assert!(armies.iter().all(|&army| army > 20), "{armies:?}");
            }
        }
        gaps.sort_unstable();
        assert!(gaps.len() > 20 && gaps[gaps.len() / 2] >= 4, "{gaps:?}");
    }

    #[test]
    fn cheap_cities_change_only_their_price() {
        let maps = first_maps(2);
        let start = |cheap_cities| {
            let rules = StartRules {
                pool: MapPool::new(maps.clone()),
                cheap_cities,
                ..StartRules::default()
            };
            Start::with_rules(3, 1.0, 0.0, ObservationSchema::default(), &rules).setup
        };
        let (usual, cheap) = (start(0.0), start(1.0));
        assert_eq!(usual.generals, cheap.generals);
        assert_eq!(usual.mountains, cheap.mountains);
        for (usual, cheap) in usual.cities.iter().zip(&cheap.cities) {
            assert_eq!(usual.tile, cheap.tile);
            assert!((0..=usual.army).contains(&cheap.army));
        }
        assert_ne!(usual.cities, cheap.cities);
    }
}
