use std::cell::RefCell;
use std::collections::VecDeque;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use fastrand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use shuai_net::{
    Answer, Network, ObservationSchema, PASS, SelfPlayCandidate, Thoughts,
    propose_selfplay_candidates,
};
use shuai_sim::opening::{Opening, ROUND};
use shuai_sim::prelude::*;

use crate::bf16::Bf16;
use crate::compare::play_all;
use crate::curriculum::{Tier, build_game, sample_tier};
use crate::device::{BOARD_INPUTS, BOARD_OUTPUTS, BOARDS, Batch, Device};
use crate::loss::{Lesson, Truth, logits};
use crate::optimizer::Optimizer;
use crate::profile::{RoundProfile, TableTiming};
use crate::save;
use crate::seat::{Labels, Seat, encode_observer};
use shuai_search::{sigmoid, softmax, tick_with_moves};

mod checkpoint;
pub(crate) mod recording;

const MIN_EPISODES: usize = 16;
const TABLES: usize = BOARDS / 2;
/// The turns that all games play between two learning rounds.
const TURNS: usize = 128;
/// Training batches taken from completed decisive self-play episodes each round.
const BATCHES_PER_ROUND: usize = 64;
/// Maximum completed decisive episodes kept in the rolling self-play buffer.
const BUFFER_CAPACITY: usize = 4096;
/// Concurrent episode readers for fast decorrelated batch generation.
const READERS: usize = 2 * BOARDS;
/// Default number of candidates evaluated on N300d per non-trivial self-play decision.
const DEFAULT_SP_CANDIDATES: usize = 6;
/// Multi-step belief rollout horizon for each self-play candidate.
const ROLLOUT_STEPS: usize = 8;
/// Scale converting search Q-value advantage into Gumbel-Zero completed-Q policy logits.
const Q_SCALE: f32 = 35.0;
/// Maximum prior logit gap allowed among evaluated candidates so sharp priors never drown out Q.
const PRIOR_SPAN: f32 = 2.0;
/// Per-turn discount for terminal win targets so faster wins rank higher.
const GAMMA: f32 = 0.998;
/// Peak learning rate for Gumbel-Zero search-guided self-play.
const PEAK_RATE: f32 = 4e-4;
const WARMUP_STEPS: f32 = 64.0;
/// Soft entropy floor: applies gentle repulsion only when policy entropy drops below this target.
const ENTROPY_FLOOR: f32 = 2.3;
const ENTROPY_FLOOR_STRENGTH: f32 = 0.03;
const LOGIT_L2_WEIGHT: f32 = 0.0005;
const WIN_WEIGHT: f32 = 1.5;
const LOSER_POLICY_WEIGHT: f32 = 0.45;
const MOST_GRADIENT: f32 = 0.5;
const AVERAGE_KEEP: f32 = 0.995;
const EXAM: Duration = Duration::from_mins(20);
const SAVE: usize = 10;

/// Tunable training hyperparameters recorded in checkpoints so isolated ablations stay
/// strictly reproducible and resume-compatible.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct HyperParams {
    pub grad_clip: f32,
    pub gamma: f32,
    pub prior_span: f32,
    pub buffer_capacity: usize,
}

impl Default for HyperParams {
    fn default() -> Self {
        Self {
            grad_clip: MOST_GRADIENT,
            gamma: GAMMA,
            prior_span: PRIOR_SPAN,
            buffer_capacity: BUFFER_CAPACITY,
        }
    }
}

impl HyperParams {
    fn from_env() -> Result<Self, Box<dyn Error>> {
        let mut params = Self::default();
        if let Ok(raw) = std::env::var("SHUAI_GRAD_CLIP") {
            let value: f32 = raw.parse()?;
            if !value.is_finite() || value <= 0.0 {
                return Err("SHUAI_GRAD_CLIP must be positive and finite".into());
            }
            params.grad_clip = value;
        }
        if let Ok(raw) = std::env::var("SHUAI_GAMMA") {
            let value: f32 = raw.parse()?;
            if !value.is_finite() || !(0.9..=1.0).contains(&value) {
                return Err("SHUAI_GAMMA must be in [0.9, 1.0]".into());
            }
            params.gamma = value;
        }
        if let Ok(raw) = std::env::var("SHUAI_PRIOR_SPAN") {
            let value: f32 = raw.parse()?;
            if !value.is_finite() || value < 0.0 {
                return Err("SHUAI_PRIOR_SPAN must be non-negative and finite".into());
            }
            params.prior_span = value;
        }
        if let Ok(raw) = std::env::var("SHUAI_BUFFER_CAPACITY") {
            let value: usize = raw.parse()?;
            if value < MIN_EPISODES {
                return Err("SHUAI_BUFFER_CAPACITY must be at least MIN_EPISODES".into());
            }
            params.buffer_capacity = value;
        }
        Ok(params)
    }
}

/// Compact completed-Q search advantages stored in map coordinates (`dq in [-127, 127]`
/// representing `q(a) - v_mix` in `[-1.0, 1.0]`). Unvisited actions implicitly get `dq = 0`,
/// preventing entropy collapse while preserving full dihedral/translation augmentation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PolicyTarget {
    entries: Vec<(Option<Attack>, i8)>,
}

struct Episode {
    origin: checkpoint::Origin,
    setup: Setup,
    warmup: u32,
    moves: [Vec<Option<Attack>>; 2],
    policies: [Vec<PolicyTarget>; 2],
    winner: usize,
    total_turns: u32,
    tier: Tier,
}

struct Table {
    seed: u64,
    tier: Tier,
    setup: Setup,
    warmup: u32,
    game: Game,
    turn_limit: u32,
    seats: [Seat; 2],
    openings: [Option<(Opening, usize)>; 2],
    moves: [Vec<Option<Attack>>; 2],
    policies: [Vec<PolicyTarget>; 2],
    temps: [f32; 2],
    rng: Rng,
}

impl Table {
    fn new(progress: f32, schema: ObservationSchema, mut rng: Rng) -> Self {
        let tier = sample_tier(progress, &mut rng);
        Self::from_seed(tier, rng.get_seed(), schema)
    }

    fn from_seed(tier: Tier, seed: u64, schema: ObservationSchema) -> Self {
        let mut rng = Rng::with_seed(seed);
        let (setup, warmup, game, _, turn_limit) = build_game(tier, &mut rng);
        let seats = [0, 1].map(|player| Seat::new(&game, player, &mut rng).with_schema(schema));
        // Use the Verus-proved opening on half of Full games so the network trains on both
        // post-optimal-opening mid-games and turn-0 openings.
        let use_opening = tier == Tier::Full && rng.bool();
        let openings = if use_opening {
            let (first, second) = rayon::join(
                || Opening::for_view(&game.view(0, false)).map(|plan| (plan, 0)),
                || Opening::for_view(&game.view(1, false)).map(|plan| (plan, 0)),
            );
            [first, second]
        } else {
            [None, None]
        };
        // Vary search temperature across seats so games stay diverse without seat bias.
        let temps = match rng.u8(0..3) {
            0 => [0.40, 0.90],
            1 => [0.90, 0.40],
            _ => [0.65, 0.65],
        };
        Self {
            seed,
            tier,
            setup,
            warmup,
            game,
            turn_limit,
            seats,
            openings,
            moves: [Vec::with_capacity(256), Vec::with_capacity(256)],
            policies: [Vec::with_capacity(256), Vec::with_capacity(256)],
            temps,
            rng,
        }
    }
}

struct Sample {
    actions: Vec<u16>,
    choice: usize,
    /// True when this step was chosen via multi-candidate search (as opposed to an immediate rule).
    has_search: bool,
    /// `(action_index, q_advantage)` pairs for Gumbel completed-Q policy improvement.
    q_advs: Vec<(usize, f32)>,
    won: bool,
    target_win: f32,
    general_hidden: bool,
    truth: Truth,
}

struct EpisodeReader {
    start_seed: u64,
    episode: Arc<Episode>,
    schema: ObservationSchema,
    game: Game,
    seat: Seat,
    step: usize,
    rng: Rng,
}

impl EpisodeReader {
    fn new(buffer: &[Arc<Episode>], schema: ObservationSchema, mut rng: Rng) -> Self {
        let episode = pick_episode(buffer, &mut rng);
        let start_seed = rng.get_seed();
        let (game, seat, step) = start_reader(&episode, schema, &mut rng);
        Self {
            start_seed,
            episode,
            schema,
            game,
            seat,
            step,
            rng,
        }
    }

    fn read_and_advance(
        &mut self,
        buffer: &[Arc<Episode>],
        gamma: f32,
        inputs: &mut [Bf16],
    ) -> Option<Sample> {
        if self.step >= self.episode.moves[self.seat.player].len()
            || self.game.winning_team().is_some()
        {
            self.episode = pick_episode(buffer, &mut self.rng);
            self.start_seed = self.rng.get_seed();
            let (game, seat, step) = start_reader(&self.episode, self.schema, &mut self.rng);
            self.game = game;
            self.seat = seat;
            self.step = step;
        }
        self.seat.encode(inputs);
        let actions = self.seat.actions();
        let played = self.episode.moves[self.seat.player][self.step];
        let frame = self.seat.observer.frame();
        let action_code = played.map_or(PASS, |attack| frame.action(attack).unwrap_or(PASS));
        let choice = actions
            .iter()
            .position(|&code| usize::from(code) == action_code);

        // Map stored completed-Q advantages through this reader's augmented frame.
        let mut q_advs = Vec::new();
        let mut has_search = false;
        if let Some(policy) = self.episode.policies[self.seat.player].get(self.step) {
            has_search = !policy.entries.is_empty();
            for &(attack, dq_i8) in &policy.entries {
                if dq_i8 == 0 {
                    continue;
                }
                let code = attack.map_or(PASS, |a| frame.action(a).unwrap_or(PASS));
                if let Some(pos) = actions.iter().position(|&c| usize::from(c) == code) {
                    q_advs.push((pos, f32::from(dq_i8) / 127.0));
                }
            }
        }

        let won = self.seat.player == self.episode.winner;
        let turns_left = self.episode.total_turns.saturating_sub(self.game.turn());
        #[expect(clippy::cast_possible_wrap, reason = "turn counts are below 2000")]
        let discount = gamma.powi(turns_left as i32);
        let target_win = 0.5 + 0.5 * discount * if won { 1.0 } else { -1.0 };
        let general_hidden = self.seat.observer.enemy_home().is_none();
        let truth = self.seat.truth(
            &self.game,
            self.episode.setup.generals[1 - self.seat.player],
        );

        let skip = self.rng.usize(1..=10);
        for _ in 0..skip {
            if self.step >= self.episode.moves[0].len() || self.game.winning_team().is_some() {
                break;
            }
            let moves = [
                self.episode.moves[0][self.step],
                self.episode.moves[1][self.step],
            ];
            let executed = tick_with_moves(&mut self.game, moves);
            self.seat.observer.moved(executed[self.seat.player]);
            self.step += 1;
            if self.game.winning_team().is_none() {
                self.seat.update(&self.game);
            }
        }

        choice.map(|choice| Sample {
            actions,
            choice,
            has_search,
            q_advs,
            won,
            target_win,
            general_hidden,
            truth,
        })
    }
}

fn pick_episode(buffer: &[Arc<Episode>], rng: &mut Rng) -> Arc<Episode> {
    // Prefer full-map episodes 3:1 over smaller curriculum tiers when available.
    let len = buffer.len();
    for _ in 0..4 {
        let candidate = &buffer[rng.usize(0..len)];
        if candidate.tier == Tier::Full || rng.f32() < 0.35 {
            return Arc::clone(candidate);
        }
    }
    Arc::clone(&buffer[rng.usize(0..len)])
}

fn reader_view(episode: &Episode, schema: ObservationSchema, rng: &mut Rng) -> (Game, Seat) {
    let mut game = Game::new(&episode.setup).expect("episode setup is valid");
    for _ in 0..episode.warmup {
        game.tick();
    }
    let player = usize::from(rng.bool());
    let seat = Seat::new(&game, player, rng).with_schema(schema);
    (game, seat)
}

fn start_reader(
    episode: &Episode,
    schema: ObservationSchema,
    rng: &mut Rng,
) -> (Game, Seat, usize) {
    let (game, seat) = reader_view(episode, schema, rng);
    let len = episode.moves[seat.player].len();
    let offset = if len > 1 {
        rng.usize(0..len.min(24))
    } else {
        0
    };
    replay_to(episode, game, seat, offset)
}

fn replay_to(
    episode: &Episode,
    mut game: Game,
    mut seat: Seat,
    offset: usize,
) -> (Game, Seat, usize) {
    let player = seat.player;
    let mut step = 0;
    while step < offset && game.winning_team().is_none() {
        let moves = [episode.moves[0][step], episode.moves[1][step]];
        let executed = tick_with_moves(&mut game, moves);
        seat.observer.moved(executed[player]);
        step += 1;
        if game.winning_team().is_none() {
            seat.update(&game);
        }
    }
    (game, seat, step)
}

struct Finished {
    record: Option<Box<recording::GameRecord>>,
    tier: Tier,
    decisive: bool,
    turns: u32,
}

#[derive(Default, Clone, Copy)]
struct BatchMetrics {
    boards: f32,
    policy_loss: f32,
    top1: f32,
    entropy: f32,
    win_error: f32,
    general: f32,
    hidden_samples: usize,
    hidden_nll: f32,
    logit_span: f32,
    policy_gradient_sq: f32,
}

impl BatchMetrics {
    fn plus(self, other: Self) -> Self {
        Self {
            boards: self.boards + other.boards,
            policy_loss: self.policy_loss + other.policy_loss,
            top1: self.top1 + other.top1,
            entropy: self.entropy + other.entropy,
            win_error: self.win_error + other.win_error,
            general: self.general + other.general,
            hidden_samples: self.hidden_samples + other.hidden_samples,
            hidden_nll: self.hidden_nll + other.hidden_nll,
            logit_span: self.logit_span + other.logit_span,
            policy_gradient_sq: self.policy_gradient_sq + other.policy_gradient_sq,
        }
    }
}

#[derive(Clone, Copy)]
pub enum Budget {
    Rounds(std::num::NonZeroUsize),
    Time(Duration),
}

fn sp_candidates_from_env() -> Result<usize, Box<dyn Error>> {
    match std::env::var("SHUAI_SP_CANDIDATES") {
        Ok(raw) => Ok(raw.parse::<usize>()?.clamp(1, 8)),
        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_SP_CANDIDATES),
        Err(err) => Err(err.into()),
    }
}

/// Improves a network from random initialization via batched Gumbel-Zero search-guided
/// self-play on N300d, with exact round-boundary checkpointing and resume equivalence.
#[expect(clippy::too_many_lines, reason = "keeps the training loop together")]
pub fn practice(
    python: &str,
    first: &Network,
    output: &Path,
    budget: Budget,
    mut rng: Rng,
    origin: &serde_json::Value,
) -> Result<(), Box<dyn Error>> {
    let checkpoint = std::env::var_os("SHUAI_CHECKPOINT").map(PathBuf::from);
    let resume = std::env::var_os("SHUAI_RESUME").map(PathBuf::from);
    if checkpoint.as_deref() == Some(output) || resume.as_deref() == Some(output) {
        return Err("use separate paths for inference weights and training state".into());
    }
    let sp_candidates = sp_candidates_from_env()?;
    let hyperparams = HyperParams::from_env()?;
    let run_seed = rng.get_seed();
    let shape = first.shape();
    let schema = first.schema();
    let mut device = Device::start(python, shape, first.weights())?;
    let native_opt = device.uses_native_optimizer();
    let mut optimizer =
        (!native_opt).then(|| Optimizer::new(shape, first.weights().to_vec(), AVERAGE_KEEP));
    let mut opt_steps = 0_usize;
    let mut start_round = 1;

    let (mut tables, mut buffer, mut readers) = if let Some(path) = &resume
        && matches!(budget, Budget::Rounds(_))
    {
        let state = checkpoint::load(
            path,
            budget,
            run_seed,
            shape,
            schema,
            sp_candidates,
            hyperparams,
        )?;
        opt_steps = device.load_checkpoint(path)?;
        if opt_steps != state.schedule.updates {
            return Err("optimizer step mismatch".into());
        }
        start_round = state.schedule.round + 1;
        rng = Rng::with_seed(state.schedule.rng);
        state.restore(schema)?
    } else {
        if let Some(path) = &resume {
            opt_steps = device.load_checkpoint(path)?;
        } else if native_opt {
            device.init_optimizer(first.weights(), AVERAGE_KEEP)?;
        }
        (
            (0..TABLES)
                .map(|_| Table::new(0.0, schema, rng.fork()))
                .collect(),
            VecDeque::with_capacity(hyperparams.buffer_capacity),
            Vec::new(),
        )
    };
    let snapshots = std::env::var_os("SHUAI_SNAPSHOTS").map(PathBuf::from);
    if let Some(dir) = &snapshots {
        fs::create_dir_all(dir)?;
    }
    let started = Instant::now();
    let mut last_exam = Instant::now();

    let mut recorder = recording::Recorder::start(
        budget,
        start_round,
        run_seed,
        shape,
        sp_candidates,
        native_opt,
    );
    if recorder.is_none() && std::env::var_os("SHUAI_RUN_ID").is_some() {
        return Err("managed training requires recording".into());
    }
    let gradient_interval =
        std::env::var("SHUAI_GRADIENT_INTERVAL").map_or(Ok(64_usize), |value| value.parse())?;
    for round in start_round.. {
        let done = match budget {
            Budget::Rounds(rounds) => round as f32 / rounds.get() as f32,
            Budget::Time(time) => (started.elapsed().as_secs_f32() / time.as_secs_f32()).min(1.0),
        };
        let progress = match budget {
            Budget::Rounds(rounds) => (round - 1) as f32 / rounds.get().max(1) as f32,
            Budget::Time(_) => done,
        };
        let _span = recorder.as_ref().map(|writer| {
            device.trace_round(&writer.run_id, writer.attempt_id, round);
            tracing::info_span!(
                "self_play",
                run_id = %writer.run_id,
                attempt_id = writer.attempt_id,
                round_id = round,
            )
            .entered()
        });
        let round_start = Instant::now();
        let mut profile = RoundProfile::from_env();
        let mut finished = Vec::new();
        let mut updates = Vec::new();
        for _ in 0..TURNS {
            play_turn(
                &mut device,
                &mut tables,
                progress,
                sp_candidates,
                hyperparams,
                &mut buffer,
                recorder.is_some(),
                &mut finished,
                &mut profile,
            )?;
        }
        let played = round_start.elapsed().as_secs_f32();

        let mut sum = BatchMetrics::default();
        let mut batches = 0_usize;
        if buffer.len() >= MIN_EPISODES {
            let slice: Vec<Arc<Episode>> = buffer.iter().cloned().collect();
            if readers.is_empty() {
                readers = (0..READERS)
                    .map(|_| EpisodeReader::new(&slice, schema, rng.fork()))
                    .collect();
            }
            for step in 0..BATCHES_PER_ROUND {
                let batch_t0 = profile.now();
                let start = (step * BOARDS) % READERS;
                let batch_readers = &mut readers[start..start + BOARDS];
                let samples: Vec<Option<Sample>> = (batch_readers.par_iter_mut())
                    .zip(device.inputs().par_chunks_exact_mut(BOARD_INPUTS))
                    .map(|(reader, inputs)| {
                        reader.read_and_advance(&slice, hyperparams.gamma, inputs)
                    })
                    .collect();
                let read_ns = RoundProfile::elapsed_ns(batch_t0);
                let learn_t0 = profile.now();
                device.trace_update(opt_steps + 1);
                let batch = device.learn()?;
                let learn_ns = RoundProfile::elapsed_ns(learn_t0);
                let grade_t0 = profile.now();
                let metrics = grade(&samples, batch);
                sum = sum.plus(metrics);
                let grade_ns = RoundProfile::elapsed_ns(grade_t0);
                let step_t0 = profile.now();
                opt_steps += 1;
                let warmup = (opt_steps as f32 / WARMUP_STEPS).min(1.0);
                let fall = 0.1 + 0.9 * (0.5 + 0.5 * (std::f32::consts::PI * done.min(1.0)).cos());
                let rate = PEAK_RATE * warmup * fall;
                let norm = if let Some(optimizer) = &mut optimizer {
                    let gradient = device.backward()?;
                    let norm = optimizer.step(gradient, rate, hyperparams.grad_clip);
                    device.load(&optimizer.weights)?;
                    norm
                } else {
                    let sample = recorder.is_some()
                        && gradient_interval != 0
                        && opt_steps.is_multiple_of(gradient_interval);
                    let (norm, rows) =
                        device.train_step(rate, hyperparams.grad_clip, AVERAGE_KEEP, sample)?;
                    if sample && let Some(writer) = &mut recorder {
                        writer.record_gradients(round, opt_steps, rows);
                    }
                    norm
                };
                let step_ns = RoundProfile::elapsed_ns(step_t0);
                profile.record_batch(
                    RoundProfile::elapsed_ns(batch_t0),
                    read_ns,
                    learn_ns,
                    grade_ns,
                    step_ns,
                );
                if let Some(writer) = &recorder {
                    tracing::debug!(
                        optimizer_step = opt_steps,
                        gradient_norm = norm,
                        learning_rate = rate,
                        "optimizer update"
                    );
                    updates.push(recording::Update::new(
                        writer,
                        round,
                        opt_steps,
                        rate,
                        norm,
                        hyperparams.grad_clip,
                        metrics,
                    ));
                }
                batches += 1;
            }
        }
        device.end_round();
        profile.print(round);

        let tier_summary = format_tiers(&finished);
        let decisive = finished.iter().filter(|item| item.decisive).count();
        let truncated = finished.len() - decisive;
        let denom = sum.boards.max(1.0);
        println!(
            "round {round}, {:.0} s: played {:.1} s, learned {:.1} s, {batches} batches (upd {opt_steps}), buf {}, loss {:.3}, top1 {:.1}%, ent {:.2}, win_mse {:.3}, gen {:.1}%, {decisive}d/{truncated}t [{tier_summary}]",
            started.elapsed().as_secs_f32(),
            played,
            round_start.elapsed().as_secs_f32() - played,
            buffer.len(),
            sum.policy_loss / denom,
            100.0 * sum.top1 / denom,
            sum.entropy / denom,
            sum.win_error / denom,
            100.0 * sum.general / denom,
        );
        if let Some(writer) = &mut recorder {
            let started = Instant::now();
            let learned = round_start.elapsed().as_secs_f32() - played;
            if let Err(error) =
                writer.publish(round, played, learned, buffer.len(), &updates, finished)
            {
                eprintln!("recording stopped at round {round}: {error}");
                recorder = None;
            } else {
                tracing::info!(
                    optimizer_step = opt_steps,
                    elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
                    "published training records"
                );
            }
        }
        if round % SAVE == 0 || done >= 1.0 {
            let average = if let Some(optimizer) = &optimizer {
                optimizer.average.clone()
            } else {
                device.export_average()?.to_vec()
            };
            let mut origin = origin.clone();
            origin["settings"] = serde_json::json!(hyperparams);
            origin["round"] = serde_json::json!(round);
            origin["run_id"] = serde_json::json!(recorder.as_ref().map(|writer| &writer.run_id));
            save(
                output,
                shape,
                schema,
                &average,
                origin,
                snapshots.is_some() || done >= 1.0,
            )?;
            if let Some(dir) = &snapshots {
                let path = dir.join(format!("round-{round:03}.safetensors"));
                shuai_store::models::link_output(
                    &shuai_store::directory().map_err(|e| e.to_string())?,
                    output,
                    &path,
                )
                .map_err(|e| e.to_string())?;
            }
        }
        if (round == 1 || round % SAVE == 0 || done >= 1.0)
            && let Some(path) = &checkpoint
        {
            match budget {
                Budget::Rounds(total) => {
                    let state = checkpoint::State::capture(
                        shape,
                        schema,
                        sp_candidates,
                        hyperparams,
                        &tables,
                        &buffer,
                        &readers,
                        checkpoint::Schedule {
                            run_seed,
                            total: total.get(),
                            round,
                            updates: opt_steps,
                            rng: rng.get_seed(),
                        },
                    );
                    state.save(path, &mut device)?;
                }
                Budget::Time(_) => device.save_checkpoint(path)?,
            }
        }
        if matches!(budget, Budget::Time(_)) && (last_exam.elapsed() > EXAM || done >= 1.0) {
            let average = if let Some(optimizer) = &optimizer {
                optimizer.average.clone()
            } else {
                device.export_average()?.to_vec()
            };
            let sides = [average.as_slice(), first.weights()];
            let exam_start = Instant::now();
            let tally = play_all(&mut device, sides, [schema, first.schema()], 1_000_000)?;
            println!(
                "exam against the first weights: {} wins, {} losses, {} open, {:.0} s",
                tally.won,
                tally.lost,
                tally.open,
                exam_start.elapsed().as_secs_f32()
            );
            if let Some(optimizer) = &optimizer {
                device.load(&optimizer.weights)?;
            } else {
                device.use_weights()?;
            }
            last_exam = Instant::now();
        }
        if done >= 1.0 {
            break;
        }
    }
    Ok(())
}

fn format_tiers(finished: &[Finished]) -> String {
    Tier::ALL
        .map(|tier| {
            let mut dec = 0_usize;
            let mut trunc = 0_usize;
            let mut turns = 0_u64;
            for item in finished.iter().filter(|item| item.tier == tier) {
                if item.decisive {
                    dec += 1;
                    turns += u64::from(item.turns);
                } else {
                    trunc += 1;
                }
            }
            let avg = turns.checked_div(dec as u64).unwrap_or(0);
            format!("{}:{dec}d/{trunc}t@{avg}", tier.name())
        })
        .join(" ")
}

enum SeatPlan {
    Immediate(Option<Attack>),
    Candidates(Vec<SelfPlayCandidate>),
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "keeps root eval, batched Gumbel candidate eval, move selection, and stepping together"
)]
fn play_turn(
    device: &mut Device,
    tables: &mut [Table],
    progress: f32,
    sp_candidates: usize,
    hyperparams: HyperParams,
    buffer: &mut VecDeque<Arc<Episode>>,
    recording: bool,
    finished: &mut Vec<Finished>,
    profile: &mut RoundProfile,
) -> Result<(), Box<dyn Error>> {
    let turn_t0 = profile.now();
    let profiling = profile.enabled;

    // 1. Encode all 1024 active seats and run ONE root forward pass on N300d.
    (tables.par_iter())
        .zip(device.inputs().par_chunks_exact_mut(2 * BOARD_INPUTS))
        .for_each(|(table, target)| {
            for (seat, target) in table
                .seats
                .iter()
                .zip(target.as_chunks_mut::<BOARD_INPUTS>().0)
            {
                seat.encode(target);
            }
        });
    let encode_ns = RoundProfile::elapsed_ns(turn_t0);

    let ipc_t0 = profile.now();
    let root_outputs = device.answer()?;
    let ipc_answer_ns = RoundProfile::elapsed_ns(ipc_t0);

    let decide_t0 = profile.now();
    // 2. Propose Gumbel-Top-K + structural candidates in parallel across tables.
    let mut plans: Vec<[SeatPlan; 2]> = (tables.par_iter_mut())
        .zip(root_outputs.par_chunks_exact(2 * BOARD_OUTPUTS))
        .map(|(table, outputs)| {
            [0, 1].map(|player| {
                let slice = &outputs[player * BOARD_OUTPUTS..][..BOARD_OUTPUTS];
                propose_seat_plan(table, player, slice, sp_candidates)
            })
        })
        .collect();

    // 3. Collect all non-terminal post-states that need batched NN value evaluation on N300d.
    let mut eval_refs: Vec<(usize, usize, usize)> = Vec::new();
    for (t_idx, pair) in plans.iter().enumerate() {
        for (p_idx, plan) in pair.iter().enumerate() {
            if let SeatPlan::Candidates(cands) = plan
                && cands.len() > 1
            {
                for (c_idx, cand) in cands.iter().enumerate() {
                    if cand.terminal.is_none() {
                        eval_refs.push((t_idx, p_idx, c_idx));
                    }
                }
            }
        }
    }

    // Evaluate all queued candidate post-states in synchronized batches of BOARDS on N300d.
    let mut eval_values: Vec<f32> = vec![0.5; eval_refs.len()];
    for (chunk_idx, chunk) in eval_refs.chunks(BOARDS).enumerate() {
        let base = chunk_idx * BOARDS;
        let dev_inputs = device.inputs();
        (chunk.par_iter())
            .zip(dev_inputs.par_chunks_exact_mut(BOARD_INPUTS))
            .for_each(|(&(t_idx, p_idx, c_idx), dst)| {
                if let SeatPlan::Candidates(cands) = &plans[t_idx][p_idx] {
                    encode_observer(&cands[c_idx].post_observer, dst);
                }
            });
        // Zero trailing unused slots for strict determinism.
        if chunk.len() < BOARDS {
            dev_inputs[chunk.len() * BOARD_INPUTS..].fill(Bf16::default());
        }
        let post_outputs = device.answer()?;
        let out_slice = &mut eval_values[base..base + chunk.len()];
        (out_slice.par_iter_mut())
            .zip(post_outputs.par_chunks_exact(BOARD_OUTPUTS))
            .for_each(|(v_slot, raw_out)| {
                let mut sum = 0.0_f32;
                for token in 0..shuai_net::TOKENS {
                    // WINNING is slot 91 of each token.
                    let val: f32 = raw_out[token * shuai_net::OUTPUTS + 91].into();
                    sum += val;
                }
                *v_slot = sigmoid(sum * Answer::SHARE);
            });
    }

    // Scatter evaluated NN values back into per-seat candidate Q-value tables.
    let mut cand_v_nn: Vec<[Vec<f32>; 2]> = plans
        .iter()
        .map(|pair| {
            std::array::from_fn(|p| match &pair[p] {
                SeatPlan::Immediate(_) => Vec::new(),
                SeatPlan::Candidates(cands) => vec![0.5; cands.len()],
            })
        })
        .collect();
    for (&(t_idx, p_idx, c_idx), &v_nn) in eval_refs.iter().zip(&eval_values) {
        cand_v_nn[t_idx][p_idx][c_idx] = v_nn;
    }

    // Smoothly anneal static bootstrap blend from 0.55 (early random weights) down to 0.15
    // so learned V_nn dominates self-play while round 1 still produces decisive games.
    let static_w = (0.55 - 0.40 * progress).clamp(0.15, 0.55);

    // 4. Select moves from Gumbel-Zero improved policy and advance all 512 games in parallel.
    let completed: Vec<(Option<Episode>, Option<Finished>, TableTiming)> = (tables.par_iter_mut())
        .zip(plans.par_iter_mut())
        .zip(cand_v_nn.par_iter())
        .map(|((table, pair), v_pair)| {
            let table_t0 = profiling.then(Instant::now);
            let mut timing = TableTiming::default();
            let turn = table.game.turn();
            let mut chosen = [None; 2];
            for player in 0..2 {
                let (attack, target) = select_from_plan(
                    &pair[player],
                    &v_pair[player],
                    static_w,
                    hyperparams.prior_span,
                    table.temps[player],
                    turn,
                    &mut table.rng,
                );
                chosen[player] = attack;
                table.moves[player].push(attack);
                table.policies[player].push(target);
            }
            let tick_t0 = profiling.then(Instant::now);
            let executed = tick_with_moves(&mut table.game, chosen);
            for (player, attack) in executed.into_iter().enumerate() {
                table.seats[player].observer.moved(attack);
            }
            let winner = table.game.winning_team();
            if winner.is_none() && table.game.turn() < table.turn_limit {
                for seat in &mut table.seats {
                    seat.update(&table.game);
                }
                timing.tick_update_ns += RoundProfile::elapsed_ns(tick_t0);
                timing.total_ns = RoundProfile::elapsed_ns(table_t0);
                return (None, None, timing);
            }
            timing.tick_update_ns += RoundProfile::elapsed_ns(tick_t0);
            let summary = Finished {
                record: recording.then(|| Box::new(recording::GameRecord::capture(table))),
                tier: table.tier,
                decisive: winner.is_some(),
                turns: table.game.turn(),
            };
            let episode = winner.map(|team| Episode {
                origin: checkpoint::Origin {
                    tier: table.tier,
                    seed: table.seed,
                },
                setup: table.setup.clone(),
                warmup: table.warmup,
                moves: [
                    std::mem::take(&mut table.moves[0]),
                    std::mem::take(&mut table.moves[1]),
                ],
                policies: [
                    std::mem::take(&mut table.policies[0]),
                    std::mem::take(&mut table.policies[1]),
                ],
                winner: usize::from(team - 1),
                total_turns: table.game.turn(),
                tier: table.tier,
            });
            let new_t0 = profiling.then(Instant::now);
            let schema = table.seats[0].observer.schema();
            *table = Table::new(progress, schema, table.rng.fork());
            timing.table_new_ns += RoundProfile::elapsed_ns(new_t0);
            timing.table_new_calls += 1;
            timing.total_ns = RoundProfile::elapsed_ns(table_t0);
            (episode, Some(summary), timing)
        })
        .collect();
    let decide_step_ns = RoundProfile::elapsed_ns(decide_t0);

    let book_t0 = profile.now();
    let mut timings = if profiling {
        Vec::with_capacity(completed.len())
    } else {
        Vec::new()
    };
    for (episode, summary, timing) in completed {
        if profiling {
            timings.push(timing);
        }
        if let Some(summary) = summary {
            finished.push(summary);
        }
        if let Some(episode) = episode {
            if buffer.len() >= hyperparams.buffer_capacity {
                buffer.pop_front();
            }
            buffer.push_back(Arc::new(episode));
        }
    }
    let bookkeeping_ns = RoundProfile::elapsed_ns(book_t0);
    profile.record_turn(
        RoundProfile::elapsed_ns(turn_t0),
        encode_ns,
        ipc_answer_ns,
        decide_step_ns,
        bookkeeping_ns,
        &timings,
    );
    Ok(())
}

fn propose_seat_plan(
    table: &mut Table,
    player: usize,
    raw_outputs: &[Bf16],
    sp_candidates: usize,
) -> SeatPlan {
    let view = table.game.view(player, false);
    if let Some((plan, next_idx)) = &mut table.openings[player] {
        let turn = view.turn as usize;
        let me = Terrain::Player(u8::try_from(player).unwrap_or(0));
        let enemy_visible = view
            .terrain
            .iter()
            .any(|&t| matches!(t, Terrain::Player(owner) if Terrain::Player(owner) != me));
        if turn < ROUND
            && !enemy_visible
            && let Some(step) = plan.moves.get(*next_idx)
        {
            if step.turn == turn && view.terrain[step.start] == me && view.armies[step.start] >= 2 {
                *next_idx += 1;
                return SeatPlan::Immediate(Some(Attack {
                    start: step.start,
                    end: step.end,
                    half: step.half,
                }));
            }
            if step.turn > turn {
                return SeatPlan::Immediate(None);
            }
        }
        table.openings[player] = None;
    }

    thread_local! {
        static OUTPUT_BUF: RefCell<Vec<f32>> = RefCell::new(vec![0.0; BOARD_OUTPUTS]);
    }

    OUTPUT_BUF.with_borrow_mut(|outputs| {
        for (dst, &number) in outputs.iter_mut().zip(raw_outputs) {
            *dst = number.into();
        }
        let answer = Answer::new(outputs);
        let seat = &table.seats[player];
        let actions = seat.actions();
        let chances = softmax(&logits(answer, &actions));

        let mut moves: Vec<(Option<Attack>, f32)> = Vec::with_capacity(actions.len());
        for (&code, &chance) in actions.iter().zip(&chances) {
            moves.push((seat.observer.frame().attack(code.into()), chance));
        }

        let general = if seat.observer.enemy_home().is_some() {
            Vec::new()
        } else {
            let gen_logits: Vec<f32> = (0..view.grid.size())
                .map(|tile| {
                    if seat.observer.may_hide_general(tile) {
                        answer.general(seat.observer.frame().slot(tile))
                    } else {
                        f32::NEG_INFINITY
                    }
                })
                .collect();
            softmax(&gen_logits)
        };
        let thoughts = Thoughts {
            win: sigmoid(answer.win()),
            general,
            moves,
        };
        let cands = propose_selfplay_candidates(
            &view,
            &seat.observer,
            outputs,
            &thoughts,
            sp_candidates,
            ROLLOUT_STEPS,
            &mut table.rng,
        );
        if cands.is_empty() {
            SeatPlan::Immediate(None)
        } else {
            SeatPlan::Candidates(cands)
        }
    })
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "quantized Q-advantages fit in -127..=127"
)]
fn select_from_plan(
    plan: &SeatPlan,
    v_nn_vals: &[f32],
    static_w: f32,
    prior_span: f32,
    base_temp: f32,
    turn: u32,
    rng: &mut Rng,
) -> (Option<Attack>, PolicyTarget) {
    match plan {
        SeatPlan::Immediate(attack) => (*attack, PolicyTarget::default()),
        SeatPlan::Candidates(cands) => {
            if cands.len() == 1 {
                return (cands[0].attack, PolicyTarget::default());
            }
            let q_vals: Vec<f32> = cands
                .iter()
                .zip(v_nn_vals)
                .map(|(c, &v_nn)| {
                    c.terminal
                        .unwrap_or((1.0 - static_w) * v_nn + static_w * c.static_eval)
                })
                .collect();
            let max_prior = cands
                .iter()
                .map(|c| c.root_logit)
                .fold(f32::NEG_INFINITY, f32::max);
            let clamped_logits: Vec<f32> = cands
                .iter()
                .map(|c| c.root_logit.max(max_prior - prior_span))
                .collect();
            let prior_weights = softmax(&clamped_logits);
            let v_mix: f32 = prior_weights
                .iter()
                .zip(&q_vals)
                .map(|(&w, &q)| w * q)
                .sum();
            let entries: Vec<(Option<Attack>, i8)> = cands
                .iter()
                .zip(&q_vals)
                .map(|(c, &q)| {
                    let dq = (q - v_mix).clamp(-1.0, 1.0);
                    (c.attack, (dq * 127.0).round().clamp(-127.0, 127.0) as i8)
                })
                .collect();

            let improved_logits: Vec<f32> = clamped_logits
                .iter()
                .zip(&q_vals)
                .map(|(&logit, &q)| logit + Q_SCALE * (q - v_mix))
                .collect();

            // Anneal within-game sampling temperature so late games ruthlessly convert wins.
            let eff_temp = if turn >= 350 {
                (base_temp * 0.15).max(0.08)
            } else if turn >= 150 {
                (base_temp * 0.50).max(0.15)
            } else {
                base_temp
            };
            let max_imp = improved_logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let scaled: Vec<f32> = improved_logits
                .iter()
                .map(|&l| (l - max_imp) / eff_temp)
                .collect();
            let sample_probs = softmax(&scaled);
            let mut rest = rng.f32();
            let picked = sample_probs
                .iter()
                .position(|&p| {
                    rest -= p;
                    rest < 0.0
                })
                .unwrap_or(0);
            (cands[picked].attack, PolicyTarget { entries })
        }
    }
}

fn grade(samples: &[Option<Sample>], Batch { outputs, slopes }: Batch<'_>) -> BatchMetrics {
    let share = 1.0 / BOARDS as f32;
    (samples.par_iter())
        .zip(outputs.par_chunks_exact(BOARD_OUTPUTS))
        .zip(slopes.par_chunks_exact_mut(BOARD_OUTPUTS))
        .map(|((sample, outputs), slopes)| {
            let mut lesson = Lesson::new(outputs);
            let Some(sample) = sample else {
                lesson.finish(0.0, slopes);
                return BatchMetrics::default();
            };
            let weight = if sample.won { 1.0 } else { LOSER_POLICY_WEIGHT };
            let raw_logits = logits(lesson.answer(), &sample.actions);
            let chances = softmax(&raw_logits);
            let logs: Vec<f32> = chances.iter().map(|p| p.max(1e-9).ln()).collect();
            let entropy = -(chances.iter().zip(&logs))
                .map(|(p, log)| p * log)
                .sum::<f32>();

            // Build true Gumbel AlphaZero completed-Q target distribution over ALL legal actions:
            // unvisited actions keep their current logit (dq = 0), while strong Q_SCALE concentrates
            // mass onto search-verified winners. Add a small 0.06 pull on the search-best action
            // (never random choice) when search found a real positive margin, and apply entropy
            // regularization ONLY as a soft floor below ENTROPY_FLOOR so policy learns fast without
            // collapsing. Skip policy loss on immediate wait (PASS) turns.
            let skip_policy =
                !sample.has_search && usize::from(sample.actions[sample.choice]) == PASS;
            let target_probs = if skip_policy {
                None
            } else if sample.has_search {
                let mut completed = raw_logits.clone();
                let mut best_q: Option<(usize, f32)> = None;
                for &(pos, dq) in &sample.q_advs {
                    completed[pos] += Q_SCALE * dq;
                    if dq > 0.005 && best_q.is_none_or(|(_, best_dq)| dq > best_dq) {
                        best_q = Some((pos, dq));
                    }
                }
                let mut probs = softmax(&completed);
                if let Some((best_pos, _)) = best_q {
                    let bonus = if sample.won { 0.08 } else { 0.03 };
                    for p in &mut probs {
                        *p *= 1.0 - bonus;
                    }
                    probs[best_pos] += bonus;
                }
                Some(probs)
            } else {
                // Forced general kills, lethal saves, and Verus optimal opening moves.
                let mut probs: Vec<f32> = chances.iter().map(|&p| 0.15 * p).collect();
                probs[sample.choice] += 0.85;
                Some(probs)
            };

            let ent_w = if entropy < ENTROPY_FLOOR {
                ENTROPY_FLOOR_STRENGTH * (ENTROPY_FLOOR - entropy)
            } else {
                0.0
            };
            let mut policy_loss = 0.0_f32;
            let mut policy_gradient_sq = 0.0;
            if let Some(target_probs) = target_probs {
                for ((&action, &target_p), ((&chance, &log), &logit)) in sample
                    .actions
                    .iter()
                    .zip(&target_probs)
                    .zip(chances.iter().zip(&logs).zip(&raw_logits))
                {
                    let slope = weight * (chance - target_p)
                        + ent_w * chance * (log + entropy)
                        + LOGIT_L2_WEIGHT * logit;
                    policy_gradient_sq += slope * slope;
                    lesson.push_action(action.into(), slope);
                    if target_p > 0.0 {
                        policy_loss -= target_p * log;
                    }
                }
            }

            let win_error = lesson.learn_win(sample.target_win, WIN_WEIGHT);
            let general = lesson.learn_truth(&sample.truth, 1.0);
            lesson.finish(share, slopes);
            let best = (0..chances.len()).max_by(|&a, &b| chances[a].total_cmp(&chances[b]));
            BatchMetrics {
                boards: 1.0,
                policy_loss,
                top1: f32::from(u8::from(best == Some(sample.choice))),
                entropy,
                win_error,
                general,
                hidden_samples: usize::from(sample.general_hidden),
                hidden_nll: if sample.general_hidden {
                    -general.max(1e-9).ln()
                } else {
                    0.0
                },
                logit_span: raw_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                    - raw_logits.iter().copied().fold(f32::INFINITY, f32::min),
                policy_gradient_sq,
            }
        })
        .reduce(BatchMetrics::default, BatchMetrics::plus)
}

#[cfg(test)]
mod metrics_tests {
    use super::*;

    #[test]
    fn only_unseen_generals_contribute_to_hidden_loss() {
        let sample = |general_hidden: bool| {
            Some(Sample {
                actions: vec![0, u16::try_from(PASS).unwrap()],
                choice: 0,
                has_search: false,
                q_advs: vec![],
                won: true,
                target_win: 0.9,
                truth: Truth {
                    general: 0,
                    is_known: !general_hidden,
                    valid_slots: [0, 1].into(),
                    land: vec![0],
                    enemy_army_patch: [0.; shuai_net::TOKENS],
                },
                general_hidden,
            })
        };
        let mut outputs = vec![Bf16::default(); 2 * BOARD_OUTPUTS];
        outputs[Answer::action_output(0)] = 2.0.into();
        let mut slopes = vec![Bf16::default(); outputs.len()];
        let metrics = grade(
            &[sample(true), sample(false)],
            Batch {
                outputs: &outputs,
                slopes: &mut slopes,
            },
        );
        assert_eq!(metrics.hidden_samples, 1);
        assert!((metrics.hidden_nll - std::f32::consts::LN_2).abs() < 1e-6);
        assert!((metrics.logit_span - 2.).abs() < 1e-6);
        assert!(metrics.policy_gradient_sq > 0.);
    }
}
