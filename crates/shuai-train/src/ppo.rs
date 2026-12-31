//! Trains with proximal policy optimization (PPO) on games between copies of one policy.
//!
//! Each tick needs a single forward pass for every seat. Rewards read the simulator's true
//! scores, but the policy only reads its own observations. Full maps start where the planned
//! opening ends, because the bot plays the same opening.

mod batches;
mod checkpoint;
mod decision;
mod gate;
mod grade;
mod journal;
mod league;
mod play;
mod settings;
mod starts;

use std::error::Error;
use std::fs;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use fastrand::Rng;
use rayon::prelude::*;
use serde_json::json;
use shuai_net::Network;
use shuai_search::{Cores, Team};
use shuai_sim::prelude::Setup;
use shuai_store::layout::Training;

use self::batches::{batches_of, training_pools};
use self::checkpoint::{PpoCheckpoint, Progress};
use self::decision::{explained, judge, spread};
use self::gate::Gate;
use self::grade::{Grader, Score};
use self::journal::{BackgroundRecorder, PpoUpdate, RecordJob};
use self::league::League;
use self::play::{PlayTiming, Rollout, Table, play};
use self::starts::{PositionPool, StartSource};
use crate::curriculum::Tier;
use crate::device::{BOARDS, Batch, HALF, HALVES, RIVAL_STRIDE, Stream};
use crate::dream;
use crate::managed::Options;
use crate::networks::save;
use crate::recording::{Recorder, Round};

pub use self::batches::Coverage;
#[cfg(test)]
pub use self::decision::sample_decision;
pub use self::decision::{Decision, Source};
pub use self::settings::Settings;
pub use self::starts::Start;

const TABLES: usize = BOARDS / 2;
const AVERAGE_KEEP: f32 = 0.998;
const WARMUP_STEPS: f32 = 200.0;
const SAVE: usize = 10;
/// Cores that the team leaves to the threads of TTNN, which wait for the card.
pub const SPARE_CORES: usize = 8;

/// One run, or its continuation.
pub struct Run<'a> {
    pub id: &'a str,
    /// What the database keeps to restart the run.
    pub launch: &'a serde_json::Value,
    pub options: &'a Options,
    pub rounds: NonZeroUsize,
    pub first: &'a Network,
    /// Where the weights come from, for the archive.
    pub origin: &'a serde_json::Value,
    /// The checkpoint is one atomic file with the optimizer, the games and the random streams.
    pub files: &'a Training,
    pub is_resuming: bool,
    /// Prints how long each part of a round takes.
    pub has_profile: bool,
}

/// Trains for a fixed number of rounds. A continued run repeats the uninterrupted one exactly.
#[expect(clippy::too_many_lines, reason = "keeps the training loop together")]
pub fn train(run: &Run<'_>, python: &str, mut rng: Rng) -> Result<(), Box<dyn Error>> {
    let Run {
        options,
        rounds,
        first,
        files,
        ..
    } = *run;
    let settings = options.ppo;
    fs::create_dir_all(&files.snapshots)?;
    let guests = options.league.as_deref();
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
    let train_maps: Vec<Setup> = match &options.maps {
        Some(pool_path) => {
            let entries: Vec<shuai_sim::pool::Map> = serde_json::from_slice(&fs::read(pool_path)?)?;
            entries
                .iter()
                .map(|m| m.text.parse::<Setup>())
                .collect::<Result<Vec<_>, _>>()?
        }
        None => Vec::new(),
    };
    let loaded_checkpoint = if run.is_resuming {
        let (ckpt, rival_weights) = PpoCheckpoint::load(&files.state)?;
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

    let positions = match &options.positions {
        Some(path) => PositionPool::new(crate::positions::load(path)?, schema)?,
        None => None,
    };
    if positions.is_some() != (settings.positions > 0.0) {
        return Err("use a pool of positions and the positions setting together".into());
    }
    let starts = StartSource::new(train_maps, positions, 0.0, settings, schema);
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
        options.gradient_interval > 0,
    )?;
    let mut league = League::open(&files.snapshots, 0, first, guests)?;
    let (mut tables, resumed) = if let Some((ckpt, rival_weights)) = loaded_checkpoint {
        let opt_steps = stream.device().load_checkpoint(&files.state)?;
        if opt_steps != ckpt.progress.updates {
            return Err("PPO optimizer step mismatch between checkpoint tensors and state".into());
        }
        let (saved_progress, restored_tables, saved_league) = ckpt.restore_tables(&starts)?;
        state = Progress {
            settings,
            ..saved_progress
        };
        rng = Rng::with_seed(state.rng);
        league = League::open(&files.snapshots, state.round, first, guests)?;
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
    let root = files.root.clone();
    let writer = Recorder::open(root, state.round + 1, &config, run.id, run.launch)?;
    let writer = BackgroundRecorder::start(writer);
    writer.send(RecordJob::Metrics(json!({
        "run": &state,
        "run_id": run.id,
        "attempt_id": writer.attempt_id,
    })));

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
        stream
            .device()
            .trace_round(run.id, writer.attempt_id, state.round);
        let _span = tracing::info_span!(
            "ppo",
            run_id = run.id,
            attempt_id = writer.attempt_id,
            round_id = state.round
        )
        .entered();
        let mut rollout = Rollout {
            recording: true,
            timing: run.has_profile.then(PlayTiming::default),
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
        let coverage = Coverage::count(state.round, &decisions, &pools, mean, settings);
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
                let sample = options.gradient_interval != 0
                    && state.updates.is_multiple_of(options.gradient_interval);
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
                tracing::debug!(
                    optimizer_step = state.updates,
                    epoch,
                    gradient_norm = norm,
                    learning_rate,
                    "optimizer update"
                );
                batches.push(PpoUpdate {
                    run_id: run.id.to_owned(),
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
            json!({"decided": one.decided, "open": one.open, "ticks": ticks})
        };
        stream.device().end_round();
        let learned = clock.elapsed().as_secs_f32() - played;
        let value_explained = explained(&decisions, settings);
        let line = json!({
            "run_id": run.id,
            "attempt_id": writer.attempt_id,
            "round": state.round,
            "seconds": started.elapsed().as_secs_f32(),
            "played_s": played,
            "learned_s": learned,
            "updates": updates,
            "step": state.updates,
            "policy_share": total.policy_boards / total.boards.max(1.0),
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
            "gradient_norm": norms / updates.max(1.0),
            "tactical": games(Tier::Tactical),
            "medium": games(Tier::Medium),
            "full": games(Tier::Full),
            "league": {"rival_round": league.now, "games": rollout.league[0], "won": rollout.league[1]},
        });
        println!("{line}");
        let round = Round {
            id: state.round,
            played_s: played,
            learned_s: learned,
            environment_steps: TABLES * settings.ticks,
            value_explained: Some(value_explained),
            advantage_deviation: Some(deviation),
        };
        writer.send(RecordJob::Publish {
            round,
            batches,
            coverage,
            games: rollout.games,
            line,
        });

        if state.round == 1 || state.round.is_multiple_of(SAVE) || state.round == last_round {
            writer.flush();
            let average = stream.device().export_average()?.to_vec();
            let mut origin = run.origin.clone();
            origin["settings"] = serde_json::json!(settings);
            origin["round"] = serde_json::json!(state.round);
            origin["run_id"] = serde_json::json!(run.id);
            let snapshot = state.round.is_multiple_of(5 * SAVE);
            let retain = state.round == last_round || snapshot;
            save(&files.output, shape, schema, &average, origin, retain)?;
            if snapshot {
                league.past.push((state.round, average));
            }
            if retain {
                let path = files
                    .snapshots
                    .join(format!("round-{:05}.safetensors", state.round));
                shuai_store::models::link_output(
                    &shuai_store::directory().map_err(|e| e.to_string())?,
                    &files.output,
                    &path,
                )
                .map_err(|e| e.to_string())?;
            }
            state.rng = rng.get_seed();
            let ckpt = PpoCheckpoint::capture(&state, &tables, &league);
            ckpt.save_atomic(&files.state, &mut stream, league.current_weights.as_deref())?;
        }
        if run.has_profile {
            eprintln!("[ppo {}] through save={:?}", state.round, clock.elapsed());
        }
    }
    drop(writer);
    Ok(())
}
