//! Fast Tenstorrent-accelerated paired development arena and per-turn latency profiler.
//!
//! Compares two move selectors sharing one checkpoint on a single Wormhole chip (or first on TT
//! vs second on CPU when checkpoints differ), reporting paired wins/losses/draws and p50/p95/p99
//! decision latency for each side.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use miette::{IntoDiagnostic, Result, miette};
use shuai::prelude::TtEvaluator;
use shuai_net::{Evaluator, Network, SearchConfig, Shuai};
use shuai_sim::prelude::{Attack, Bot, Game, View, random_map};

const MAX_TURNS: u32 = 2000;

struct Spec {
    path: String,
    network: Arc<Network>,
    build: fn(Arc<Network>) -> Shuai,
    config: SearchConfig,
}

struct TimedBot {
    inner: Shuai,
    samples_us: Vec<u128>,
}

impl TimedBot {
    fn decide_timed(&mut self, view: &View) -> Option<Attack> {
        let t0 = Instant::now();
        let mv = self.inner.decide(view);
        self.samples_us.push(t0.elapsed().as_micros());
        mv
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [first_arg, second_arg, rest @ ..] = args.as_slice() else {
        return Err(miette!(
            "usage: tt_arena <first spec> <second spec> [games] [start_seed]"
        ));
    };
    let first = parse_spec(first_arg)?;
    let second = parse_spec(second_arg)?;
    let games: u64 = rest
        .first()
        .map_or(Ok(20), |s| s.parse())
        .into_diagnostic()?;
    let seed_offset: u64 = rest.get(1).map_or(Ok(0), |s| s.parse()).into_diagnostic()?;

    let tt0: Arc<dyn Evaluator> = Arc::new(TtEvaluator::start(Path::new(&first.path), None)?);
    let tt1: Option<Arc<dyn Evaluator>> = if first.path == second.path {
        Some(Arc::clone(&tt0))
    } else {
        None
    };

    let started = Instant::now();
    let mut wins = 0_usize;
    let mut losses = 0_usize;
    let mut draws = 0_usize;
    let mut total_turns = 0_u64;
    let mut lat0 = Vec::new();
    let mut lat1 = Vec::new();

    for number in 0..games {
        let seed = seed_offset + number / 2;
        let swapped = number % 2 == 1;
        let setup = random_map(&[1, 2], seed);
        let mut game = Game::new(&setup).expect("generated maps are valid");

        let mut b0 = (first.build)(Arc::clone(&first.network))
            .with_search_config(first.config)
            .with_evaluator(Arc::clone(&tt0));
        let mut b1 = (second.build)(Arc::clone(&second.network)).with_search_config(second.config);
        if let Some(ev) = &tt1 {
            b1 = b1.with_evaluator(Arc::clone(ev));
        }
        // Keep compiler happy when unused mut not needed.
        let _ = &mut b0;
        let mut bots = [
            TimedBot {
                inner: b0,
                samples_us: Vec::new(),
            },
            TimedBot {
                inner: b1,
                samples_us: Vec::new(),
            },
        ];

        for _ in 0..MAX_TURNS {
            if game.winning_team().is_some() {
                break;
            }
            for seat in 0..2 {
                let bot_idx = if swapped { 1 - seat } else { seat };
                let view = game.view(seat, false);
                if let Some(attack) = bots[bot_idx].decide_timed(&view) {
                    game.push_attack(seat, attack, i64::from(game.turn()));
                }
            }
            game.tick();
        }
        total_turns += u64::from(game.turn());
        match game.winning_team() {
            Some(team) => {
                let seat_winner = usize::from(team - 1);
                let first_won = if swapped {
                    seat_winner == 1
                } else {
                    seat_winner == 0
                };
                if first_won {
                    wins += 1;
                } else {
                    losses += 1;
                }
            }
            None => draws += 1,
        }
        lat0.extend_from_slice(&bots[0].samples_us);
        lat1.extend_from_slice(&bots[1].samples_us);
    }

    println!(
        "{first_arg} {wins} - {losses} {second_arg}, {draws} draws ({games} games, {total_turns} turns in {:.1} s)",
        started.elapsed().as_secs_f64()
    );
    report("first ", &mut lat0);
    report("second", &mut lat1);
    Ok(())
}

fn parse_spec(spec: &str) -> Result<Spec> {
    let mut config = SearchConfig {
        batch_size: 16,
        ..SearchConfig::default()
    };
    let (build, path): (fn(Arc<Network>) -> Shuai, &str) = match spec.split_once(':') {
        Some((prefix, path)) => {
            let (mode, opts) = match prefix.split_once('[') {
                Some((m, rest)) => (m, rest.strip_suffix(']')),
                None => (prefix, None),
            };
            if let Some(opts) = opts {
                for item in opts.split(',').filter(|s| !s.is_empty()) {
                    let (k, v) = item
                        .split_once('=')
                        .ok_or_else(|| miette!("bad search option: {item}"))?;
                    match k {
                        "sims" => config.simulations = v.parse().into_diagnostic()?,
                        "batch" => config.batch_size = v.parse::<usize>().into_diagnostic()?.max(1),
                        "cpuct" => config.c_puct = v.parse().into_diagnostic()?,
                        "static" => {
                            config.static_eval_weight =
                                v.parse::<f32>().into_diagnostic()?.clamp(0.0, 1.0);
                        }
                        _ => return Err(miette!("unknown search option: {k}")),
                    }
                }
            }
            match mode {
                "raw" => (Shuai::raw, path),
                "search" => (Shuai::search, path),
                "hybrid" => (Shuai::hybrid, path),
                _ => (Shuai::new, spec),
            }
        }
        None => (Shuai::new, spec),
    };
    let network =
        Arc::new(Network::decode(&std::fs::read(path).into_diagnostic()?).into_diagnostic()?);
    Ok(Spec {
        path: path.to_owned(),
        network,
        build,
        config,
    })
}

#[expect(
    clippy::cast_precision_loss,
    reason = "sample counts and timings are small"
)]
fn report(label: &str, samples: &mut [u128]) {
    if samples.is_empty() {
        return;
    }
    samples.sort_unstable();
    let n = samples.len();
    let mean_ms = (samples.iter().sum::<u128>() as f64 / n as f64) / 1000.0;
    let p50_ms = samples[n / 2] as f64 / 1000.0;
    let p95_ms = samples[(n * 95 / 100).min(n - 1)] as f64 / 1000.0;
    let p99_ms = samples[(n * 99 / 100).min(n - 1)] as f64 / 1000.0;
    println!(
        "  {label}: mean {mean_ms:6.2} ms, p50 {p50_ms:6.2} ms, p95 {p95_ms:6.2} ms, p99 {p99_ms:6.2} ms ({n} turns)"
    );
}
