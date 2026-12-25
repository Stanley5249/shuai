//! Benchmarks live Rust `Shuai` tick latency (p50/p95/p99) on CPU reference vs Tenstorrent.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use miette::{IntoDiagnostic, Result};
use shuai::prelude::TtEvaluator;
use shuai_net::{Evaluator, Network, Shuai};
use shuai_sim::prelude::{Bot, Game, random_map};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model_path = args
        .first()
        .map_or_else(|| Path::new("networks/shuai.safetensors"), Path::new);
    let backend = args.get(1).map_or("both", String::as_str);

    let network =
        Arc::new(Network::decode(&std::fs::read(model_path).into_diagnostic()?).into_diagnostic()?);

    if backend == "cpu" || backend == "both" {
        measure("cpu", &network, None);
    }
    if backend == "tt" || backend == "both" {
        let t0 = Instant::now();
        let eval: Arc<dyn Evaluator> = Arc::new(TtEvaluator::start(model_path, None)?);
        println!("tt startup: {:.2} s", t0.elapsed().as_secs_f64());
        measure("tt", &network, Some(&eval));
    }
    Ok(())
}

fn measure(label: &str, network: &Arc<Network>, eval: Option<&Arc<dyn Evaluator>>) {
    let mut raw_us = Vec::new();
    let mut hybrid_us = Vec::new();
    for seed in 0..2_u64 {
        let setup = random_map(&[1, 2], seed);
        let mut game = Game::new(&setup).expect("generated maps are valid");
        let mut hybrid_bot = Shuai::hybrid(Arc::clone(network));
        let mut raw_bot = Shuai::raw(Arc::clone(network));
        if let Some(ev) = &eval {
            hybrid_bot = hybrid_bot.with_evaluator(Arc::clone(ev));
            raw_bot = raw_bot.with_evaluator(Arc::clone(ev));
        }
        let mut opp = Shuai::new(Arc::clone(network));
        for _turn in 0..200 {
            if game.winning_team().is_some() {
                break;
            }
            let view0 = game.view(0, false);
            let t0 = Instant::now();
            let hybrid_move = hybrid_bot.decide(&view0);
            hybrid_us.push(t0.elapsed().as_micros());

            let t1 = Instant::now();
            let _ = raw_bot.decide(&view0);
            raw_us.push(t1.elapsed().as_micros());
            raw_bot.watch(&view0, hybrid_move);

            if let Some(attack) = hybrid_move {
                game.push_attack(0, attack, i64::from(game.turn()));
            }
            let view1 = game.view(1, false);
            if let Some(attack) = opp.decide(&view1) {
                game.push_attack(1, attack, i64::from(game.turn()));
            }
            game.tick();
        }
    }
    report(&format!("{label} raw"), &mut raw_us);
    report(&format!("{label} hybrid"), &mut hybrid_us);
}

#[expect(
    clippy::cast_precision_loss,
    reason = "sample counts and timings are small"
)]
fn report(label: &str, samples: &mut [u128]) {
    samples.sort_unstable();
    let n = samples.len().max(1);
    let mean_ms = (samples.iter().sum::<u128>() as f64 / n as f64) / 1000.0;
    let p50_ms = samples[n / 2] as f64 / 1000.0;
    let p95_ms = samples[(n * 95 / 100).min(n - 1)] as f64 / 1000.0;
    let p99_ms = samples[(n * 99 / 100).min(n - 1)] as f64 / 1000.0;
    let max_ms = samples[n - 1] as f64 / 1000.0;
    println!(
        "{label:12}: mean {mean_ms:6.2} ms, p50 {p50_ms:6.2} ms, p95 {p95_ms:6.2} ms, p99 {p99_ms:6.2} ms, max {max_ms:6.2} ms ({n} turns)"
    );
}
