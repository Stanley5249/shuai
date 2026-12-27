//! Measures single-core forward latency, or decision latency and move changes for a checkpoint.
use std::fs;
use std::sync::Arc;
use std::time::Instant;

use shuai_net::{INPUTS, Network, Shape, Shuai, TOKENS};
use shuai_sim::prelude::{Bot, Game, random_map};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let [path, ..] = args.as_slice() {
        let network = Arc::new(Network::decode(&fs::read(path)?)?);
        measure_policy(&network);
        return Ok(());
    }
    let shape = Shape {
        width: 256,
        layers: 6,
        heads: 8,
        hidden: 768,
        dynamics: 0,
    };
    let network = Network::random(shape, &mut fastrand::Rng::with_seed(0));
    let inputs = vec![0.5; TOKENS * INPUTS];
    let started = Instant::now();
    for _ in 0..20 {
        std::hint::black_box(network.forward(&inputs));
    }
    println!("{:.1} ms", started.elapsed().as_secs_f64() * 50.0);
    Ok(())
}

fn measure_policy(network: &Arc<Network>) {
    let mut raw_us = Vec::new();
    let mut search_us = Vec::new();
    let mut changed = 0_usize;
    let mut total = 0_usize;
    for seed in 0..4_u64 {
        let setup = random_map(&[1, 2], seed);
        let mut game = Game::new(&setup).expect("generated maps are valid");
        let mut search_bot = Shuai::hybrid(Arc::clone(network));
        let mut raw_probe = Shuai::raw(Arc::clone(network));
        let mut opp = Shuai::new(Arc::clone(network));
        for turn in 0..350 {
            if game.winning_team().is_some() {
                break;
            }
            if matches!(turn, 50 | 100 | 150 | 200 | 300) {
                let view0 = game.view(0, false);
                let score = |player| {
                    let mut scores = view0.scores.iter();
                    (scores.find(|score| score.player == player))
                        .expect("both players have a score")
                };
                let (s0, s1) = (score(0), score(1));
                println!(
                    "seed {seed} t={turn:3}: hyb land={:3} army={:4} | std land={:3} army={:4}",
                    s0.land, s0.army, s1.land, s1.army
                );
            }
            let view0 = game.view(0, false);
            let t0 = Instant::now();
            let search_move = search_bot.decide(&view0);
            search_us.push(t0.elapsed().as_micros());

            let t1 = Instant::now();
            let raw_move = raw_probe.decide(&view0);
            raw_us.push(t1.elapsed().as_micros());
            raw_probe.watch(&view0, search_move);

            total += 1;
            if search_move != raw_move {
                changed += 1;
            }
            if let Some(attack) = search_move {
                game.push_attack(0, attack, i64::from(game.turn()));
            }
            let view1 = game.view(1, false);
            if let Some(attack) = opp.decide(&view1) {
                game.push_attack(1, attack, i64::from(game.turn()));
            }
            game.tick();
        }
        println!(
            "seed {seed} end t={} winner={:?}",
            game.turn(),
            game.winning_team()
        );
    }
    report("raw", &mut raw_us);
    report("search", &mut search_us);
    #[expect(clippy::cast_precision_loss, reason = "turn counts are small")]
    let pct = 100.0 * changed as f64 / total.max(1) as f64;
    println!("move changes (search != raw): {changed}/{total} ({pct:.1}%)");
}

fn report(label: &str, samples: &mut [u128]) {
    samples.sort_unstable();
    let count = samples.len().max(1);
    #[expect(clippy::cast_precision_loss, reason = "latencies are small")]
    let mean_ms = (samples.iter().sum::<u128>() as f64 / count as f64) / 1000.0;
    #[expect(clippy::cast_precision_loss, reason = "latencies are small")]
    let p95_ms = samples[(count * 95 / 100).min(count - 1)] as f64 / 1000.0;
    #[expect(clippy::cast_precision_loss, reason = "latencies are small")]
    let p99_ms = samples[(count * 99 / 100).min(count - 1)] as f64 / 1000.0;
    println!(
        "{label}: mean {mean_ms:.2} ms, p95 {p95_ms:.2} ms, p99 {p99_ms:.2} ms ({count} turns)"
    );
}
