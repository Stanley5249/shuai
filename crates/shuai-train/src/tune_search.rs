//! Self-play Evolution Strategies (ES) tuner for [`SearchWeights`].
//!
//! Plays strictly symmetric paired self-play games on training seeds (`100_000+`) using
//! antithetic perturbations against both the opposite perturbation and a rolling pool of
//! past self-play search weights. Never trains against `standard`, `Human.exe`, or dev seeds.

use std::error::Error;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use fastrand::Rng;
use rayon::prelude::*;
use shuai_net::{Network, SEARCH_WEIGHTS, SearchWeights, Shuai};
use shuai_sim::prelude::{Bot, play, random_map};

const TRAIN_SEED_BASE: u64 = 100_000;
const MAX_TURNS: u32 = 1200;
const POP_PAIRS: usize = 10;
const POOL_SIZE: usize = 6;
const SIGMA_START: f32 = 1.6;
const SIGMA_END: f32 = 0.6;
const STEP_SIZE: f32 = 0.85;

pub fn tune(
    weights_path: &str,
    output: &Path,
    seed: u64,
    generations: usize,
) -> Result<(), Box<dyn Error>> {
    let base = Network::decode(&fs::read(weights_path)?)?;
    let mut current = base.search_weights().cloned().unwrap_or_default();
    let mut ema = current.clone();
    let mut pool: Vec<SearchWeights> = vec![current.clone()];
    let mut rng = Rng::with_seed(seed);
    let started = Instant::now();

    for gen_idx in 1..=generations {
        let gen_start = Instant::now();
        let progress = (gen_idx - 1) as f32 / generations.max(1) as f32;
        let sigma = SIGMA_START + (SIGMA_END - SIGMA_START) * progress;

        let noises: Vec<[f32; SEARCH_WEIGHTS]> = (0..POP_PAIRS)
            .map(|_| std::array::from_fn(|_| sample_normal(&mut rng)))
            .collect();

        // Each perturbation pair plays 2 swapped games vs its antithetic twin and 2 swapped
        // games vs a sampled historical self-play checkpoint (40 full games per generation).
        let base_seed = TRAIN_SEED_BASE + (gen_idx as u64) * 100;
        let opp_indices: Vec<usize> = (0..POP_PAIRS).map(|_| rng.usize(0..pool.len())).collect();

        let scores: Vec<(f32, usize, usize, usize)> = noises
            .par_iter()
            .enumerate()
            .map(|(idx, noise)| {
                let plus = perturb(&current, noise, sigma);
                let minus = perturb(&current, noise, -sigma);
                let net_plus = Arc::new(base.with_search_weights(plus));
                let net_minus = Arc::new(base.with_search_weights(minus));
                let net_pool = Arc::new(base.with_search_weights(pool[opp_indices[idx]].clone()));

                let map_a = base_seed + (idx as u64) * 2;
                let map_b = map_a + 1;

                // Head-to-head antithetic mirror (weight 1.0).
                let (s_h2h, w1, l1, d1) = paired_score(&net_plus, &net_minus, map_a);
                // Differential score vs same historical self-play checkpoint on the same map.
                let (s_p, w2, l2, d2) = paired_score(&net_plus, &net_pool, map_b);
                let (s_m, w3, l3, d3) = paired_score(&net_minus, &net_pool, map_b);

                let diff = s_h2h + 0.5 * (s_p - s_m);
                (diff, w1 + w2 + w3, l1 + l2 + l3, d1 + d2 + d3)
            })
            .collect();

        let mut grad = [0.0_f32; SEARCH_WEIGHTS];
        let (mut wins, mut losses, mut draws) = (0_usize, 0_usize, 0_usize);
        for (noise, &(diff, w, l, d)) in noises.iter().zip(&scores) {
            wins += w;
            losses += l;
            draws += d;
            for (g, &eps) in grad.iter_mut().zip(noise) {
                *g += diff * eps;
            }
        }
        let scale = 1.0 / (POP_PAIRS as f32);
        let norm = grad.iter().map(|g| g * g).sum::<f32>().sqrt().max(1e-6);
        let step = STEP_SIZE * (1.0 - 0.5 * progress);
        for (w, g) in current.0.iter_mut().zip(grad) {
            let delta = (g * scale / (norm * scale).max(0.5)) * step;
            *w = (*w + delta).clamp(-40.0, 50.0);
        }
        // Keep EMA smooth so noisy generations never cause oscillations.
        let alpha = if gen_idx <= 4 { 0.45 } else { 0.25 };
        for (e, &w) in ema.0.iter_mut().zip(&current.0) {
            *e += alpha * (w - *e);
        }
        if gen_idx % 4 == 0 {
            if pool.len() >= POOL_SIZE {
                pool.remove(0);
            }
            pool.push(ema.clone());
        }

        // Quick self-play check of EMA against initial default weights on unseen training seeds.
        let check_seed = TRAIN_SEED_BASE + 50_000 + (gen_idx as u64) * 10;
        let ema_net = Arc::new(base.with_search_weights(ema.clone()));
        let init_net = Arc::new(base.with_search_weights(SearchWeights::default()));
        let (cw, cl, cd) = (0..4_u64)
            .into_par_iter()
            .map(|offset| {
                let (_, w, l, d) = paired_score(&ema_net, &init_net, check_seed + offset);
                (w, l, d)
            })
            .reduce(|| (0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

        println!(
            "gen {gen_idx:2}/{generations}, {:.0} s ({:.1} s/gen): sigma={sigma:.2}, games {wins}W/{losses}L/{draws}D, vs_init {cw}-{cl}-{cd}, w[p={:.2} g={:.1} e={:.1} ct={:.1} c={:.1} fg={:.1} sc={:.1} cg={:.1} hg={:.1} v={:.1}]",
            started.elapsed().as_secs_f32(),
            gen_start.elapsed().as_secs_f32(),
            ema.0[0],
            ema.0[1],
            ema.0[5],
            ema.0[16],
            ema.0[4],
            ema.0[19],
            ema.0[20],
            ema.0[21],
            ema.0[22],
            ema.0[23],
        );

        let saved = base.with_search_weights(ema.clone());
        let partial = output.with_extension("partial");
        fs::write(&partial, saved.encode())?;
        fs::rename(partial, output)?;
    }
    Ok(())
}

/// Plays 2 swapped-seat games on `map_seed` and returns `(score_in_-1..1, wins, losses, draws)`.
fn paired_score(
    first: &Arc<Network>,
    second: &Arc<Network>,
    map_seed: u64,
) -> (f32, usize, usize, usize) {
    let setup = random_map(&[1, 2], map_seed);
    let (mut wins, mut losses, mut draws) = (0_usize, 0_usize, 0_usize);
    for swapped in [false, true] {
        let mut bots: [Box<dyn Bot>; 2] = if swapped {
            [
                Box::new(Shuai::hybrid(Arc::clone(second))),
                Box::new(Shuai::hybrid(Arc::clone(first))),
            ]
        } else {
            [
                Box::new(Shuai::hybrid(Arc::clone(first))),
                Box::new(Shuai::hybrid(Arc::clone(second))),
            ]
        };
        let game = play(&setup, &mut bots, MAX_TURNS).expect("generated maps are valid");
        match game.winning_team() {
            Some(team) => {
                let side = usize::from(team - 1);
                let first_won = if swapped { side == 1 } else { side == 0 };
                if first_won {
                    wins += 1;
                } else {
                    losses += 1;
                }
            }
            None => draws += 1,
        }
    }
    let score = (wins as f32 - losses as f32) / 2.0;
    (score, wins, losses, draws)
}

fn perturb(base: &SearchWeights, noise: &[f32; SEARCH_WEIGHTS], sigma: f32) -> SearchWeights {
    let mut out = base.0;
    for (slot, &eps) in out.iter_mut().zip(noise) {
        *slot = (*slot + sigma * eps).clamp(-40.0, 50.0);
    }
    SearchWeights(out)
}

fn sample_normal(rng: &mut Rng) -> f32 {
    let u1 = rng.f32().max(1e-7);
    let u2 = rng.f32();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}
