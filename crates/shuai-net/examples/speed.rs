//! Measures single-core forward latency.
use std::time::Instant;

use shuai_net::{INPUTS, Network, Shape, TOKENS};

fn main() {
    let shape = Shape {
        width: 256,
        layers: 6,
        heads: 8,
        hidden: 768,
        dynamics: 0,
        spatial: false,
    };
    let network = Network::random(shape, &mut fastrand::Rng::with_seed(0));
    let inputs = vec![0.5; TOKENS * INPUTS];
    let started = Instant::now();
    for _ in 0..20 {
        std::hint::black_box(network.forward(&inputs));
    }
    println!("{:.1} ms", started.elapsed().as_secs_f64() * 50.0);
}
