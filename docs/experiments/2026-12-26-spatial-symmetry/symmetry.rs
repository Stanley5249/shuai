use shuai_net::{Answer, Frame, INPUTS, Network, Observer, PASS, TOKENS};
use shuai_sim::prelude::*;

fn softmax(mut x: Vec<f32>) -> Vec<f32> {
    let m = x.iter().copied().reduce(f32::max).unwrap();
    for v in &mut x {
        *v = (*v - m).exp();
    }
    let s = x.iter().sum::<f32>();
    for v in &mut x {
        *v /= s;
    }
    x
}

fn top(x: &[f32]) -> usize {
    (0..x.len()).max_by(|&i, &j| x[i].total_cmp(&x[j])).unwrap()
}

fn total_variation(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| (a - b).abs()).sum::<f32>() / 2.
}

fn position(f: &Frame, i: usize) -> (usize, usize) {
    let s = f.slot(i);
    (s / 72 * 3 + s % 9 / 3, s / 9 % 8 * 3 + s % 3)
}

fn main() {
    let net = Network::decode(&std::fs::read(std::env::args().nth(1).unwrap()).unwrap()).unwrap();
    let mut rng = fastrand::Rng::with_seed(77);
    println!("id,seat,t,frame,changed,tv,belief,value_delta,margin,known");
    for line in std::fs::read_to_string(std::env::args().nth(2).unwrap())
        .unwrap()
        .lines()
    {
        let (id, s, moves): (String, Setup, Vec<[usize; 5]>) = serde_json::from_str(line).unwrap();
        let g = s.grid;
        let (h, w) = (g.height, g.width);
        let mut frames = vec![Frame::new(g).unwrap()];
        for (k, (a, b)) in [
            ((0, w - 1), (h - 1, 0)),
            ((0, h - 1), (w - 1, 0)),
            ((0, 1), (h - 1, w)),
            ((0, 3), (h - 1, w + 2)),
            ((0, 0), (h - 1, w - 1)),
        ]
        .into_iter()
        .enumerate()
        {
            // Frame exposes random augmentation but keeps placement private.
            let f = (0..100000)
                .map(|_| Frame::random(g, &mut rng))
                .find(|f| {
                    position(f, 0) == a
                        && position(f, g.size() - 1) == b
                        && (position(f, 1).0 == usize::from(k == 1))
                })
                .unwrap();
            frames.push(f);
        }
        for seat in 0..2 {
            let mut game = Game::new(&s).unwrap();
            let mut observers: Vec<_> = frames
                .iter()
                .map(|f| Observer::new(&game.view(seat, false), f.clone()).unwrap())
                .collect();
            for t in 0..=300 {
                if [50, 150, 300].contains(&t) {
                    let attacks: Vec<_> = observers[0]
                        .actions()
                        .map(|a| frames[0].attack(a).unwrap())
                        .collect();
                    if !attacks.is_empty() {
                        let mut results = vec![];
                        for o in &observers {
                            let f = o.frame();
                            let mut x = vec![0.; TOKENS * INPUTS];
                            o.encode(&mut x);
                            let y = net.forward(&x);
                            let a = Answer::new(&y);
                            let codes: Vec<_> =
                                attacks.iter().map(|&m| f.action(m).unwrap()).collect();
                            let mut sorted = codes.clone();
                            sorted.sort();
                            let mut legal: Vec<_> = o.actions().collect();
                            legal.sort();
                            assert_eq!(sorted, legal);
                            let p = softmax(
                                codes
                                    .iter()
                                    .map(|&c| a.action(c))
                                    .chain([a.action(PASS)])
                                    .collect(),
                            );
                            let b = softmax((0..g.size()).map(|i| a.general(f.slot(i))).collect());
                            results.push((p, b, 1. / (1. + (-a.win()).exp())));
                        }
                        if observers[0].enemy_home().is_none() {
                            let home = s.generals[1 - seat];
                            let mean: Vec<f32> = (0..g.size())
                                .map(|i| results[..4].iter().map(|r| r.1[i]).sum::<f32>() / 4.)
                                .collect();
                            eprintln!(
                                "{id},{seat},{t},{},{},{},{}",
                                results[0].1[home],
                                mean[home],
                                top(&results[0].1) == home,
                                top(&mean) == home
                            );
                        }
                        let (p, b, v) = &results[0];
                        let best = top(p);
                        let gap = p[best]
                            - p.iter()
                                .enumerate()
                                .filter(|(i, _)| *i != best)
                                .map(|(_, x)| *x)
                                .reduce(f32::max)
                                .unwrap();
                        for ((q, c, u), name) in results[1..]
                            .iter()
                            .zip(["mirror", "rot90", "shift1", "shift3", "repeat"])
                        {
                            println!(
                                "{id},{seat},{t},{name},{},{},{},{},{gap},{}",
                                usize::from(top(q) != best),
                                total_variation(p, q),
                                total_variation(b, c),
                                (v - u).abs(),
                                observers[0].enemy_home().is_some()
                            );
                        }
                    }
                }
                if t == 300 {
                    break;
                }
                let mut mine = None;
                for &[_, player, start, end, half] in moves.iter().filter(|m| m[0] == t) {
                    let m = Attack {
                        start,
                        end,
                        half: half == 1,
                    };
                    game.push_attack(player, m, t as i64);
                    if player == seat {
                        mine = Some(m)
                    }
                }
                game.tick();
                let view = game.view(seat, false);
                for o in &mut observers {
                    o.moved(mine);
                    o.update(&view);
                }
            }
            assert_eq!(game.moves().len(), moves.len());
        }
    }
}
