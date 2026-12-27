//! Searches in the latent space of a network that learned the dynamics of the game.
//!
//! The rules never run here. A position is what the network makes of an observation, and each
//! edge asks the network for the position after the moves of both players. Actions follow the
//! improved policy of Gumbel `MuZero`: the logits of the policy plus the scaled values that the
//! search found. That policy exists after every simulation, so the search can stop at any time.

use std::collections::HashMap;

use crate::{Answer, CELLS, FORESIGHT, Foresight, Moves, Network, OUTPUTS, PASS};

/// How to search. The defaults come from paired games of a network against itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatentConfig {
    /// The most latent positions to look at.
    pub simulations: usize,
    /// The actions of a position that the search considers, most likely ones first.
    pub width: usize,
    /// The most ticks to look ahead.
    pub depth: usize,
    /// How strongly a difference in the chance of winning moves the logits of the policy.
    pub scale: f32,
    /// Added to the most visits of an action before the scale, so that values count early.
    pub visits: f32,
    /// Multiplies the logits of the policy, like in training.
    pub sharpness: f32,
    pub replies: Replies,
}

/// What the search expects of the opponent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Replies {
    /// The average over what it might do.
    Unknown,
    /// Each likely move as often as the network expects it.
    Likely,
    /// Likely moves, and more often those that hurt.
    Harmful,
}

impl Default for LatentConfig {
    fn default() -> Self {
        Self {
            simulations: 64,
            width: 16,
            depth: 16,
            scale: 0.1,
            visits: 50.0,
            sharpness: 4.0,
            replies: Replies::Unknown,
        }
    }
}

/// What a search found out.
#[derive(Debug, Clone, PartialEq)]
pub struct Findings {
    /// The actions with their chance in the policy, visits and value, best first.
    pub actions: Vec<Finding>,
    pub simulations: usize,
    /// The mean and the most ticks that the simulations looked ahead.
    pub mean_depth: f32,
    pub depth: usize,
    /// The chance of winning before and after the search.
    pub win: f32,
    pub searched_win: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Finding {
    pub action: usize,
    pub prior: f32,
    pub visits: u32,
    pub value: f32,
    /// The logit after the search.
    pub score: f32,
}

#[derive(Clone, Copy)]
struct Edge {
    action: usize,
    logit: f32,
    prior: f32,
    visits: u32,
    /// The sum of the chances of winning for whoever takes the action.
    total: f32,
}

impl Edge {
    fn value(&self) -> Option<f32> {
        #[expect(clippy::cast_precision_loss, reason = "visits are few")]
        (self.visits > 0).then(|| self.total / self.visits as f32)
    }
}

struct Node {
    latent: Vec<f32>,
    turn: u32,
    /// The chance of winning that the network sees.
    win: f32,
    own: Vec<Edge>,
    /// The opponent's actions, or none if the search does not tell them apart.
    other: Vec<Edge>,
    children: HashMap<(usize, usize), usize>,
}

/// Looks ahead from a latent position in which the player may take `actions`.
///
/// `should_stop` ends the search between two simulations.
#[must_use]
pub fn search(
    network: &Network,
    latent: Vec<f32>,
    outputs: &[f32],
    actions: &[usize],
    turn: u32,
    config: LatentConfig,
    should_stop: &dyn Fn() -> bool,
) -> Findings {
    let mut nodes = vec![node(network, latent, outputs, Some(actions), turn, config)];
    let (mut depths, mut deepest, mut simulations) = (0, 0, 0);
    while simulations < config.simulations && !should_stop() {
        let mut path = Vec::with_capacity(config.depth);
        let mut at = 0;
        let win = loop {
            if path.len() == config.depth {
                break nodes[at].win;
            }
            let here = &nodes[at];
            let own = pick(&here.own, here.win, config);
            let other = match config.replies {
                Replies::Unknown => usize::MAX,
                Replies::Likely => most_missing(&here.other, |edge| edge.prior),
                Replies::Harmful => pick(&here.other, 1.0 - here.win, config),
            };
            path.push((at, own, other));
            if let Some(&child) = here.children.get(&(own, other)) {
                at = child;
                continue;
            }
            let moves = Moves {
                own: here.own[own].action,
                other: here.other.get(other).map(|edge| edge.action),
                turn: here.turn,
            };
            let latent = network.imagine(&here.latent, &[moves]);
            let outputs = network.answers(&latent);
            let child = node(network, latent, &outputs, None, moves.turn + 1, config);
            let win = child.win;
            let place = nodes.len();
            nodes[at].children.insert((own, other), place);
            nodes.push(child);
            break win;
        };
        simulations += 1;
        depths += path.len();
        deepest = deepest.max(path.len());
        for (at, own, other) in path {
            let node = &mut nodes[at];
            node.own[own].visits += 1;
            node.own[own].total += win;
            if let Some(edge) = node.other.get_mut(other) {
                edge.visits += 1;
                edge.total += 1.0 - win;
            }
        }
    }
    let root = &nodes[0];
    let scores = improved(&root.own, root.win, config);
    let mut found: Vec<Finding> = (root.own.iter().zip(scores))
        .map(|(edge, score)| Finding {
            action: edge.action,
            prior: edge.prior,
            visits: edge.visits,
            value: edge.value().unwrap_or(root.win),
            score,
        })
        .collect();
    found.sort_by(|one, other| other.score.total_cmp(&one.score));
    #[expect(clippy::cast_precision_loss, reason = "a search is short")]
    Findings {
        simulations,
        mean_depth: depths as f32 / simulations.max(1) as f32,
        depth: deepest,
        win: root.win,
        searched_win: found.first().map_or(root.win, |best| best.value),
        actions: found,
    }
}

fn node(
    network: &Network,
    latent: Vec<f32>,
    outputs: &[f32],
    actions: Option<&[usize]>,
    turn: u32,
    config: LatentConfig,
) -> Node {
    const MOVES: usize = 8 * CELLS;
    let answer = Answer::new(outputs);
    let own = if let Some(actions) = actions {
        (actions.iter())
            .map(|&action| (action, answer.action(action) * config.sharpness))
            .collect()
    } else {
        let mut logits = Vec::with_capacity(PASS + 1);
        for (token, outputs) in outputs.as_chunks::<OUTPUTS>().0.iter().enumerate() {
            let moves = outputs[..MOVES].iter().enumerate();
            logits.extend(moves.map(|(at, logit)| (token * MOVES + at, logit * config.sharpness)));
        }
        logits.push((PASS, answer.action(PASS) * config.sharpness));
        logits
    };
    let other = if config.replies == Replies::Unknown {
        Vec::new()
    } else {
        let sights = network.foresights(&latent);
        let sight = Foresight::new(&sights);
        let mut logits = Vec::with_capacity(PASS + 1);
        for (token, outputs) in sights.as_chunks::<FORESIGHT>().0.iter().enumerate() {
            let moves = outputs[..MOVES].iter().enumerate();
            logits.extend(moves.map(|(at, &logit)| (token * MOVES + at, logit)));
        }
        logits.push((PASS, sight.other_action(PASS)));
        edges(logits, config.width)
    };
    Node {
        turn,
        win: 1.0 / (1.0 + (-answer.win()).exp()),
        own: edges(own, config.width),
        other,
        children: HashMap::new(),
        latent,
    }
}

/// Keeps the most likely actions and shares the chances among them.
fn edges(mut logits: Vec<(usize, f32)>, width: usize) -> Vec<Edge> {
    let order = |one: &(usize, f32), other: &(usize, f32)| other.1.total_cmp(&one.1);
    if logits.len() > width {
        logits.select_nth_unstable_by(width - 1, order);
        logits.truncate(width);
    }
    logits.sort_by(order);
    let most = logits.first().map_or(0.0, |one| one.1);
    let sum: f32 = logits.iter().map(|one| (one.1 - most).exp()).sum();
    (logits.into_iter())
        .map(|(action, logit)| {
            let logit = logit - most - sum.ln();
            Edge {
                action,
                logit,
                prior: logit.exp(),
                visits: 0,
                total: 0.0,
            }
        })
        .collect()
}

/// Returns the logits of the policy that the values improve.
fn improved(edges: &[Edge], win: f32, config: LatentConfig) -> Vec<f32> {
    // An action without visits counts as much as the visited ones do on average, so that the
    // policy does not run away from every position that the network overrates.
    let (mut weight, mut sum, mut visits, mut most) = (0.0, 0.0, 0, 0);
    for edge in edges {
        if let Some(value) = edge.value() {
            weight += edge.prior;
            sum += edge.prior * value;
            visits += edge.visits;
            most = most.max(edge.visits);
        }
    }
    #[expect(clippy::cast_precision_loss, reason = "visits are few")]
    let (visits, most) = (visits as f32, most as f32);
    let usual = if weight > 0.0 {
        (win + visits * sum / weight) / (1.0 + visits)
    } else {
        win
    };
    let scale = (config.visits + most) * config.scale;
    (edges.iter())
        .map(|edge| edge.logit + scale * (edge.value().unwrap_or(usual) - usual))
        .collect()
}

fn pick(edges: &[Edge], win: f32, config: LatentConfig) -> usize {
    let scores = improved(edges, win, config);
    let most = scores.iter().copied().fold(f32::MIN, f32::max);
    let sum: f32 = scores.iter().map(|score| (score - most).exp()).sum();
    let chances: Vec<f32> = (scores.iter())
        .map(|score| (score - most).exp() / sum)
        .collect();
    let visits: u32 = edges.iter().map(|edge| edge.visits).sum();
    place_of_most(
        edges
            .iter()
            .zip(chances)
            .map(|(edge, chance)| missing(edge, chance, visits)),
    )
}

/// Picks the action whose share of the visits is the furthest below its chance.
fn most_missing(edges: &[Edge], chance: impl Fn(&Edge) -> f32) -> usize {
    let visits: u32 = edges.iter().map(|edge| edge.visits).sum();
    place_of_most(edges.iter().map(|edge| missing(edge, chance(edge), visits)))
}

#[expect(clippy::cast_precision_loss, reason = "visits are few")]
fn missing(edge: &Edge, chance: f32, visits: u32) -> f32 {
    chance - edge.visits as f32 / (1 + visits) as f32
}

fn place_of_most(numbers: impl Iterator<Item = f32>) -> usize {
    (numbers.enumerate())
        .max_by(|one, other| one.1.total_cmp(&other.1).then(other.0.cmp(&one.0)))
        .map_or(0, |one| one.0)
}

#[cfg(test)]
mod tests {
    use fastrand::Rng;

    use super::*;
    use crate::{INPUTS, Shape, TOKENS};

    fn findings(config: LatentConfig, stop_after: usize) -> Findings {
        let shape = Shape {
            width: 32,
            layers: 1,
            heads: 1,
            hidden: 32,
            dynamics: 1,
        };
        let mut rng = Rng::with_seed(9);
        let network = Network::random(shape, &mut rng);
        let inputs: Vec<f32> = (0..TOKENS * INPUTS).map(|_| rng.f32() - 0.5).collect();
        let latent = network.represent(&inputs, 1, 8, 8);
        let outputs = network.answers(&latent);
        let calls = std::cell::Cell::new(0);
        search(
            &network,
            latent,
            &outputs,
            &[8, 100, PASS],
            60,
            config,
            &|| {
                calls.set(calls.get() + 1);
                calls.get() > stop_after
            },
        )
    }

    #[test]
    fn every_kind_of_reply_spends_the_simulations_on_legal_actions() {
        for replies in [Replies::Unknown, Replies::Likely, Replies::Harmful] {
            let config = LatentConfig {
                replies,
                ..LatentConfig::default()
            };
            let found = findings(config, usize::MAX);
            assert_eq!(found.simulations, 64);
            assert_eq!(found.actions.iter().map(|one| one.visits).sum::<u32>(), 64);
            assert!(
                found
                    .actions
                    .iter()
                    .all(|one| [8, 100, PASS].contains(&one.action))
            );
            assert!(found.depth > 1);
        }
    }

    #[test]
    fn a_stopped_search_still_has_an_action() {
        let found = findings(LatentConfig::default(), 0);
        assert_eq!(found.simulations, 0);
        let most = found
            .actions
            .iter()
            .map(|one| one.prior)
            .fold(0.0, f32::max);
        assert!((found.actions[0].prior - most).abs() < 1e-6);
    }

    #[test]
    fn values_move_the_policy_and_unvisited_actions_stay_neutral() {
        let edge = |logit: f32, visits, total| Edge {
            action: 0,
            logit,
            prior: logit.exp(),
            visits,
            total,
        };
        let edges = [edge(-0.5, 10, 4.0), edge(-1.0, 10, 8.0), edge(-3.0, 0, 0.0)];
        let scores = improved(&edges, 0.5, LatentConfig::default());
        assert!(scores[1] > scores[0]);
        assert!((scores[2] + 3.0).abs() < 1e-6);
    }
}
