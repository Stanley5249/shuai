//! Searches in the latent space of a network that learned the dynamics of the game.
//!
//! The rules never run here. A position is what the network makes of an observation, and each
//! edge asks the network for the position after the moves of both players. Actions follow the
//! improved policy of Gumbel `MuZero`: the logits of the policy plus the scaled values that the
//! search found. That policy exists after every simulation, so the search can stop at any time.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::{
    Answer, CELLS, FORESIGHT, Foresight, Frame, INPUTS, Moves, Network, OUTPUTS, Observer, PASS,
    PATCH, SIDE, TOKENS,
};

/// The moves that start in a token.
const MOVES: usize = 8 * CELLS;

/// How to search. The defaults come from paired games of a network against itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatentConfig {
    /// The most latent positions to look at for each view.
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
    /// The turned and shifted views of the map that get a tree of `simulations` each.
    pub views: usize,
    /// The threads that share the views.
    pub threads: usize,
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
            views: 1,
            threads: 1,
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

/// A search that can go on or stop after every simulation.
struct Tree<'a> {
    network: &'a Network,
    config: LatentConfig,
    nodes: Vec<Node>,
    simulations: usize,
    /// The sum and the most of the ticks that the simulations looked ahead.
    depths: usize,
    deepest: usize,
}

impl<'a> Tree<'a> {
    fn new(network: &'a Network, root: Node, config: LatentConfig) -> Self {
        Self {
            network,
            config,
            nodes: vec![root],
            simulations: 0,
            depths: 0,
            deepest: 0,
        }
    }

    fn simulate(&mut self) {
        let Self { nodes, config, .. } = self;
        let mut path = Vec::with_capacity(config.depth);
        let mut at = 0;
        let win = loop {
            if path.len() == config.depth {
                break nodes[at].win;
            }
            let here = &nodes[at];
            let own = pick(&here.own, here.win, *config);
            let other = match config.replies {
                Replies::Unknown => usize::MAX,
                Replies::Likely => most_missing(&here.other, |edge| edge.prior),
                Replies::Harmful => pick(&here.other, 1.0 - here.win, *config),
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
            let latent = self.network.imagine(&here.latent, &[moves]);
            let outputs = self.network.answers(&latent);
            let child = Node::new(
                self.network,
                latent,
                &outputs,
                None,
                moves.turn + 1,
                *config,
            );
            let win = child.win;
            let place = nodes.len();
            nodes[at].children.insert((own, other), place);
            nodes.push(child);
            break win;
        };
        self.simulations += 1;
        self.depths += path.len();
        self.deepest = self.deepest.max(path.len());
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
    let root = Node::new(network, latent, outputs, Some(actions), turn, config);
    let mut tree = Tree::new(network, root, config);
    while tree.simulations < config.simulations && !should_stop() {
        tree.simulate();
    }
    merge(&[tree], config)
}

/// Looks ahead from what `observer` sees if the player may take `actions`, with a tree for each of several views of the map.
///
/// The network errs in another way for each turned or shifted view, so the mean over the views
/// has less noise. The threads share the views and take turns between their trees, so that the
/// search can stop at any time. The actions of the result are codes of the observer's own frame.
///
/// # Panics
/// Panics if the map does not fit a fast-path board.
#[must_use]
pub fn search_views(
    network: &Network,
    observer: &Observer,
    actions: &[usize],
    turn: u32,
    config: LatentConfig,
    should_stop: &dyn Fn() -> bool,
) -> Findings {
    let frame = observer.frame();
    assert!(frame.is_fast_board(), "the latent space has fast boards");
    let frames = Frame::symmetries(frame.grid(), config.views.max(1));
    // The first view always gets its answer, so there is always a move.
    let is_late = AtomicBool::new(false);
    let mut views = share_out(&frames, config.threads, &is_late, should_stop, |frame| {
        let mut inputs = vec![0.0; TOKENS * INPUTS];
        observer.encode_for(frame, &mut inputs);
        let latent = network.represent(&inputs, 1, SIDE / PATCH, SIDE / PATCH);
        let outputs = network.answers(&latent);
        let answer = Answer::new(&outputs);
        let actions: Vec<usize> = actions
            .iter()
            .map(|&code| {
                observer.frame().attack(code).map_or(PASS, |attack| {
                    frame.action(attack).expect("each view has all moves")
                })
            })
            .collect();
        let logits = actions
            .iter()
            .map(|&one| answer.action(one) * config.sharpness);
        // Views differ in the level of their logits, which means nothing.
        let edges = edges(logits.enumerate().collect(), actions.len());
        let mut logits = vec![0.0; actions.len()];
        for edge in &edges {
            logits[edge.action] = edge.logit;
        }
        View {
            latent,
            win: sigmoid(answer.win()),
            actions,
            logits,
        }
    });
    #[expect(clippy::cast_precision_loss, reason = "views are few")]
    let count = views.len() as f32;
    let mean = |place: usize| views.iter().map(|view| view.logits[place]).sum::<f32>() / count;
    let own = edges(
        (0..actions.len())
            .map(|place| (place, mean(place)))
            .collect(),
        config.width,
    );
    let win = views.iter().map(|view| view.win).sum::<f32>() / count;
    let places: Vec<usize> = own.iter().map(|edge| edge.action).collect();
    let mut trees: Vec<Tree> = views
        .iter_mut()
        .map(|view| {
            // All trees share the mean policy and chance of winning at their root.
            let own = own.iter().map(|&edge| Edge {
                action: view.actions[edge.action],
                ..edge
            });
            let latent = std::mem::take(&mut view.latent);
            let root = Node {
                turn,
                win,
                own: own.collect(),
                other: Node::replies(network, &latent, config),
                children: HashMap::new(),
                latent,
            };
            Tree::new(network, root, config)
        })
        .collect();
    if config.simulations > 0 {
        let workers = config.threads.clamp(1, trees.len());
        let share = trees.len().div_ceil(workers);
        let work = |trees: &mut [Tree], stop: &dyn Fn() -> bool| {
            for _ in 0..config.simulations {
                for tree in &mut *trees {
                    if stop() {
                        return;
                    }
                    tree.simulate();
                }
            }
        };
        let mut shares = trees.chunks_mut(share);
        let first = shares.next().expect("there is a view");
        std::thread::scope(|scope| {
            let others: Vec<_> = shares
                .map(|trees| scope.spawn(|| work(trees, &|| is_late.load(Ordering::Relaxed))))
                .collect();
            work(first, &|| tell(&is_late, should_stop));
            while !tell(&is_late, should_stop) && others.iter().any(|one| !one.is_finished()) {
                std::thread::yield_now();
            }
        });
    }
    let mut found = merge(&trees, config);
    // The first tree names the actions in its own frame.
    let names: HashMap<usize, usize> = (trees[0].nodes[0].own.iter())
        .zip(places)
        .map(|(edge, place)| (edge.action, actions[place]))
        .collect();
    for one in &mut found.actions {
        one.action = names[&one.action];
    }
    found
}

/// What the network says about one view of a position.
struct View {
    latent: Vec<f32>,
    win: f32,
    /// The code of each action in the frame of the view, and its logit.
    actions: Vec<usize>,
    logits: Vec<f32>,
}

/// Asks the caller whether to stop, and tells the other threads.
fn tell(is_late: &AtomicBool, should_stop: &dyn Fn() -> bool) -> bool {
    if should_stop() {
        is_late.store(true, Ordering::Relaxed);
    }
    is_late.load(Ordering::Relaxed)
}

/// Runs `work` for the items on some threads, and returns the results that came in time.
fn share_out<T: Sync, U: Send>(
    items: &[T],
    threads: usize,
    is_late: &AtomicBool,
    should_stop: &dyn Fn() -> bool,
    work: impl Fn(&T) -> U + Sync,
) -> Vec<U> {
    let share = items.len().div_ceil(threads.clamp(1, items.len()));
    let (mine, others) = items.split_at(share.min(items.len()));
    let work = &work;
    std::thread::scope(|scope| {
        let others: Vec<_> = others
            .chunks(share)
            .map(|items| {
                scope.spawn(move || {
                    (items.iter())
                        .take_while(|_| !is_late.load(Ordering::Relaxed))
                        .map(work)
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut done = vec![work(&mine[0])];
        for item in &mine[1..] {
            if tell(is_late, should_stop) {
                break;
            }
            done.push(work(item));
        }
        for other in others {
            done.extend(other.join().expect("the network does not fail"));
        }
        done
    })
}

/// Joins the roots of trees that have the same actions in the same order.
fn merge(trees: &[Tree], config: LatentConfig) -> Findings {
    let root = &trees[0].nodes[0];
    let mut own = root.own.clone();
    for tree in &trees[1..] {
        for (sum, edge) in own.iter_mut().zip(&tree.nodes[0].own) {
            sum.visits += edge.visits;
            sum.total += edge.total;
        }
    }
    let scores = improved(&own, root.win, config);
    let mut found: Vec<Finding> = (own.iter().zip(scores))
        .map(|(edge, score)| Finding {
            action: edge.action,
            prior: edge.prior,
            visits: edge.visits,
            value: edge.value().unwrap_or(root.win),
            score,
        })
        .collect();
    found.sort_by(|one, other| other.score.total_cmp(&one.score));
    let simulations: usize = trees.iter().map(|tree| tree.simulations).sum();
    let depths: usize = trees.iter().map(|tree| tree.depths).sum();
    #[expect(clippy::cast_precision_loss, reason = "a search is short")]
    Findings {
        simulations,
        mean_depth: depths as f32 / simulations.max(1) as f32,
        depth: trees.iter().map(|tree| tree.deepest).max().unwrap_or(0),
        win: root.win,
        searched_win: found.first().map_or(root.win, |best| best.value),
        actions: found,
    }
}

impl Node {
    fn new(
        network: &Network,
        latent: Vec<f32>,
        outputs: &[f32],
        actions: Option<&[usize]>,
        turn: u32,
        config: LatentConfig,
    ) -> Self {
        let answer = Answer::new(outputs);
        let own = if let Some(actions) = actions {
            (actions.iter())
                .map(|&action| (action, answer.action(action) * config.sharpness))
                .collect()
        } else {
            let mut logits = Vec::with_capacity(PASS + 1);
            for (token, outputs) in outputs.as_chunks::<OUTPUTS>().0.iter().enumerate() {
                let moves = outputs[..MOVES].iter().enumerate();
                logits.extend(
                    moves.map(|(at, logit)| (token * MOVES + at, logit * config.sharpness)),
                );
            }
            logits.push((PASS, answer.action(PASS) * config.sharpness));
            logits
        };
        Self {
            turn,
            win: sigmoid(answer.win()),
            own: edges(own, config.width),
            other: Self::replies(network, &latent, config),
            children: HashMap::new(),
            latent,
        }
    }

    /// Returns the likely moves of the opponent, or none if the search does not tell them apart.
    fn replies(network: &Network, latent: &[f32], config: LatentConfig) -> Vec<Edge> {
        if config.replies == Replies::Unknown {
            return Vec::new();
        }
        let sights = network.foresights(latent);
        let sight = Foresight::new(&sights);
        let mut logits = Vec::with_capacity(PASS + 1);
        for (token, outputs) in sights.as_chunks::<FORESIGHT>().0.iter().enumerate() {
            let moves = outputs[..MOVES].iter().enumerate();
            logits.extend(moves.map(|(at, &logit)| (token * MOVES + at, logit)));
        }
        logits.push((PASS, sight.other_action(PASS)));
        edges(logits, config.width)
    }
}

fn sigmoid(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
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
    use shuai_sim::prelude::*;

    use super::*;
    use crate::Shape;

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

    #[test]
    fn views_share_actions_whatever_the_threads() {
        let shape = Shape {
            width: 32,
            layers: 1,
            heads: 1,
            hidden: 32,
            dynamics: 1,
        };
        let network = Network::random(shape, &mut Rng::with_seed(9));
        let mut game = Game::new(&random_map(&[1, 2], 7)).unwrap();
        while game.turn() < 20 {
            game.tick();
        }
        let view = game.view(0, false);
        let observer = Observer::new(&view, Frame::new(view.grid).unwrap()).unwrap();
        let actions: Vec<usize> = observer.actions().chain([PASS]).collect();
        assert!(actions.len() > 1);
        let look = |views, threads, simulations| {
            let config = LatentConfig {
                simulations,
                views,
                threads,
                ..LatentConfig::default()
            };
            search_views(&network, &observer, &actions, 20, config, &|| false)
        };
        let one = look(6, 1, 8);
        assert_eq!(one, look(6, 3, 8));
        assert_eq!(one.simulations, 48);
        assert!(one.actions.iter().all(|one| actions.contains(&one.action)));
        let config = LatentConfig {
            views: 6,
            threads: 3,
            ..LatentConfig::default()
        };
        let stopped = search_views(&network, &observer, &actions, 20, config, &|| true);
        assert_eq!(stopped.simulations, 0);
        assert!(actions.contains(&stopped.actions[0].action));
    }
}
