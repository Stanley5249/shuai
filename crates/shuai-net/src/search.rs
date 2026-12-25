//! Learned-belief and value-guided multi-step beam search over legal fog observations.
//!
//! Uses only what [`View`] and [`Observer`] legally know plus the [`Network`]'s learned
//! policy, hidden-general belief, hidden-enemy-land belief, and win-value predictions.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};

use shuai_sim::prelude::{Attack, Terrain, View};

use crate::{Answer, INPUTS, Network, Observer, TOKENS, Thoughts};

const DEPTH: usize = 12;
const BEAM_WIDTH: usize = 36;
const MAX_DEFEND_DIST: usize = 8;
const VALUE_RERANK_TOP_K: usize = 3;
const VALUE_RERANK_MARGIN: f32 = 5.0;
const VALUE_ROLLOUT_STEPS: usize = 3;
const INF: usize = usize::MAX / 4;

type MoveKey = (usize, usize, bool);

fn attack_key(attack: Attack) -> MoveKey {
    (attack.start, attack.end, attack.half)
}

fn option_key(attack: Option<Attack>) -> Option<MoveKey> {
    attack.map(attack_key)
}

#[derive(Clone, Copy)]
struct Threat {
    tile: usize,
    dist: usize,
    surplus: i32,
}

struct Context {
    me: Terrain,
    enemy: Terrain,
    home: usize,
    enemy_home: Option<usize>,
    my_army: i32,
    opp_army: i32,
    my_land: i32,
    opp_land: i32,
    is_city: Vec<bool>,
    p_gen: Vec<f32>,
    p_enemy: Vec<f32>,
    goal_pot: Vec<f32>,
    home_dist: Vec<usize>,
    home_path_cost: Vec<i32>,
    nearest_enemy_home_dist: usize,
    threat: Option<Threat>,
    threat_path: Vec<bool>,
    empty_value: f32,
    last_move: Option<Attack>,
}

#[derive(Clone, Copy)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "compact tactical flags for a beam search state"
)]
struct BeamNode {
    first_move: Attack,
    tile: usize,
    army: i32,
    visited: [u16; DEPTH + 1],
    len: u8,
    first_log_p: f32,
    killed_general: bool,
    saved_home: bool,
    home_unsafe: bool,
    enemy_cities: u8,
    neutral_cities: u8,
    enemy_tiles: u8,
    empty_tiles: u8,
    fog_enemy_exp: f32,
    fog_reveal: f32,
    enemy_army_wiped: i32,
    net_army_spent: i32,
    gathered_army: i32,
    exposure_penalty: f32,
    start_goal_pot: f32,
    max_goal_pot: f32,
    backtrack: bool,
    score: f32,
}

impl BeamNode {
    fn depth(&self) -> usize {
        usize::from(self.len.saturating_sub(1))
    }

    fn contains(&self, tile: usize) -> bool {
        let Ok(tile) = u16::try_from(tile) else {
            return false;
        };
        self.visited[..usize::from(self.len)].contains(&tile)
    }

    /// Extracts up to `max_steps` planned attacks along this beam trajectory for multi-step
    /// neural value lookahead.
    fn plan_steps(&self, max_steps: usize) -> Vec<Attack> {
        let steps = self.depth().min(max_steps);
        let mut out = Vec::with_capacity(steps);
        for index in 0..steps {
            let start = usize::from(self.visited[index]);
            let end = usize::from(self.visited[index + 1]);
            let half = index == 0 && self.first_move.half;
            out.push(Attack { start, end, half });
        }
        out
    }
}

/// Ranks legal moves using only root neural outputs (`action`, `general`, `enemy_land`)
/// and multi-step belief beam search, with zero extra network forward passes.
///
/// Used both by inference search and by fast search-guided self-play training.
#[must_use]
pub fn rank_candidates(
    view: &View,
    observer: &Observer,
    outputs: &[f32],
    thoughts: &Thoughts,
) -> Vec<(Attack, f32)> {
    if view.generals.len() != 2 {
        return Vec::new();
    }
    let Some(context) = build_context(view, observer, outputs, thoughts) else {
        return Vec::new();
    };
    let mut log_probs: HashMap<Option<MoveKey>, f32> = HashMap::with_capacity(thoughts.moves.len());
    for &(attack, chance) in &thoughts.moves {
        log_probs.insert(option_key(attack), chance.max(1e-6).ln());
    }
    let ranked = gather_all_candidates(view, observer, &context, &log_probs);
    ranked
        .into_iter()
        .map(|node| (node.first_move, node.score))
        .collect()
}

/// Chooses a move by running multi-step belief beam search steered before pruning by the
/// network's policy, general belief, and enemy-land belief, then reranking competitive
/// candidates with multi-step simulated post-state neural value `V(s')`.
pub(super) fn choose(
    view: &View,
    observer: &Observer,
    network: &Network,
    outputs: &[f32],
    thoughts: &Thoughts,
) -> Option<Attack> {
    if view.generals.len() != 2 {
        return thoughts.moves.first().and_then(|&(attack, _)| attack);
    }
    let Some(context) = build_context(view, observer, outputs, thoughts) else {
        return thoughts.moves.first().and_then(|&(attack, _)| attack);
    };

    let mut log_probs: HashMap<Option<MoveKey>, f32> = HashMap::with_capacity(thoughts.moves.len());
    for &(attack, chance) in &thoughts.moves {
        log_probs.insert(option_key(attack), chance.max(1e-6).ln());
    }

    let best_by_first = gather_all_candidates(view, observer, &context, &log_probs);
    if best_by_first.is_empty() {
        return thoughts.moves.first().and_then(|&(attack, _)| attack);
    }

    // Immediate forced general capture or emergency lethal save wins without extra forwards.
    if best_by_first[0].killed_general || (best_by_first[0].saved_home && context.threat.is_some())
    {
        return Some(best_by_first[0].first_move);
    }

    let top_beam_score = best_by_first[0].score;
    let mut shortlist: Vec<(Option<Attack>, Vec<Attack>, f32)> =
        Vec::with_capacity(VALUE_RERANK_TOP_K + 1);
    for node in &best_by_first {
        if shortlist.len() >= VALUE_RERANK_TOP_K {
            break;
        }
        if shortlist.is_empty() || top_beam_score - node.score <= VALUE_RERANK_MARGIN {
            shortlist.push((
                Some(node.first_move),
                node.plan_steps(VALUE_ROLLOUT_STEPS),
                node.score,
            ));
        }
    }
    if let Some(&(raw_best, raw_prob)) = thoughts.moves.first()
        && raw_prob >= 0.15
        && !shortlist.iter().any(|(cand, _, _)| *cand == raw_best)
    {
        let (steps, fallback_score) = if let Some(attack) = raw_best {
            if let Some(node) = best_by_first.iter().find(|node| node.first_move == attack) {
                (node.plan_steps(VALUE_ROLLOUT_STEPS), node.score)
            } else {
                (vec![attack], top_beam_score - VALUE_RERANK_MARGIN)
            }
        } else {
            let pass_lp = log_probs.get(&None).copied().unwrap_or(-6.0);
            let score = if context.threat.is_some() {
                -200.0
            } else {
                1.2 * pass_lp
            };
            (Vec::new(), score)
        };
        if top_beam_score - fallback_score <= VALUE_RERANK_MARGIN {
            shortlist.push((raw_best, steps, fallback_score));
        }
    }

    if shortlist.len() == 1 {
        return shortlist[0].0;
    }

    let mut chosen = shortlist[0].0;
    let mut best_total = f32::NEG_INFINITY;
    for (candidate, plan, beam_score) in &shortlist {
        let post_win = simulate_plan_value(view, observer, network, &context, plan);
        let delta_v = post_win - thoughts.win;
        let lp = log_probs
            .get(&option_key(*candidate))
            .copied()
            .unwrap_or(-6.0);
        let total = (*beam_score - top_beam_score) + 12.0 * delta_v + 0.35 * lp;
        if total > best_total {
            best_total = total;
            chosen = *candidate;
        }
    }
    chosen
}

fn gather_all_candidates(
    view: &View,
    observer: &Observer,
    context: &Context,
    log_probs: &HashMap<Option<MoveKey>, f32>,
) -> Vec<BeamNode> {
    let mut ranked = beam_search(view, observer, context, log_probs);
    add_front_gather_candidate(view, context, log_probs, &mut ranked);
    add_city_gather_candidate(view, observer, context, log_probs, &mut ranked);
    add_home_defense_gather_candidate(view, context, log_probs, &mut ranked);
    ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
    ranked
}

/// Inserts or upgrades a candidate in `ranked` by its `first_move`.
fn upsert_candidate(ranked: &mut Vec<BeamNode>, candidate: BeamNode) {
    if let Some(existing) = ranked
        .iter_mut()
        .find(|node| node.first_move == candidate.first_move)
    {
        if candidate.score > existing.score {
            *existing = candidate;
        }
    } else {
        ranked.push(candidate);
    }
}

/// Computes a bounded-turn deepest-first gather tree rooted at `root`, returning the best
/// outer leaf move and the total army gatherable within `budget` turns.
fn bounded_gather_tree(
    view: &View,
    context: &Context,
    root: usize,
    budget: usize,
) -> Option<(Attack, i32)> {
    let size = view.grid.size();
    let reserve = home_soft_reserve(view, context);
    let avail = |tile: usize| {
        let keep = if tile == context.home { reserve } else { 1 };
        (view.armies[tile] - keep).max(0)
    };

    let mut depth = vec![INF; size];
    let mut parent = vec![INF; size];
    let mut queue = VecDeque::new();
    depth[root] = 0;
    queue.push_back(root);
    while let Some(tile) = queue.pop_front() {
        let d = depth[tile];
        if d >= budget {
            continue;
        }
        for next in view.grid.neighbors(tile) {
            if depth[next] == INF && view.terrain[next] == context.me {
                depth[next] = d + 1;
                parent[next] = tile;
                queue.push_back(next);
            }
        }
    }

    let mut selected = vec![false; size];
    selected[root] = true;
    let mut edges_used = 0_usize;
    let mut total_gain = avail(root);

    while edges_used < budget {
        let mut best_branch: Option<(f32, usize, usize, i32)> = None;
        for tile in 0..size {
            if selected[tile] || depth[tile] > budget {
                continue;
            }
            let mut cursor = tile;
            let mut needed = 0_usize;
            let mut gain = 0_i32;
            while !selected[cursor] {
                gain += avail(cursor);
                needed += 1;
                cursor = parent[cursor];
                if cursor == INF {
                    needed = INF;
                    break;
                }
            }
            if needed == 0 || needed == INF || edges_used + needed > budget || gain <= 0 {
                continue;
            }
            #[expect(clippy::cast_precision_loss, reason = "armies and depths are small")]
            let ratio = gain as f32 / needed as f32;
            if best_branch.is_none_or(|(best_r, _, _, _)| ratio > best_r) {
                best_branch = Some((ratio, tile, needed, gain));
            }
        }
        let Some((_, tile, needed, gain)) = best_branch else {
            break;
        };
        let mut cursor = tile;
        while !selected[cursor] {
            selected[cursor] = true;
            cursor = parent[cursor];
        }
        edges_used += needed;
        total_gain += gain;
    }

    let mut children = vec![0_usize; size];
    for tile in 0..size {
        if selected[tile] && tile != root && parent[tile] != INF {
            children[parent[tile]] += 1;
        }
    }

    let mut best_leaf: Option<(usize, i32, usize)> = None;
    for tile in 0..size {
        if selected[tile] && tile != root && children[tile] == 0 {
            let a = avail(tile);
            if a > 0 {
                let key = (depth[tile], a, tile);
                if best_leaf.is_none_or(|best| key > best) {
                    best_leaf = Some(key);
                }
            }
        }
    }
    let (_, _, leaf) = best_leaf?;
    let next = parent[leaf];
    if next == INF {
        return None;
    }
    let half = leaf == context.home && reserve > 1 && view.armies[leaf] >= 4;
    let attack = Attack {
        start: leaf,
        end: next,
        half,
    };
    if leaf == context.home && leaves_home_lethal(view, context, attack) {
        return None;
    }
    Some((attack, total_gain))
}

#[expect(
    clippy::cast_precision_loss,
    reason = "armies and turn counts fit cleanly in f32"
)]
fn add_front_gather_candidate(
    view: &View,
    context: &Context,
    log_probs: &HashMap<Option<MoveKey>, f32>,
    ranked: &mut Vec<BeamNode>,
) {
    let size = view.grid.size();
    let reserve = home_soft_reserve(view, context);
    let max_stack = (0..size)
        .filter(|&t| view.terrain[t] == context.me)
        .map(|t| {
            let keep = if t == context.home { reserve } else { 1 };
            (view.armies[t] - keep).max(0)
        })
        .max()
        .unwrap_or(0);

    let rally = (0..size)
        .filter(|&tile| view.terrain[tile] == context.me)
        .max_by(|&a, &b| {
            let score = |tile: usize| {
                let front = if view
                    .grid
                    .neighbors(tile)
                    .any(|n| view.terrain[n] == context.enemy)
                {
                    0.50
                } else {
                    0.0
                };
                let army = (view.armies[tile] - 1).clamp(0, 60) as f32 * 0.015;
                context.goal_pot[tile] * 2.8 + front + army
            };
            score(a).total_cmp(&score(b))
        });
    let Some(root) = rally else {
        return;
    };

    let rem = 50 - (view.turn % 50);
    let budget = usize::try_from(rem.saturating_sub(8))
        .unwrap_or(10)
        .clamp(6, 14);
    let Some((attack, total_gain)) = bounded_gather_tree(view, context, root, budget) else {
        return;
    };

    // Value concentration higher when our army is currently scattered across many small tiles.
    let concentration = max_stack as f32 / context.my_army.max(1) as f32;
    let scatter_bonus = if concentration < 0.35 && rem > 12 {
        6.5 * (0.35 - concentration) / 0.35
    } else {
        0.0
    };
    let lp = log_probs
        .get(&Some(attack_key(attack)))
        .copied()
        .unwrap_or(-6.0);
    let progress = (context.goal_pot[attack.end] - context.goal_pot[attack.start]).max(0.0);
    let score = 1.2 * lp
        + 1.35 * (total_gain as f32).sqrt()
        + scatter_bonus
        + 8.0 * progress
        + 2.5 * context.goal_pot[root];
    upsert_candidate(
        ranked,
        make_synthetic_node(view, context, attack, lp, total_gain, score),
    );
}

/// Evaluates gathering toward the best economically safe neutral city when reachable in <= 10 turns.
#[expect(
    clippy::cast_precision_loss,
    reason = "armies and costs fit cleanly in f32"
)]
fn add_city_gather_candidate(
    view: &View,
    observer: &Observer,
    context: &Context,
    log_probs: &HashMap<Option<MoveKey>, f32>,
    ranked: &mut Vec<BeamNode>,
) {
    if view.turn < 65 || context.nearest_enemy_home_dist <= 6 {
        return;
    }
    let mut best_city: Option<(f32, usize, usize, i32)> = None;
    for &city in &view.cities {
        if matches!(view.terrain[city], Terrain::Player(_)) {
            continue;
        }
        let cost = view.armies[city];
        if cost > 52 {
            continue;
        }
        let remain = context.my_army - cost;
        if remain * 100 < context.opp_army * 58 {
            continue;
        }
        let anchor = view
            .grid
            .neighbors(city)
            .filter(|&n| view.terrain[n] == context.me)
            .max_by_key(|&n| view.armies[n]);
        let Some(anchor) = anchor else {
            continue;
        };
        let d_home = context.home_dist[city];
        if d_home > 9 {
            continue;
        }
        let roi = 55.0 - cost as f32 - d_home as f32 * 2.5;
        if best_city.is_none_or(|(best, _, _, _)| roi > best) {
            best_city = Some((roi, city, anchor, cost));
        }
    }

    let Some((_, city, anchor, cost)) = best_city else {
        return;
    };
    let (my_cities, opp_cities) = count_cities(view, observer, context.me, context.enemy);
    let city_need = if my_cities < opp_cities {
        4.5
    } else if context.my_army > context.opp_army + 15 {
        3.0
    } else if my_cities < 2 && view.turn >= 100 {
        2.5
    } else {
        0.0
    };
    if city_need <= 0.0 {
        return;
    }

    let Some((attack, total_gain)) = bounded_gather_tree(view, context, anchor, 10) else {
        return;
    };
    if total_gain <= cost + 2 {
        return;
    }
    let lp = log_probs
        .get(&Some(attack_key(attack)))
        .copied()
        .unwrap_or(-6.0);
    let score = 1.2 * lp
        + 10.5
        + city_need
        + 0.4 * ((total_gain - cost) as f32).sqrt()
        + 2.0 * context.goal_pot[city];
    upsert_candidate(
        ranked,
        make_synthetic_node(view, context, attack, lp, total_gain, score),
    );
}

/// Offers an inward reinforcement gather toward our general when an opponent is close in memory
/// and our home garrison is below a safe threshold.
#[expect(clippy::cast_precision_loss, reason = "armies fit cleanly in f32")]
fn add_home_defense_gather_candidate(
    view: &View,
    context: &Context,
    log_probs: &HashMap<Option<MoveKey>, f32>,
    ranked: &mut Vec<BeamNode>,
) {
    if context.nearest_enemy_home_dist > 6 {
        return;
    }
    let desired = (context.opp_army / 3).clamp(12, 55);
    if view.armies[context.home] >= desired {
        return;
    }
    let Some((attack, total_gain)) = bounded_gather_tree(view, context, context.home, 6) else {
        return;
    };
    let lp = log_probs
        .get(&Some(attack_key(attack)))
        .copied()
        .unwrap_or(-6.0);
    let deficit = (desired - view.armies[context.home]) as f32;
    let urgency = (deficit / desired.max(1) as f32).clamp(0.0, 1.0);
    let score = 1.2 * lp + 9.0 + 10.0 * urgency + 0.5 * (total_gain as f32).sqrt();
    upsert_candidate(
        ranked,
        make_synthetic_node(view, context, attack, lp, total_gain, score),
    );
}

fn make_synthetic_node(
    view: &View,
    context: &Context,
    attack: Attack,
    first_log_p: f32,
    gathered_army: i32,
    score: f32,
) -> BeamNode {
    let moving = if attack.half {
        view.armies[attack.start] / 2
    } else {
        view.armies[attack.start] - 1
    };
    let mut visited = [0_u16; DEPTH + 1];
    visited[0] = u16::try_from(attack.start).unwrap_or(0);
    visited[1] = u16::try_from(attack.end).unwrap_or(0);
    BeamNode {
        first_move: attack,
        tile: attack.end,
        army: moving + view.armies[attack.end],
        visited,
        len: 2,
        first_log_p,
        killed_general: false,
        saved_home: false,
        home_unsafe: false,
        enemy_cities: 0,
        neutral_cities: 0,
        enemy_tiles: 0,
        empty_tiles: 0,
        fog_enemy_exp: 0.0,
        fog_reveal: 0.0,
        enemy_army_wiped: 0,
        net_army_spent: 0,
        gathered_army,
        exposure_penalty: 0.0,
        start_goal_pot: context.goal_pot[attack.start],
        max_goal_pot: context.goal_pot[attack.end],
        backtrack: false,
        score,
    }
}

fn count_cities(view: &View, observer: &Observer, me: Terrain, enemy: Terrain) -> (usize, usize) {
    let mut mine = 0;
    let mut theirs = 0;
    for &city in &view.cities {
        let terrain = if matches!(view.terrain[city], Terrain::Fog | Terrain::FogObstacle) {
            observer.remembered_terrain(city)
        } else {
            view.terrain[city]
        };
        if terrain == me {
            mine += 1;
        } else if terrain == enemy {
            theirs += 1;
        }
    }
    (mine, theirs)
}

fn home_soft_reserve(view: &View, context: &Context) -> i32 {
    if view.turn < 60 {
        return 1;
    }
    if context.nearest_enemy_home_dist <= 5 {
        (context.opp_army / 3).clamp(10, 44)
    } else if context.nearest_enemy_home_dist <= 9 {
        (context.opp_army / 5).clamp(6, 26)
    } else {
        (context.opp_army / 14).clamp(1, 8)
    }
}

fn beam_search(
    view: &View,
    observer: &Observer,
    context: &Context,
    log_probs: &HashMap<Option<MoveKey>, f32>,
) -> Vec<BeamNode> {
    let size = view.grid.size();
    let mut current: Vec<BeamNode> = Vec::new();
    let mut best_for_first: HashMap<MoveKey, BeamNode> = HashMap::new();

    for start in 0..size {
        if view.terrain[start] != context.me || view.armies[start] < 2 {
            continue;
        }
        let army = view.armies[start];
        let try_half = army >= 6 || (start == context.home && army >= 4);
        for end in view.grid.neighbors(start) {
            if matches!(view.terrain[end], Terrain::Mountain | Terrain::FogObstacle) {
                continue;
            }
            let halves: &[bool] = if try_half { &[false, true] } else { &[false] };
            for &half in halves {
                let first_move = Attack { start, end, half };
                let moving = if half { army / 2 } else { army - 1 };
                if moving < 1 {
                    continue;
                }
                let home_unsafe =
                    start == context.home && leaves_home_lethal(view, context, first_move);
                let first_log_p = log_probs
                    .get(&Some(attack_key(first_move)))
                    .copied()
                    .unwrap_or(-6.0);
                let backtrack = context
                    .last_move
                    .is_some_and(|last| last.end == start && last.start == end);
                let mut visited = [0_u16; DEPTH + 1];
                visited[0] = u16::try_from(start).unwrap_or(0);
                let seed = BeamNode {
                    first_move,
                    tile: start,
                    army: moving + 1,
                    visited,
                    len: 1,
                    first_log_p,
                    killed_general: false,
                    saved_home: false,
                    home_unsafe,
                    enemy_cities: 0,
                    neutral_cities: 0,
                    enemy_tiles: 0,
                    empty_tiles: 0,
                    fog_enemy_exp: 0.0,
                    fog_reveal: 0.0,
                    enemy_army_wiped: 0,
                    net_army_spent: 0,
                    gathered_army: 0,
                    exposure_penalty: 0.0,
                    start_goal_pot: context.goal_pot[start],
                    max_goal_pot: context.goal_pot[start],
                    backtrack,
                    score: f32::NEG_INFINITY,
                };
                if let Some(next_node) = step_node(view, observer, context, seed, end, moving) {
                    record_best(&mut best_for_first, next_node);
                    current.push(next_node);
                }
            }
        }
    }

    prune_layer(&mut current, BEAM_WIDTH);

    for _depth in 1..DEPTH {
        if current.is_empty() {
            break;
        }
        let mut next_layer: Vec<BeamNode> = Vec::with_capacity(current.len() * 3);
        for node in &current {
            if node.killed_general || node.army <= 1 || usize::from(node.len) > DEPTH {
                continue;
            }
            let moving = node.army - 1;
            for next in view.grid.neighbors(node.tile) {
                if node.contains(next)
                    || matches!(view.terrain[next], Terrain::Mountain | Terrain::FogObstacle)
                {
                    continue;
                }
                if let Some(child) = step_node(view, observer, context, *node, next, moving) {
                    record_best(&mut best_for_first, child);
                    next_layer.push(child);
                }
            }
        }
        prune_layer(&mut next_layer, BEAM_WIDTH);
        current = next_layer;
    }

    best_for_first.into_values().collect()
}

fn record_best(map: &mut HashMap<MoveKey, BeamNode>, node: BeamNode) {
    map.entry(attack_key(node.first_move))
        .and_modify(|existing| {
            if node.score > existing.score {
                *existing = node;
            }
        })
        .or_insert(node);
}

fn prune_layer(layer: &mut Vec<BeamNode>, width: usize) {
    layer.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<BeamNode> = Vec::with_capacity(width);
    let mut per_tile: HashMap<usize, usize> = HashMap::new();
    let mut per_first: HashMap<MoveKey, usize> = HashMap::new();
    for node in layer.drain(..) {
        let tile_count = per_tile.entry(node.tile).or_insert(0);
        let first_count = per_first.entry(attack_key(node.first_move)).or_insert(0);
        if *tile_count >= 2 || *first_count >= 4 {
            continue;
        }
        *tile_count += 1;
        *first_count += 1;
        kept.push(node);
        if kept.len() >= width {
            break;
        }
    }
    *layer = kept;
}

#[expect(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "army counts fit cleanly in f32; handles every terrain transition in one pass"
)]
fn step_node(
    view: &View,
    observer: &Observer,
    context: &Context,
    mut node: BeamNode,
    next: usize,
    moving: i32,
) -> Option<BeamNode> {
    let step_idx = node.depth() + 1;
    let terrain = view.terrain[next];

    if Some(next) == context.enemy_home {
        let def = view.armies[next] + growth(view.turn, step_idx);
        if moving <= def {
            return None;
        }
        node.killed_general = true;
        node.army = moving - def;
        node.enemy_army_wiped += def;
        node.net_army_spent += def + 1;
    } else if terrain == context.me {
        let bonus = (view.armies[next] - 1).max(0);
        node.army = moving + view.armies[next];
        node.gathered_army += bonus;
        if let Some(threat) = context.threat
            && (next == context.home || context.threat_path[next])
            && step_idx <= threat.dist
            && moving >= threat.surplus
        {
            node.saved_home = true;
        }
    } else if terrain == context.enemy {
        let extra = if context.is_city[next] {
            growth(view.turn, step_idx)
        } else {
            0
        };
        let def = view.armies[next] + extra;
        if moving > def {
            node.army = moving - def;
            node.enemy_tiles += 1;
            if context.is_city[next] {
                node.enemy_cities += 1;
            }
            node.enemy_army_wiped += def;
            node.net_army_spent += def + 1;
            if let Some(threat) = context.threat
                && next == threat.tile
                && step_idx <= threat.dist
            {
                node.saved_home = true;
            }
        } else if let Some(threat) = context.threat
            && next == threat.tile
            && step_idx <= threat.dist
            && moving >= threat.surplus
        {
            node.army = 0;
            node.enemy_army_wiped += moving;
            node.net_army_spent += moving;
            node.saved_home = true;
        } else {
            return None;
        }
    } else if terrain == Terrain::Empty {
        let def = view.armies[next];
        if moving <= def {
            return None;
        }
        node.army = moving - def;
        if context.is_city[next] {
            node.neutral_cities += 1;
        } else {
            node.empty_tiles += 1;
        }
        node.net_army_spent += def + 1;
    } else {
        let est_def = if observer.remembered_terrain(next) == context.enemy {
            observer.remembered_army(next).max(1)
        } else if context.p_enemy[next] > 0.35 {
            2
        } else {
            0
        };
        if moving <= est_def {
            return None;
        }
        node.army = moving - est_def;
        node.fog_enemy_exp += context.p_enemy[next];
        if context.p_enemy[next] < 0.5 {
            node.empty_tiles += 1;
        }
        node.net_army_spent += est_def + 1;
        let reveal: f32 = view
            .grid
            .surroundings(next)
            .filter(|&tile| !observer.is_seen(tile))
            .map(|tile| 0.15 + 6.0 * context.p_gen[tile])
            .sum();
        node.fog_reveal += reveal.min(2.5);
    }

    // 1-ply visible adversary safety: penalize stepping right next to a larger visible enemy stack.
    if step_idx == 1 && !node.killed_general && !node.saved_home && node.army >= 4 {
        let bigger_adj = view
            .grid
            .neighbors(next)
            .filter(|&n| view.terrain[n] == context.enemy && view.armies[n] - 1 > node.army)
            .map(|n| view.armies[n] - 1)
            .max();
        if let Some(threat_army) = bigger_adj {
            node.exposure_penalty += 2.5 + 0.18 * (node.army.min(threat_army) as f32);
        }
    }

    node.tile = next;
    node.visited[usize::from(node.len)] = u16::try_from(next).unwrap_or(0);
    node.len += 1;
    node.max_goal_pot = node.max_goal_pot.max(context.goal_pot[next]);
    node.score = score_node(&node, context);
    Some(node)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "counts and armies are small enough for f32"
)]
fn score_node(node: &BeamNode, context: &Context) -> f32 {
    let depth = node.depth() as f32;
    if node.killed_general {
        return 1000.0 - 2.0 * depth;
    }

    let mut score = 0.0;
    if node.saved_home && context.threat.is_some() {
        score += 400.0 - 2.0 * depth;
        if context
            .threat
            .is_some_and(|threat| node.tile == threat.tile)
        {
            score += 30.0;
        }
    }
    if node.home_unsafe && !node.saved_home {
        score -= 350.0;
    }

    if node.first_move.start == context.home
        && !node.first_move.half
        && !node.saved_home
        && context.nearest_enemy_home_dist <= 7
    {
        score -= 8.0;
    }

    // Learned neural policy prior + learned hidden-general A* potential.
    score += 1.2 * node.first_log_p;
    score += 14.0 * (node.max_goal_pot - node.start_goal_pot);
    score += 3.5 * context.goal_pot[node.tile];

    // Economic and combat value along the simulated path.
    score += 30.0 * f32::from(node.enemy_cities);
    if node.neutral_cities > 0 {
        let remain_after = (context.my_army - node.net_army_spent).max(0);
        let safe_ratio = remain_after as f32 / context.opp_army.max(1) as f32;
        let city_worth = if safe_ratio >= 0.58 && context.nearest_enemy_home_dist > 6 {
            22.0
        } else {
            -8.0
        };
        score += city_worth * f32::from(node.neutral_cities);
    }
    score += 4.5 * f32::from(node.enemy_tiles) + 2.4 * node.fog_enemy_exp;
    score += 0.28 * node.enemy_army_wiped as f32;
    let land_urgency = if context.my_land + 3 < context.opp_land {
        1.25
    } else {
        1.0
    };
    score += context.empty_value * land_urgency * f32::from(node.empty_tiles);
    score += 0.70 * (node.gathered_army as f32).sqrt();
    score += 1.4 * node.fog_reveal;
    score -= node.exposure_penalty;

    score -= 0.35 * depth;
    if node.backtrack {
        score -= 1.8;
    }
    score
}

/// Simulates up to `VALUE_ROLLOUT_STEPS` of a candidate plan on a legal belief view
/// (including worst-case adjacent visible enemy counter-attack on turn 1) and queries the
/// network's learned win-probability head `V(s')`.
fn simulate_plan_value(
    view: &View,
    observer: &Observer,
    network: &Network,
    context: &Context,
    plan: &[Attack],
) -> f32 {
    let mut sim_view = view.clone();
    let mut sim_obs = observer.clone();

    if plan.is_empty() {
        apply_visible_enemy_reply(&mut sim_view, context, None);
        advance_visible_turn(&mut sim_view, context);
        sim_obs.moved(None);
        sim_obs.update(&sim_view);
    } else {
        for (step, &attack) in plan.iter().enumerate() {
            apply_legal_move(&mut sim_view, context, attack);
            if step == 0 {
                apply_visible_enemy_reply(&mut sim_view, context, Some(attack));
            }
            advance_visible_turn(&mut sim_view, context);
            sim_obs.moved(Some(attack));
            sim_obs.update(&sim_view);
        }
    }

    let mut inputs = vec![0.0; TOKENS * INPUTS];
    sim_obs.encode(&mut inputs);
    let outputs = network.forward(&inputs);
    let win_logit = Answer::new(&outputs).win();
    1.0 / (1.0 + (-win_logit).exp())
}

fn apply_legal_move(view: &mut View, context: &Context, attack: Attack) {
    if view.terrain[attack.start] != context.me || view.armies[attack.start] < 2 {
        return;
    }
    let moving = if attack.half {
        view.armies[attack.start] / 2
    } else {
        view.armies[attack.start] - 1
    };
    if moving < 1 {
        return;
    }
    view.armies[attack.start] -= moving;
    let end = attack.end;
    if view.terrain[end] == context.me {
        view.armies[end] += moving;
    } else {
        let def = view.armies[end];
        if moving > def {
            let was_enemy = view.terrain[end] == context.enemy;
            view.terrain[end] = context.me;
            view.armies[end] = moving - def;
            for score in &mut view.scores {
                if score.player == view.player {
                    score.army -= i64::from(def);
                    score.land += 1;
                } else if was_enemy {
                    score.army = (score.army - i64::from(def)).max(0);
                    score.land = score.land.saturating_sub(1);
                }
            }
        } else {
            view.armies[end] = def - moving;
            for score in &mut view.scores {
                if score.player == view.player || view.terrain[end] == context.enemy {
                    score.army = (score.army - i64::from(moving)).max(0);
                }
            }
        }
    }
}

fn apply_visible_enemy_reply(view: &mut View, context: &Context, candidate: Option<Attack>) {
    let targets: [Option<usize>; 2] = [Some(context.home), candidate.map(|attack| attack.end)];
    for target in targets.into_iter().flatten() {
        if view.terrain[target] != context.me {
            continue;
        }
        let killer = view
            .grid
            .neighbors(target)
            .filter(|&n| {
                view.terrain[n] == context.enemy && view.armies[n] - 1 > view.armies[target]
            })
            .max_by_key(|&n| view.armies[n]);
        if let Some(enemy_tile) = killer {
            let moving = view.armies[enemy_tile] - 1;
            let def = view.armies[target];
            view.armies[enemy_tile] = 1;
            view.terrain[target] = context.enemy;
            view.armies[target] = moving - def;
            for score in &mut view.scores {
                if score.player == view.player {
                    score.army = (score.army - i64::from(def)).max(0);
                    score.land = score.land.saturating_sub(1);
                } else {
                    score.army = (score.army - i64::from(def)).max(0);
                    score.land += 1;
                }
            }
            break;
        }
    }
}

fn advance_visible_turn(view: &mut View, context: &Context) {
    view.turn += 1;
    let recruit = view.turn.is_multiple_of(2);
    let farm = view.turn.is_multiple_of(50);
    if !recruit && !farm {
        return;
    }
    for tile in 0..view.grid.size() {
        let owned = matches!(view.terrain[tile], Terrain::Player(_));
        if !owned {
            continue;
        }
        let is_gen = view.generals.contains(&Some(tile));
        let mut add = 0;
        if recruit && (is_gen || context.is_city[tile]) {
            add += 1;
        }
        if farm {
            add += 1;
        }
        view.armies[tile] += add;
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "board sizes and turn numbers are small"
)]
fn build_context(
    view: &View,
    observer: &Observer,
    outputs: &[f32],
    thoughts: &Thoughts,
) -> Option<Context> {
    let me = Terrain::Player(u8::try_from(view.player).ok()?);
    let enemy = Terrain::Player(u8::from(view.player == 0));
    let home = view.generals.get(view.player).copied().flatten()?;
    let size = view.grid.size();

    let (mut my_army, mut opp_army, mut my_land, mut opp_land) = (1_i32, 1_i32, 1_i32, 1_i32);
    for score in &view.scores {
        let army = i32::try_from(score.army).unwrap_or(i32::MAX);
        let land = i32::try_from(score.land).unwrap_or(i32::MAX);
        if score.player == view.player {
            my_army = army;
            my_land = land;
        } else {
            opp_army = army;
            opp_land = land;
        }
    }

    let mut is_city: Vec<bool> = (0..size).map(|tile| observer.is_known_city(tile)).collect();
    for &city in &view.cities {
        is_city[city] = true;
    }

    let answer = Answer::new(outputs);
    let enemy_home = observer.enemy_home();
    let mut p_gen = vec![0.0_f32; size];
    if let Some(target) = enemy_home {
        p_gen[target] = 1.0;
    } else if thoughts.general.len() == size {
        p_gen.copy_from_slice(&thoughts.general);
    }

    let mut p_enemy = vec![0.0_f32; size];
    for tile in 0..size {
        if view.terrain[tile] == enemy {
            p_enemy[tile] = 1.0;
        } else if matches!(view.terrain[tile], Terrain::Fog | Terrain::FogObstacle) {
            let slot = observer.frame().slot(tile);
            let prob = 1.0 / (1.0 + (-answer.enemy_land(slot)).exp());
            p_enemy[tile] = if observer.remembered_terrain(tile) == enemy {
                prob.max(0.75)
            } else {
                prob
            };
        }
    }

    let goal_pot = build_goal_potential(view, observer, &is_city, &p_gen, enemy_home);
    let (home_dist, toward_home, home_path_cost) = build_home_map(view, observer, home, enemy);
    let nearest_enemy_home_dist = (0..size)
        .filter(|&tile| view.terrain[tile] == enemy || observer.remembered_terrain(tile) == enemy)
        .map(|tile| home_dist[tile])
        .min()
        .unwrap_or(INF);
    let threat = detect_threat(view, home, enemy, &home_dist, &home_path_cost);
    let mut threat_path = vec![false; size];
    if let Some(threat) = threat {
        let mut cursor = threat.tile;
        while cursor != home && cursor < size {
            threat_path[cursor] = true;
            cursor = toward_home[cursor];
        }
    }

    let phase = (view.turn % 50) as f32 / 50.0;
    let empty_value = 1.2 + 1.1 * phase;

    Some(Context {
        me,
        enemy,
        home,
        enemy_home,
        my_army,
        opp_army,
        my_land,
        opp_land,
        is_city,
        p_gen,
        p_enemy,
        goal_pot,
        home_dist,
        home_path_cost,
        nearest_enemy_home_dist,
        threat,
        threat_path,
        empty_value,
        last_move: observer.last_move(),
    })
}

#[expect(
    clippy::cast_precision_loss,
    reason = "board distances fit cleanly in f32"
)]
fn build_goal_potential(
    view: &View,
    observer: &Observer,
    is_city: &[bool],
    p_gen: &[f32],
    enemy_home: Option<usize>,
) -> Vec<f32> {
    let size = view.grid.size();
    let peaks: Vec<(usize, f32)> = if let Some(home) = enemy_home {
        vec![(home, 1.0)]
    } else {
        let mut ranked: Vec<(usize, f32)> = p_gen
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, prob)| prob > 0.005)
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(3);
        let sum: f32 = ranked.iter().map(|&(_, p)| p).sum();
        if sum > 0.0 {
            ranked
                .into_iter()
                .map(|(tile, p)| (tile, p / sum))
                .collect()
        } else {
            Vec::new()
        }
    };

    let mut potential = vec![0.0_f32; size];
    for (peak, weight) in peaks {
        let dist = bfs_walkable(view, observer, is_city, peak);
        for tile in 0..size {
            if dist[tile] < INF {
                potential[tile] += weight / (1.0 + dist[tile] as f32 / 5.0);
            }
        }
    }
    potential
}

fn bfs_walkable(view: &View, observer: &Observer, is_city: &[bool], start: usize) -> Vec<usize> {
    let size = view.grid.size();
    let mut dist = vec![INF; size];
    let mut queue = VecDeque::new();
    dist[start] = 0;
    queue.push_back(start);
    while let Some(tile) = queue.pop_front() {
        let next_d = dist[tile] + 1;
        for next in view.grid.neighbors(tile) {
            if dist[next] != INF {
                continue;
            }
            let terrain = view.terrain[next];
            if matches!(terrain, Terrain::Mountain | Terrain::FogObstacle) {
                continue;
            }
            let neutral_city = is_city[next]
                && !matches!(terrain, Terrain::Player(_))
                && !matches!(observer.remembered_terrain(next), Terrain::Player(_));
            if neutral_city {
                continue;
            }
            dist[next] = next_d;
            queue.push_back(next);
        }
    }
    dist
}

fn is_remembered_passable(view: &View, observer: &Observer, tile: usize) -> bool {
    let terrain = view.terrain[tile];
    if !matches!(
        terrain,
        Terrain::Mountain | Terrain::Fog | Terrain::FogObstacle
    ) {
        return true;
    }
    observer.is_seen(tile) && !matches!(observer.remembered_terrain(tile), Terrain::Mountain)
}

fn build_home_map(
    view: &View,
    observer: &Observer,
    home: usize,
    enemy: Terrain,
) -> (Vec<usize>, Vec<usize>, Vec<i32>) {
    let size = view.grid.size();
    let mut dist = vec![INF; size];
    let mut toward_home = vec![INF; size];
    let mut queue = VecDeque::new();
    dist[home] = 0;
    queue.push_back(home);
    while let Some(tile) = queue.pop_front() {
        let d = dist[tile];
        if d >= MAX_DEFEND_DIST {
            continue;
        }
        for next in view.grid.neighbors(tile) {
            if dist[next] != INF || !is_remembered_passable(view, observer, next) {
                continue;
            }
            dist[next] = d + 1;
            toward_home[next] = tile;
            queue.push_back(next);
        }
    }

    let mut path_cost = vec![i32::MAX; size];
    let mut heap: BinaryHeap<(Reverse<i32>, usize)> = BinaryHeap::new();
    path_cost[home] = 0;
    heap.push((Reverse(0), home));
    while let Some((Reverse(cost), tile)) = heap.pop() {
        if cost > path_cost[tile] || dist[tile] >= MAX_DEFEND_DIST {
            continue;
        }
        let step_cost = if tile == home || view.terrain[tile] == enemy {
            0
        } else {
            view.armies[tile] + 1
        };
        let next_cost = cost.saturating_add(step_cost);
        for next in view.grid.neighbors(tile) {
            if dist[next] > MAX_DEFEND_DIST || !is_remembered_passable(view, observer, next) {
                continue;
            }
            if next_cost < path_cost[next] {
                path_cost[next] = next_cost;
                heap.push((Reverse(next_cost), next));
            }
        }
    }
    (dist, toward_home, path_cost)
}

fn detect_threat(
    view: &View,
    home: usize,
    enemy: Terrain,
    home_dist: &[usize],
    home_path_cost: &[i32],
) -> Option<Threat> {
    let mut worst: Option<Threat> = None;
    for tile in 0..view.grid.size() {
        if view.terrain[tile] != enemy || home_dist[tile] > MAX_DEFEND_DIST || view.armies[tile] < 2
        {
            continue;
        }
        let d = home_dist[tile];
        let defense = view.armies[home] + growth(view.turn, d);
        let surplus = (view.armies[tile] - 1) - home_path_cost[tile] - defense;
        if surplus > 0 {
            let is_more_urgent = worst
                .is_none_or(|best| d < best.dist || (d == best.dist && surplus > best.surplus));
            if is_more_urgent {
                worst = Some(Threat {
                    tile,
                    dist: d,
                    surplus,
                });
            }
        }
    }
    worst
}

fn leaves_home_lethal(view: &View, context: &Context, attack: Attack) -> bool {
    if view.terrain[attack.end] == context.enemy && view.armies[attack.end] >= 2 {
        return false;
    }
    let remaining = if attack.half {
        view.armies[context.home] - view.armies[context.home] / 2
    } else {
        1
    };
    for tile in 0..view.grid.size() {
        if view.terrain[tile] != context.enemy
            || context.home_dist[tile] > MAX_DEFEND_DIST
            || view.armies[tile] < 2
        {
            continue;
        }
        let d = context.home_dist[tile];
        let defense = remaining + growth(view.turn, d);
        if (view.armies[tile] - 1) - context.home_path_cost[tile] > defense {
            return true;
        }
    }
    false
}

fn growth(turn: u32, steps: usize) -> i32 {
    let end = turn.saturating_add(u32::try_from(steps).unwrap_or(u32::MAX));
    let recruits = end / 2 - turn / 2;
    let farmed = end / 50 - turn / 50;
    i32::try_from(recruits + farmed).unwrap_or(i32::MAX)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use shuai_sim::prelude::{Bot, Game, Setup, random_map};

    use super::*;
    use crate::{Frame, OUTPUTS, Shape, Shuai};

    fn tiny_network(seed: u64) -> Arc<Network> {
        let shape = Shape {
            width: 16,
            layers: 1,
            heads: 2,
            hidden: 32,
        };
        Arc::new(Network::random(shape, &mut fastrand::Rng::with_seed(seed)))
    }

    #[test]
    fn hidden_fog_state_does_not_change_search_decisions() {
        let base = random_map(&[1, 2], 19);
        let mut mutated = base.clone();
        let view0 = Game::new(&base).unwrap().view(0, false);
        for city in &mut mutated.cities {
            if !view0.cities.contains(&city.tile) {
                city.army += 17;
            }
        }
        assert_ne!(base, mutated);

        let network = tiny_network(7);
        let play_12 = |setup: &Setup| {
            let mut game = Game::new(setup).unwrap();
            let mut bot = Shuai::search(Arc::clone(&network));
            let mut moves = Vec::new();
            for _ in 0..12 {
                let view = game.view(0, false);
                let chosen = bot.decide(&view);
                moves.push(chosen);
                if let Some(attack) = chosen {
                    game.push_attack(0, attack, i64::from(game.turn()));
                }
                game.tick();
            }
            moves
        };
        assert_eq!(play_12(&base), play_12(&mutated));
    }

    #[test]
    fn search_finds_forced_kill_even_when_raw_policy_prefers_pass() {
        let setup: Setup = "A . . . B\n. . . . .".parse().unwrap();
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..40 {
            game.tick();
        }
        game.push_attack(
            1,
            Attack {
                start: 4,
                end: 9,
                half: true,
            },
            1,
        );
        for (index, (start, end)) in [(0, 1), (1, 2), (2, 3)].into_iter().enumerate() {
            game.push_attack(
                0,
                Attack {
                    start,
                    end,
                    half: false,
                },
                i64::try_from(index + 1).unwrap(),
            );
            game.tick();
        }
        let view = game.view(0, false);
        let observer = Observer::new(&view, Frame::new(view.grid).unwrap()).unwrap();
        let network = tiny_network(3);
        let outputs = vec![0.0; TOKENS * OUTPUTS];
        let kill = Attack {
            start: 3,
            end: 4,
            half: false,
        };
        let thoughts = Thoughts {
            win: 0.5,
            general: vec![0.0; view.grid.size()],
            moves: vec![(None, 0.95), (Some(kill), 0.05)],
        };
        assert_eq!(
            choose(&view, &observer, &network, &outputs, &thoughts),
            Some(kill)
        );
    }

    #[test]
    fn learned_general_belief_steers_beam_search_direction() {
        let setup: Setup = ". . . . .\n. . . . .\n. . A . .\n. . . . .\n. . . . .\n. . . . B"
            .parse()
            .unwrap();
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..12 {
            game.tick();
        }
        let view = game.view(0, false);
        let observer = Observer::new(&view, Frame::new(view.grid).unwrap()).unwrap();
        let network = tiny_network(11);
        let outputs = vec![0.0; TOKENS * OUTPUTS];

        let up = Attack {
            start: 12,
            end: 7,
            half: false,
        };
        let down = Attack {
            start: 12,
            end: 17,
            half: false,
        };
        let mut gen_up = vec![0.0_f32; view.grid.size()];
        gen_up[2] = 1.0;
        let mut gen_down = vec![0.0_f32; view.grid.size()];
        gen_down[22] = 1.0;

        let thoughts_up = Thoughts {
            win: 0.5,
            general: gen_up,
            moves: vec![(Some(up), 0.5), (Some(down), 0.5)],
        };
        let thoughts_down = Thoughts {
            win: 0.5,
            general: gen_down,
            moves: vec![(Some(up), 0.5), (Some(down), 0.5)],
        };
        assert_eq!(
            choose(&view, &observer, &network, &outputs, &thoughts_up),
            Some(up)
        );
        assert_eq!(
            choose(&view, &observer, &network, &outputs, &thoughts_down),
            Some(down)
        );
    }
}
