//! Learned-belief and value-guided multi-step beam search over legal fog observations.
//!
//! Uses only what [`View`] and [`Observer`] legally know plus the [`Network`]'s learned
//! policy, hidden-general belief, hidden-enemy-land belief, win-value predictions, and
//! optional self-play-trained [`SearchWeights`].

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};

use shuai_sim::prelude::{Attack, Terrain, View};

use crate::{Answer, Evaluator, INPUTS, Network, OUTPUTS, Observer, TOKENS, Thoughts};

/// Number of trainable search heuristic parameters steering beam pruning and reranking.
pub const SEARCH_WEIGHTS: usize = 24;

/// Trainable heuristic weights that steer multi-step beam search before pruning and combine
/// multi-branch gather candidates with post-state neural value `V(s')`.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchWeights(pub [f32; SEARCH_WEIGHTS]);

impl Default for SearchWeights {
    fn default() -> Self {
        Self([
            1.8,  // 0: root policy log-prob (/3)
            14.0, // 1: goal_pot progress (learned general belief)
            3.5,  // 2: goal_pot at end tile
            28.0, // 3: captured enemy cities
            22.0, // 4: captured affordable neutral cities
            13.5, // 5: captured visible enemy tiles (/3)
            7.2,  // 6: expected fog enemy tiles (/3, learned enemy_land)
            7.0,  // 7: wiped enemy army (/25)
            4.5,  // 8: empty tiles early (/4)
            7.5,  // 9: empty tiles farm-tick urgency (/4)
            2.5,  // 10: empty tiles when behind in land (/4)
            3.0,  // 11: in-path army consolidation (sqrt/4)
            3.5,  // 12: stack strength ratio on offensive moves
            2.8,  // 13: fog reveal weighted by general belief (/2)
            -5.0, // 14: 1-ply visible enemy counter-capture exposure (/5)
            -4.2, // 15: path depth discount (/12)
            3.5,  // 16: active stack continuation momentum
            -2.0, // 17: immediate move reversal penalty
            -8.0, // 18: full-moving off home when enemy close
            6.0,  // 19: frontline gather tree army gain (sqrt/4)
            8.0,  // 20: frontline gather scatter urgency
            13.5, // 21: neutral city gather / approach drive
            14.0, // 22: home defense gather drive
            10.0, // 23: simulated post-state neural value delta V(s') - V(s)
        ])
    }
}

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
    rem_to_farm: u32,
    last_move: Option<Attack>,
    weights: SearchWeights,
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
    start_army: i32,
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
    continues_stack: bool,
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
#[must_use]
pub fn rank_candidates(
    view: &View,
    observer: &Observer,
    outputs: &[f32],
    thoughts: &Thoughts,
    weights: Option<&SearchWeights>,
) -> Vec<(Attack, f32)> {
    if view.generals.len() != 2 {
        return Vec::new();
    }
    let search_weights = weights.cloned().unwrap_or_default();
    let Some(context) = build_context(view, observer, outputs, thoughts, search_weights) else {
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
/// network's policy, general belief, enemy-land belief, and optional learned `SearchWeights`,
/// then reranking competitive candidates with multi-step simulated post-state neural value.
pub(super) fn choose(
    view: &View,
    observer: &Observer,
    network: &Network,
    evaluator: &dyn Evaluator,
    outputs: &[f32],
    thoughts: &Thoughts,
) -> Option<Attack> {
    if view.generals.len() != 2 {
        return thoughts.moves.first().and_then(|&(attack, _)| attack);
    }
    let search_weights = network.search_weights().cloned().unwrap_or_default();
    let Some(context) = build_context(view, observer, outputs, thoughts, search_weights) else {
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

    if best_by_first[0].killed_general || (best_by_first[0].saved_home && context.threat.is_some())
    {
        return Some(best_by_first[0].first_move);
    }

    let value_weight = context.weights.0[23];
    if value_weight.abs() < 0.25 {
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
                context.weights.0[0] * (pass_lp / 3.0)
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

    let mut batch_inputs = Vec::with_capacity(shortlist.len() * TOKENS * INPUTS);
    for (_, plan, _) in &shortlist {
        simulate_plan_inputs(view, observer, &context, plan, &mut batch_inputs);
    }
    let batch_outputs = evaluator.forward_batch(&batch_inputs, shortlist.len());

    let mut chosen = shortlist[0].0;
    let mut best_total = f32::NEG_INFINITY;
    for ((candidate, _, beam_score), post_outputs) in shortlist
        .iter()
        .zip(batch_outputs.as_chunks::<{ TOKENS * OUTPUTS }>().0)
    {
        let win_logit = Answer::new(post_outputs).win();
        let post_win = 1.0 / (1.0 + (-win_logit).exp());
        let delta_v = post_win - thoughts.win;
        let lp = log_probs
            .get(&option_key(*candidate))
            .copied()
            .unwrap_or(-6.0);
        let total = (*beam_score - top_beam_score) + value_weight * delta_v + 0.35 * lp;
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
    // Sampling by index requires a stable order even when the hash seed changes.
    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| attack_key(a.first_move).cmp(&attack_key(b.first_move)))
    });
    ranked
}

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
    let w = &context.weights.0;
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
                let keep_rally = if context.last_move.is_some_and(|last| last.end == tile) {
                    0.35
                } else {
                    0.0
                };
                context.goal_pot[tile] * 2.8 + front + army + keep_rally
            };
            score(a).total_cmp(&score(b))
        });
    let Some(root) = rally else {
        return;
    };

    let budget = usize::try_from(context.rem_to_farm.saturating_sub(8))
        .unwrap_or(10)
        .clamp(6, 14);
    let Some((attack, total_gain)) = bounded_gather_tree(view, context, root, budget) else {
        return;
    };

    let concentration = max_stack as f32 / context.my_army.max(1) as f32;
    let scatter = if context.rem_to_farm > 12 {
        (0.40 - concentration).max(0.0) / 0.40
    } else {
        0.0
    };
    let lp = log_probs
        .get(&Some(attack_key(attack)))
        .copied()
        .unwrap_or(-6.0);
    let progress = (context.goal_pot[attack.end] - context.goal_pot[attack.start]).max(0.0);
    let score = w[0] * (lp / 3.0)
        + w[19] * ((total_gain as f32).sqrt() / 4.0)
        + w[20] * scatter
        + w[1] * 0.5 * progress
        + w[2] * context.goal_pot[root];
    upsert_candidate(
        ranked,
        make_synthetic_node(view, context, attack, lp, total_gain, score),
    );
}

#[expect(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "armies and costs fit cleanly in f32; evaluates adjacent gather and approach together"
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
    let w = &context.weights.0;
    let mut best_city: Option<(f32, usize, Option<usize>, i32)> = None;
    for &city in &view.cities {
        if matches!(view.terrain[city], Terrain::Player(_)) {
            continue;
        }
        let cost = view.armies[city];
        if cost > 52 {
            continue;
        }
        let remain = context.my_army - cost;
        if remain * 100 < context.opp_army * 56 {
            continue;
        }
        let d_home = context.home_dist[city];
        if d_home > 9 {
            continue;
        }
        let anchor = view
            .grid
            .neighbors(city)
            .filter(|&n| view.terrain[n] == context.me)
            .max_by_key(|&n| view.armies[n]);
        let roi =
            55.0 - cost as f32 - d_home as f32 * 2.5 + if anchor.is_some() { 6.0 } else { 0.0 };
        if best_city.is_none_or(|(best, _, _, _)| roi > best) {
            best_city = Some((roi, city, anchor, cost));
        }
    }

    let Some((_, city, anchor, cost)) = best_city else {
        return;
    };
    let (my_cities, opp_cities) = count_cities(view, observer, context.me, context.enemy);
    let urgency = if my_cities < opp_cities {
        1.25
    } else if context.my_army > context.opp_army + 15 {
        1.05
    } else if my_cities < 3 && view.turn >= 100 {
        0.95
    } else {
        return;
    };

    if let Some(anchor) = anchor {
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
        let score = w[0] * (lp / 3.0) + w[21] * urgency + 0.3 * ((total_gain - cost) as f32).sqrt();
        upsert_candidate(
            ranked,
            make_synthetic_node(view, context, attack, lp, total_gain, score),
        );
    } else {
        // Approach an unadjacent affordable city if a stack within 6 steps can capture it.
        let dist_city = bfs_walkable(view, observer, &context.is_city, city);
        let reserve = home_soft_reserve(view, context);
        let stack = (0..view.grid.size())
            .filter(|&t| {
                let keep = if t == context.home { reserve } else { 1 };
                view.terrain[t] == context.me
                    && view.armies[t] - keep > cost + 2
                    && dist_city[t] <= 6
            })
            .min_by_key(|&t| dist_city[t]);
        let Some(stack) = stack else {
            return;
        };
        let next = view
            .grid
            .neighbors(stack)
            .filter(|&n| {
                !matches!(view.terrain[n], Terrain::Mountain | Terrain::FogObstacle)
                    && dist_city[n] < dist_city[stack]
            })
            .min_by_key(|&n| dist_city[n]);
        let Some(next) = next else {
            return;
        };
        let attack = Attack {
            start: stack,
            end: next,
            half: false,
        };
        if stack == context.home && leaves_home_lethal(view, context, attack) {
            return;
        }
        let lp = log_probs
            .get(&Some(attack_key(attack)))
            .copied()
            .unwrap_or(-6.0);
        let score = w[0] * (lp / 3.0) + w[21] * urgency * 0.9;
        upsert_candidate(
            ranked,
            make_synthetic_node(view, context, attack, lp, view.armies[stack], score),
        );
    }
}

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
    let w = &context.weights.0;
    let lp = log_probs
        .get(&Some(attack_key(attack)))
        .copied()
        .unwrap_or(-6.0);
    let deficit = (desired - view.armies[context.home]) as f32;
    let urgency = (deficit / desired.max(1) as f32).clamp(0.2, 1.2);
    let score = w[0] * (lp / 3.0) + w[22] * urgency + 0.4 * (total_gain as f32).sqrt();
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
        start_army: moving,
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
        continues_stack: false,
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
                let continues_stack = !backtrack
                    && moving >= 6
                    && context.last_move.is_some_and(|last| last.end == start);
                let mut visited = [0_u16; DEPTH + 1];
                visited[0] = u16::try_from(start).unwrap_or(0);
                let seed = BeamNode {
                    first_move,
                    tile: start,
                    army: moving + 1,
                    start_army: moving,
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
                    continues_stack,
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

    let w = &context.weights.0;
    let home_drain = f32::from(u8::from(
        node.first_move.start == context.home
            && !node.first_move.half
            && !node.saved_home
            && context.nearest_enemy_home_dist <= 7,
    ));
    let neutral_city_term = if node.neutral_cities > 0 {
        let remain_after = (context.my_army - node.net_army_spent).max(0);
        let safe_ratio = remain_after as f32 / context.opp_army.max(1) as f32;
        if safe_ratio >= 0.56 && context.nearest_enemy_home_dist > 6 {
            f32::from(node.neutral_cities)
        } else {
            -0.5 * f32::from(node.neutral_cities)
        }
    } else {
        0.0
    };
    let empty = f32::from(node.empty_tiles) / 4.0;
    let empty_early = if context.rem_to_farm > 16 { empty } else { 0.0 };
    let farm_urgency = 1.0 - (context.rem_to_farm as f32 / 50.0);
    let empty_late = empty * farm_urgency;
    let empty_behind = if context.my_land + 3 < context.opp_land {
        empty
    } else {
        0.0
    };
    let offensive = node.enemy_tiles > 0 || node.max_goal_pot > node.start_goal_pot;
    let stack_ratio = if offensive {
        (node.start_army as f32 / context.opp_army.max(10) as f32).min(2.0)
    } else {
        0.0
    };

    let path_gain = w[1] * (node.max_goal_pot - node.start_goal_pot)
        + w[2] * context.goal_pot[node.tile]
        + w[3] * f32::from(node.enemy_cities)
        + w[4] * neutral_city_term
        + w[5] * (f32::from(node.enemy_tiles) / 3.0)
        + w[6] * (node.fog_enemy_exp / 3.0)
        + w[7] * (node.enemy_army_wiped as f32 / 25.0)
        + w[8] * empty_early
        + w[9] * empty_late
        + w[10] * empty_behind
        + w[11] * ((node.gathered_army as f32).sqrt() / 4.0)
        + w[12] * stack_ratio
        + w[13] * (node.fog_reveal / 2.0);
    // Rate-normalize cumulative multi-step gains so long low-value empty-tile snakes do not
    // drown out sharper raids, city captures, or multi-branch army consolidation.
    let horizon_scale = 1.0 + 0.16 * (depth - 1.0).max(0.0);
    score += path_gain / horizon_scale;
    score += w[0] * (node.first_log_p / 3.0);
    score += w[14] * (node.exposure_penalty / 5.0);
    score += w[15] * (depth / 12.0);
    score += w[16] * f32::from(u8::from(node.continues_stack));
    score += w[17] * f32::from(u8::from(node.backtrack));
    score += w[18] * home_drain;
    score
}

fn simulate_plan_inputs(
    view: &View,
    observer: &Observer,
    context: &Context,
    plan: &[Attack],
    target: &mut Vec<f32>,
) {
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

    let start = target.len();
    target.resize(start + TOKENS * INPUTS, 0.0);
    sim_obs.encode(&mut target[start..]);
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

fn build_context(
    view: &View,
    observer: &Observer,
    outputs: &[f32],
    thoughts: &Thoughts,
    weights: SearchWeights,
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

    let rem_to_farm = 50 - (view.turn % 50);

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
        rem_to_farm,
        last_move: observer.last_move(),
        weights,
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
    fn tied_scores_follow_board_order_before_sampling() {
        let setup: Setup = ". . . . .\n. A . . B\n. . . . .".parse().unwrap();
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..8 {
            game.tick();
        }
        let view = game.view(0, false);
        let observer = Observer::new(&view, Frame::new(view.grid).unwrap()).unwrap();
        let thoughts = Thoughts {
            win: 0.5,
            general: vec![0.0; view.grid.size()],
            moves: vec![],
        };
        let outputs = vec![0.0; TOKENS * OUTPUTS];
        let weights = SearchWeights([0.0; SEARCH_WEIGHTS]);
        let ranked = rank_candidates(&view, &observer, &outputs, &thoughts, Some(&weights));
        let ties: Vec<_> = ranked
            .windows(2)
            .filter(|p| p[0].1.total_cmp(&p[1].1).is_eq())
            .collect();
        assert_ne!(ties.len(), 0);
        for pair in ties {
            assert!(attack_key(pair[0].0) < attack_key(pair[1].0));
        }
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
            choose(
                &view,
                &observer,
                &network,
                network.as_ref(),
                &outputs,
                &thoughts
            ),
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
            choose(
                &view,
                &observer,
                &network,
                network.as_ref(),
                &outputs,
                &thoughts_up
            ),
            Some(up)
        );
        assert_eq!(
            choose(
                &view,
                &observer,
                &network,
                network.as_ref(),
                &outputs,
                &thoughts_down
            ),
            Some(down)
        );
    }

    #[test]
    fn search_weights_steer_beam_ranking_before_pruning() {
        let setup: Setup = ". . . . .\n. . . . .\n. . A . .\n. . . . .\n. . . . .\n. . . . B"
            .parse()
            .unwrap();
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..12 {
            game.tick();
        }
        let view = game.view(0, false);
        let observer = Observer::new(&view, Frame::new(view.grid).unwrap()).unwrap();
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
        let thoughts = Thoughts {
            win: 0.5,
            general: gen_up,
            moves: vec![(Some(down), 0.90), (Some(up), 0.10)],
        };

        let mut belief_heavy = SearchWeights::default();
        belief_heavy.0[0] = 0.2;
        belief_heavy.0[1] = 25.0;
        let mut policy_heavy = SearchWeights::default();
        policy_heavy.0[0] = 30.0;
        policy_heavy.0[1] = 0.0;
        policy_heavy.0[2] = 0.0;

        let r_belief = rank_candidates(&view, &observer, &outputs, &thoughts, Some(&belief_heavy));
        let r_policy = rank_candidates(&view, &observer, &outputs, &thoughts, Some(&policy_heavy));
        assert_eq!(r_belief[0].0, up);
        assert_eq!(r_policy[0].0, down);
    }
}
