//! NN-guided tunable tree search (batched PUCT) and belief-state rollout simulator.
//!
//! Uses only legal observations from [`View`] and [`Observer`] plus the [`Network`]'s learned
//! policy, value, hidden-general belief, hidden-enemy-land belief, and patch enemy-army belief.
//! Keeps zero I/O or clocks inside `shuai-net` so WebAssembly and native builds share one core.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

use fastrand::Rng;
use shuai_sim::prelude::{Attack, Terrain, View};

use crate::{Answer, CELLS, Evaluator, INPUTS, Network, OUTPUTS, Observer, Thoughts};

/// Number of trainable structural proposer weights.
pub const SEARCH_WEIGHTS: usize = 24;

/// Trainable weights steering the fast root structural proposer (beam raids and gather trees).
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
            10.0, // 23: legacy value delta weight (retained for checkpoint compatibility)
        ])
    }
}

/// Tunable compute and exploration settings for NN-guided PUCT tree search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchConfig {
    /// Number of leaf expansions evaluated by the neural network (`0` = root policy only).
    pub simulations: usize,
    /// Number of leaves packed into each `Evaluator::forward_grid_batch` call.
    pub batch_size: usize,
    /// PUCT exploration constant `c_puct`.
    pub c_puct: f32,
    /// Maximum candidate moves kept at the root node.
    pub root_width: usize,
    /// Maximum candidate moves expanded at interior tree nodes.
    pub child_width: usize,
    /// Weight in `[0.0, 1.0]` on legal static board evaluation blended with `V_nn(s')`.
    pub static_eval_weight: f32,
    /// Number of symmetry/shift views averaged at the root evaluation (`1` = single canonical view).
    pub views: usize,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            simulations: 64,
            batch_size: 8,
            c_puct: 1.35,
            root_width: 10,
            child_width: 5,
            static_eval_weight: 0.25,
            views: 1,
        }
    }
}

/// One candidate move and simulated post-state prepared for batched self-play evaluation.
#[derive(Debug, Clone)]
pub struct SelfPlayCandidate {
    /// The root move (`None` for pass).
    pub attack: Option<Attack>,
    /// Encoded action index in the root frame.
    pub action_code: usize,
    /// Root policy logit from the network.
    pub root_logit: f32,
    /// Exact terminal outcome if decided during rollout (`Some(1.0)` win, `Some(0.0)` loss).
    pub terminal: Option<f32>,
    /// Legal static board evaluation in `(0.0, 1.0)` at the rollout leaf.
    pub static_eval: f32,
    /// Simulated post-rollout observer ready to be encoded for batched NN evaluation.
    pub post_observer: Observer,
}

const DEPTH: usize = 12;
const BEAM_WIDTH: usize = 36;
const MAX_DEFEND_DIST: usize = 8;
const MACRO_HORIZON: usize = 8;
const VIRTUAL_LOSS: f32 = 0.25;
const FPU_REDUCTION: f32 = 0.05;
const INF: usize = usize::MAX / 4;

type MoveKey = (usize, usize, bool);

fn attack_key(attack: Attack) -> MoveKey {
    (attack.start, attack.end, attack.half)
}

fn option_attack_key(attack: Option<Attack>) -> (u8, usize, usize, bool) {
    match attack {
        Some(a) => (0, a.start, a.end, a.half),
        None => (1, 0, 0, false),
    }
}

fn move_index(width: usize, size: usize, attack: Attack) -> Option<usize> {
    if attack.start >= size || attack.end >= size {
        return None;
    }
    let dir = if attack.end + width == attack.start {
        0
    } else if attack.end == attack.start + width {
        1
    } else if attack.end + 1 == attack.start {
        2
    } else if attack.end == attack.start + 1 {
        3
    } else {
        return None;
    };
    Some(attack.start * 8 + dir * 2 + usize::from(attack.half))
}

#[derive(Default)]
struct SearchScratch {
    is_city: Vec<bool>,
    p_gen: Vec<f32>,
    p_enemy: Vec<f32>,
    p_enemy_army: Vec<f32>,
    goal_pot: Vec<f32>,
    walkable: Vec<bool>,
    bfs_dist: Vec<usize>,
    bfs_queue: Vec<usize>,
    home_dist: Vec<usize>,
    toward_home: Vec<usize>,
    home_path_cost: Vec<i32>,
    heap: BinaryHeap<(Reverse<i32>, usize)>,
    threat_path: Vec<bool>,
    log_probs: Vec<f32>,
    pass_log_prob: f32,
    fog_reveal_cache: Vec<f32>,
    best_nodes: Vec<BeamNode>,
    current: Vec<BeamNode>,
    next_layer: Vec<BeamNode>,
    kept: Vec<BeamNode>,
    per_tile: Vec<u8>,
    per_first: Vec<u8>,
    front_gather: Option<BeamNode>,
    city_gather: Option<BeamNode>,
    home_gather: Option<BeamNode>,
    backline_mobilize: Option<BeamNode>,
    gt_depth: Vec<usize>,
    gt_parent: Vec<usize>,
    gt_selected: Vec<bool>,
    gt_children: Vec<usize>,
    gt_queue: Vec<usize>,
    gt_reachable: Vec<usize>,
}

impl SearchScratch {
    fn populate_log_probs(&mut self, width: usize, size: usize, thoughts: &Thoughts) {
        self.log_probs.clear();
        self.log_probs.resize(size * 8, -6.0);
        self.pass_log_prob = -6.0;
        for &(attack, chance) in &thoughts.moves {
            let lp = chance.max(1e-6).ln();
            match attack {
                None => self.pass_log_prob = lp,
                Some(attack) => {
                    if let Some(index) = move_index(width, size, attack) {
                        self.log_probs[index] = lp;
                    }
                }
            }
        }
    }

    fn log_prob(&self, width: usize, size: usize, attack: Attack) -> f32 {
        move_index(width, size, attack).map_or(-6.0, |index| self.log_probs[index])
    }
}

thread_local! {
    static SCRATCH: RefCell<SearchScratch> = RefCell::new(SearchScratch::default());
}

#[derive(Clone, Copy)]
struct Threat {
    tile: usize,
    dist: usize,
    surplus: i32,
}

#[derive(Clone)]
struct Context {
    width: usize,
    size: usize,
    me: Terrain,
    enemy: Terrain,
    home: usize,
    enemy_home: Option<usize>,
    my_army: i32,
    opp_army: i32,
    my_land: i32,
    opp_land: i32,
    nearest_enemy_home_dist: usize,
    has_nearby_enemy: bool,
    threat: Option<Threat>,
    rem_to_farm: u32,
    last_move: Option<Attack>,
    weights: SearchWeights,
}

#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "compact tactical flags for a beam search state"
)]
struct BeamNode {
    first_move: Attack,
    first_slot: u16,
    tile: usize,
    army: i32,
    start_army: i32,
    visited: [u16; DEPTH + 1],
    len: u8,
    /// Optional explicit multi-branch plan (for gather trees + city captures).
    macro_plan: Option<Vec<Attack>>,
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
        if let Some(plan) = &self.macro_plan {
            return plan.iter().copied().take(max_steps).collect();
        }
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

/// Ranks legal moves using root neural outputs (`action`, `general`, `enemy_land`)
/// and fast structural beam/gather search, with zero extra network forward passes.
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
    SCRATCH.with_borrow_mut(|scratch| {
        let Some(context) =
            build_context(view, observer, outputs, thoughts, search_weights, scratch)
        else {
            return Vec::new();
        };
        scratch.populate_log_probs(context.width, context.size, thoughts);
        gather_all_candidates(view, observer, &context, scratch);
        scratch
            .best_nodes
            .iter()
            .map(|node| (node.first_move, node.score))
            .collect()
    })
}

/// Legal view-only static board evaluation in `(0.0, 1.0)` for leaf stabilization and bootstrap.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "armies, land, and city counts fit cleanly in f32"
)]
pub fn static_board_eval(view: &View, observer: &Observer, goal_pot: &[f32]) -> f32 {
    if view.generals.len() != 2 {
        return 0.5;
    }
    let Ok(me_id) = u8::try_from(view.player) else {
        return 0.5;
    };
    let me = Terrain::Player(me_id);
    let enemy = Terrain::Player(u8::from(view.player == 0));
    let Some(home) = view.generals[view.player] else {
        return 0.0;
    };
    let (mut my_army, mut opp_army, mut my_land, mut opp_land) =
        (1.0_f32, 1.0_f32, 1.0_f32, 1.0_f32);
    for score in &view.scores {
        if score.player == view.player {
            my_army = (score.army as f32).max(1.0);
            my_land = (score.land as f32).max(1.0);
        } else {
            opp_army = (score.army as f32).max(1.0);
            opp_land = (score.land as f32).max(1.0);
        }
    }
    let army_ratio = my_army.ln() - opp_army.ln();
    let land_ratio = my_land.ln() - opp_land.ln();

    let (my_cities, visible_opp_cities) = count_cities(view, observer, me, enemy);
    let opp_cities = (visible_opp_cities as f32).max(observer.inferred_enemy_cities());
    let city_diff = (my_cities as f32 - opp_cities).clamp(-6.0, 6.0);

    let mut max_stack = 0_i32;
    let mut max_stack_pot = 0.0_f32;
    let mut weighted_pot = 0.0_f32;
    let mut mobile_sum = 0.0_f32;
    let mut exposed_army = 0.0_f32;
    for tile in 0..view.grid.size() {
        if view.terrain[tile] == me && view.armies[tile] > 1 {
            let mobile = view.armies[tile] - 1;
            let pot = goal_pot.get(tile).copied().unwrap_or(0.0);
            if tile != home && mobile > max_stack {
                max_stack = mobile;
                max_stack_pot = pot;
            }
            weighted_pot += mobile as f32 * pot;
            mobile_sum += mobile as f32;
            if mobile >= 4
                && view
                    .grid
                    .neighbors(tile)
                    .any(|n| view.terrain[n] == enemy && view.armies[n] - 1 > view.armies[tile])
            {
                exposed_army += mobile as f32;
            }
        }
    }
    let avg_pot = if mobile_sum > 0.0 {
        weighted_pot / mobile_sum
    } else {
        0.0
    };
    let concentration =
        (max_stack as f32 / my_army).clamp(0.0, 1.0) * (0.45 + 0.55 * max_stack_pot);
    let exposure_term = -(exposed_army / my_army).clamp(0.0, 1.0) * 1.2;

    // Penalize immediate adjacent visible enemy threat to home and under-defended home.
    let home_danger = view
        .grid
        .neighbors(home)
        .filter(|&n| view.terrain[n] == enemy && view.armies[n] - 1 > view.armies[home])
        .count();
    let near_enemy_max = (0..view.grid.size())
        .filter(|&t| {
            view.terrain[t] == enemy && view.grid.distance(t, home) <= 6 && view.armies[t] >= 4
        })
        .map(|t| view.armies[t])
        .max()
        .unwrap_or(0);
    let danger_term = if home_danger > 0 {
        -4.5
    } else if near_enemy_max > view.armies[home] + 4 {
        -1.2 * ((near_enemy_max - view.armies[home]) as f32 / opp_army).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Balance army concentration (between farm ticks) vs land expansion (right before farm tick).
    let phase = (view.turn % 50) as f32 / 50.0;
    let farm_urgency = 1.0 + 0.45 * phase;
    let conc_weight = if view.turn >= 50 && (50 - (view.turn % 50)) > 12 {
        0.85
    } else {
        0.35
    };
    let logit = 1.65 * army_ratio
        + 1.05 * farm_urgency * land_ratio
        + 0.65 * city_diff
        + 0.65 * avg_pot
        + conc_weight * concentration
        + exposure_term
        + danger_term;
    sigmoid(logit)
}

/// Proposes up to `max_candidates` diverse moves for batched Gumbel-Zero self-play evaluation
/// on N300d, simulating `rollout_steps` turns forward for each candidate.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "builds Gumbel top-K + structural candidates with belief rollouts in one pass"
)]
pub fn propose_selfplay_candidates(
    view: &View,
    observer: &Observer,
    outputs: &[f32],
    thoughts: &Thoughts,
    max_candidates: usize,
    rollout_steps: usize,
    rng: &mut Rng,
) -> Vec<SelfPlayCandidate> {
    if view.generals.len() != 2 || max_candidates == 0 {
        return Vec::new();
    }
    let answer = Answer::new(outputs);
    let frame = observer.frame();
    let pass_action = frame.pass_action();
    let legal_actions: Vec<usize> = observer.actions().chain([pass_action]).collect();
    if legal_actions.is_empty() {
        return Vec::new();
    }

    let search_weights = SearchWeights::default();
    let (
        context,
        is_city,
        p_enemy,
        p_enemy_army,
        goal_pot,
        home_dist,
        home_path_cost,
        beam_nodes,
        macro_options,
    ) = SCRATCH.with_borrow_mut(|scratch| {
        let Some(context) =
            build_context(view, observer, outputs, thoughts, search_weights, scratch)
        else {
            return (
                None,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
        };
        scratch.populate_log_probs(context.width, context.size, thoughts);
        gather_all_candidates(view, observer, &context, scratch);
        let mut macros = Vec::with_capacity(4);
        if let Some(node) = scratch.home_gather.clone() {
            macros.push(node);
        }
        if let Some(node) = scratch.backline_mobilize.clone() {
            macros.push(node);
        }
        if let Some(node) = scratch.city_gather.clone() {
            macros.push(node);
        }
        if let Some(node) = scratch.front_gather.clone() {
            macros.push(node);
        }
        (
            Some(context),
            scratch.is_city.clone(),
            scratch.p_enemy.clone(),
            scratch.p_enemy_army.clone(),
            scratch.goal_pot.clone(),
            scratch.home_dist.clone(),
            scratch.home_path_cost.clone(),
            scratch.best_nodes.clone(),
            macros,
        )
    });
    let Some(context) = context else {
        return Vec::new();
    };

    // Execute guaranteed 1-step kills (even if home is threatened), clean visible 2..3-step
    // kills, and imminent (dist <= 3) lethal home saves immediately; distant threats still go
    // through full NN candidate evaluation.
    if let Some(best0) = beam_nodes.first()
        && ((best0.killed_general
            && (best0.depth() == 1
                || (best0.depth() <= 3 && best0.fog_reveal == 0.0 && !best0.home_unsafe)))
            || (best0.saved_home && context.threat.is_some_and(|t| t.dist <= 3)))
    {
        let attack = Some(best0.first_move);
        let code = frame.action(best0.first_move).unwrap_or(pass_action);
        let root_logit = answer.action(code);
        let terminal = if best0.killed_general {
            Some(1.0)
        } else {
            None
        };
        let (post_view, post_obs, step_term) = simulate_horizon(
            view,
            observer,
            &context,
            &is_city,
            &p_enemy,
            &p_enemy_army,
            &goal_pot,
            &best0.plan_steps(rollout_steps.max(1)),
            rollout_steps.max(1),
        );
        let static_eval = static_board_eval(&post_view, &post_obs, &goal_pot);
        return vec![SelfPlayCandidate {
            attack,
            action_code: code,
            root_logit,
            terminal: terminal.or(step_term),
            static_eval,
            post_observer: post_obs,
        }];
    }

    let is_safe = |attack: Option<Attack>| match attack {
        Some(a) if a.start == context.home => {
            !leaves_home_lethal(view, &context, &home_dist, &home_path_cost, a)
        }
        _ => true,
    };

    // Score every legal action with Gumbel noise + root logit for Gumbel-Top-K sampling.
    let mut gumbel_scored: Vec<(usize, Option<Attack>, f32, f32)> = legal_actions
        .iter()
        .map(|&code| {
            let attack = frame.attack(code);
            let logit = answer.action(code);
            let u = rng.f32().clamp(1e-6, 1.0 - 1e-6);
            let gumbel = -(-u.ln()).ln();
            (code, attack, logit, logit + gumbel)
        })
        .collect();
    gumbel_scored.sort_by(|a, b| {
        b.3.total_cmp(&a.3)
            .then_with(|| option_attack_key(a.1).cmp(&option_attack_key(b.1)))
    });

    // Reserve up to half the slots for structural lines (macro gather/mobilize/city/defense +
    // top beam raid) and the rest for safe Gumbel-Top-K policy moves. During the early opening
    // (turn < 30), guarantee PASS is evaluated so self-play can learn recruitment wait timing.
    let mut chosen: Vec<(usize, Option<Attack>, f32, Vec<Attack>)> =
        Vec::with_capacity(max_candidates);
    let structural_slots = (max_candidates / 2).max(1);
    if view.turn < 30 && max_candidates >= 2 {
        chosen.push((pass_action, None, answer.action(pass_action), Vec::new()));
    }
    if let Some(node) = macro_options
        .iter()
        .find(|n| (!n.home_unsafe || n.saved_home) && is_safe(Some(n.first_move)))
        && chosen.len() < structural_slots
        && let Some(code) = frame.action(node.first_move)
        && !chosen.iter().any(|(c, _, _, _)| *c == code)
    {
        chosen.push((
            code,
            Some(node.first_move),
            answer.action(code),
            node.plan_steps(rollout_steps.max(1)),
        ));
    }
    for node in &beam_nodes {
        if chosen.len() >= structural_slots {
            break;
        }
        if (node.home_unsafe && !node.saved_home) || !is_safe(Some(node.first_move)) {
            continue;
        }
        if let Some(code) = frame.action(node.first_move)
            && !chosen.iter().any(|(c, _, _, _)| *c == code)
        {
            chosen.push((
                code,
                Some(node.first_move),
                answer.action(code),
                node.plan_steps(rollout_steps.max(1)),
            ));
        }
    }

    for &(code, attack, logit, _) in &gumbel_scored {
        if chosen.len() >= max_candidates {
            break;
        }
        if !is_safe(attack) || chosen.iter().any(|(c, _, _, _)| *c == code) {
            continue;
        }
        let steps = match attack {
            Some(a) => macro_options
                .iter()
                .chain(beam_nodes.iter())
                .find(|n| n.first_move == a)
                .map_or_else(|| vec![a], |n| n.plan_steps(rollout_steps.max(1))),
            None => Vec::new(),
        };
        chosen.push((code, attack, logit, steps));
    }
    if chosen.is_empty()
        && let Some(&(code, attack, logit, _)) = gumbel_scored.first()
    {
        chosen.push((code, attack, logit, attack.into_iter().collect()));
    }

    chosen
        .into_iter()
        .map(|(action_code, attack, root_logit, steps)| {
            let (post_view, post_obs, terminal) = simulate_horizon(
                view,
                observer,
                &context,
                &is_city,
                &p_enemy,
                &p_enemy_army,
                &goal_pot,
                &steps,
                rollout_steps.max(1),
            );
            let static_eval = static_board_eval(&post_view, &post_obs, &goal_pot);
            SelfPlayCandidate {
                attack,
                action_code,
                root_logit,
                terminal,
                static_eval,
                post_observer: post_obs,
            }
        })
        .collect()
}

struct TreeNode {
    action: Option<Attack>,
    parent: usize,
    depth: u8,
    prior: f32,
    visits: u32,
    virtual_loss: u32,
    value_sum: f32,
    terminal: Option<f32>,
    expanded: bool,
    pending: bool,
    children_start: usize,
    children_len: usize,
    plan_tail: Vec<Attack>,
    state: Option<(View, Observer)>,
}

impl TreeNode {
    fn new_child(
        action: Option<Attack>,
        parent: usize,
        depth: u8,
        prior: f32,
        plan_tail: Vec<Attack>,
    ) -> Self {
        Self {
            action,
            parent,
            depth,
            prior,
            visits: 0,
            virtual_loss: 0,
            value_sum: 0.0,
            terminal: None,
            expanded: false,
            pending: false,
            children_start: 0,
            children_len: 0,
            plan_tail,
            state: None,
        }
    }

    #[expect(clippy::cast_precision_loss, reason = "visit counts are small")]
    fn mean_q(&self, fallback: f32) -> f32 {
        if self.visits == 0 {
            fallback
        } else {
            self.value_sum / self.visits as f32
        }
    }

    #[expect(clippy::cast_precision_loss, reason = "visit counts are small")]
    fn effective_q(&self, fpu: f32) -> f32 {
        let total_n = self.visits + self.virtual_loss;
        if total_n == 0 {
            fpu
        } else {
            let penalized_sum = self.value_sum - self.virtual_loss as f32 * VIRTUAL_LOSS;
            penalized_sum / total_n as f32
        }
    }
}

/// Chooses a move with NN-guided tunable batched PUCT tree search.
///
/// Respects `config.simulations` and stops cleanly if `should_stop()` returns `true`,
/// keeping live Socket.IO ticks safely within their 500 ms deadline.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "orchestrates root candidate selection, batched PUCT expansion, and move selection"
)]
pub(super) fn choose(
    view: &View,
    observer: &Observer,
    network: &Network,
    evaluator: &dyn Evaluator,
    outputs: &[f32],
    thoughts: &Thoughts,
    config: SearchConfig,
    should_stop: &dyn Fn() -> bool,
) -> Option<Attack> {
    if view.generals.len() != 2 {
        return thoughts.moves.first().and_then(|&(attack, _)| attack);
    }
    let search_weights = network.search_weights().cloned().unwrap_or_default();

    let (
        context,
        is_city,
        p_enemy,
        p_enemy_army,
        goal_pot,
        home_dist,
        home_path_cost,
        beam_nodes,
        macro_options,
    ) = SCRATCH.with_borrow_mut(|scratch| {
        let Some(context) =
            build_context(view, observer, outputs, thoughts, search_weights, scratch)
        else {
            return (
                None,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
        };
        scratch.populate_log_probs(context.width, context.size, thoughts);
        gather_all_candidates(view, observer, &context, scratch);
        let mut macro_options = Vec::with_capacity(4);
        if let Some(node) = scratch.home_gather.clone() {
            macro_options.push(node);
        }
        if let Some(node) = scratch.backline_mobilize.clone() {
            macro_options.push(node);
        }
        if let Some(node) = scratch.city_gather.clone() {
            macro_options.push(node);
        }
        if let Some(node) = scratch.front_gather.clone() {
            macro_options.push(node);
        }
        (
            Some(context),
            scratch.is_city.clone(),
            scratch.p_enemy.clone(),
            scratch.p_enemy_army.clone(),
            scratch.goal_pot.clone(),
            scratch.home_dist.clone(),
            scratch.home_path_cost.clone(),
            scratch.best_nodes.clone(),
            macro_options,
        )
    });
    let Some(context) = context else {
        return thoughts.moves.first().and_then(|&(attack, _)| attack);
    };

    // 1. Always execute guaranteed 1-step kills, clean visible 2..3-step kills, or imminent
    // (dist <= 3) lethal saves immediately.
    if let Some(best0) = beam_nodes.first()
        && ((best0.killed_general
            && (best0.depth() == 1
                || (best0.depth() <= 3 && best0.fog_reveal == 0.0 && !best0.home_unsafe)))
            || (best0.saved_home && context.threat.is_some_and(|t| t.dist <= 3)))
    {
        return Some(best0.first_move);
    }

    // 2. Build root candidate priors: guaranteed gather/city/defense macros + top raids + NN moves.
    let root_candidates = build_root_candidates(
        view,
        &context,
        &home_dist,
        &home_path_cost,
        thoughts,
        &beam_nodes,
        &macro_options,
        config.root_width.max(1),
    );
    if root_candidates.is_empty() {
        return thoughts.moves.first().and_then(|&(attack, _)| attack);
    }
    if config.simulations == 0 || root_candidates.len() == 1 {
        return root_candidates[0].0;
    }

    // 3. Initialize PUCT tree rooted at node 0.
    let (token_rows, token_cols) = observer.frame().token_grid();
    let board_inputs = observer.frame().tokens() * INPUTS;
    let board_outputs = observer.frame().tokens() * OUTPUTS;
    let batch_size = config.batch_size.max(1).min(config.simulations);

    let mut nodes: Vec<TreeNode> = Vec::with_capacity(config.simulations * config.child_width + 32);
    let root_v = (1.0 - config.static_eval_weight) * thoughts.win
        + config.static_eval_weight * static_board_eval(view, observer, &goal_pot);
    nodes.push(TreeNode {
        action: None,
        parent: 0,
        depth: 0,
        prior: 1.0,
        visits: 1,
        virtual_loss: 0,
        value_sum: root_v,
        terminal: None,
        expanded: true,
        pending: false,
        children_start: 1,
        children_len: root_candidates.len(),
        plan_tail: Vec::new(),
        state: Some((view.clone(), observer.clone())),
    });
    for &(action, prior) in &root_candidates {
        let plan_tail = match action {
            Some(a) => macro_options
                .iter()
                .chain(beam_nodes.iter())
                .find(|n| n.first_move == a)
                .map_or_else(Vec::new, |n| {
                    let mut steps = n.plan_steps(MACRO_HORIZON);
                    if !steps.is_empty() {
                        steps.remove(0);
                    }
                    steps
                }),
            None => Vec::new(),
        };
        nodes.push(TreeNode::new_child(action, 0, 1, prior, plan_tail));
    }

    let mut batch_inputs: Vec<f32> = Vec::with_capacity(batch_size * board_inputs);
    let mut pending_nodes: Vec<usize> = Vec::with_capacity(batch_size);
    let mut done_sims = 0_usize;

    // Phase A: Equal-horizon macro-option evaluation for all root candidates in ONE batch.
    // Compares multi-branch gather trees, city captures, deep raids, and NN micro moves on
    // the exact same `t + MACRO_HORIZON` turn so long-horizon plans never lose to myopic pops.
    if config.simulations >= root_candidates.len() && !should_stop() {
        let macro_budget = root_candidates.len().min(config.simulations);
        batch_inputs.clear();
        pending_nodes.clear();
        let mut macro_statics: Vec<f32> = Vec::with_capacity(macro_budget);
        for child_offset in 0..macro_budget {
            let child_idx = 1 + child_offset;
            let action = nodes[child_idx].action;
            let plan = match action {
                Some(a) => {
                    let mut steps = Vec::with_capacity(1 + nodes[child_idx].plan_tail.len());
                    steps.push(a);
                    steps.extend_from_slice(&nodes[child_idx].plan_tail);
                    steps
                }
                None => Vec::new(),
            };
            let (post_view, post_obs, terminal) = simulate_horizon(
                view,
                observer,
                &context,
                &is_city,
                &p_enemy,
                &p_enemy_army,
                &goal_pot,
                &plan,
                MACRO_HORIZON,
            );
            if let Some(term_v) = terminal {
                backup(&mut nodes, child_idx, term_v, false);
                done_sims += 1;
                continue;
            }
            macro_statics.push(static_board_eval(&post_view, &post_obs, &goal_pot));
            let start = batch_inputs.len();
            batch_inputs.resize(start + board_inputs, 0.0);
            post_obs.encode(&mut batch_inputs[start..start + board_inputs]);
            pending_nodes.push(child_idx);
        }
        if !pending_nodes.is_empty() {
            let batch_outputs = evaluator.forward_grid_batch(
                &batch_inputs,
                pending_nodes.len(),
                token_rows,
                token_cols,
            );
            for ((&child_idx, &v_static), out_chunk) in pending_nodes
                .iter()
                .zip(&macro_statics)
                .zip(batch_outputs.chunks_exact(board_outputs))
            {
                let v_nn = sigmoid(Answer::new(out_chunk).win());
                let v_macro =
                    (1.0 - config.static_eval_weight) * v_nn + config.static_eval_weight * v_static;
                // Give the equal-horizon macro rollout 2 initial visits so PUCT prioritizes
                // refining the genuinely strongest strategic plans.
                backup(&mut nodes, child_idx, v_macro, false);
                backup(&mut nodes, child_idx, v_macro, false);
                done_sims += 1;
            }
        }
    }

    // Phase B: Batched PUCT tree search refines micro-tactics and multi-turn continuations.
    while done_sims < config.simulations {
        if should_stop() {
            break;
        }
        batch_inputs.clear();
        pending_nodes.clear();
        let target_batch = batch_size.min(config.simulations - done_sims);

        for _ in 0..target_batch {
            let leaf = select_leaf(&nodes, config.c_puct);
            if nodes[leaf].pending {
                break;
            }
            if let Some(term_v) = nodes[leaf].terminal {
                backup(&mut nodes, leaf, term_v, false);
                done_sims += 1;
                continue;
            }
            // Materialize leaf state from parent on first visit.
            // Depth 1-2 use 1-step exact tactical resolution; depth 3+ advance 2 steps
            // along the carried plan (or greedy continuation) so deep PUCT evaluates real
            // multi-turn macro outcomes rather than myopic 1-tile steps.
            if nodes[leaf].state.is_none() {
                let parent = nodes[leaf].parent;
                let action = nodes[leaf].action;
                let leaf_depth = nodes[leaf].depth;
                let next_planned = nodes[leaf].plan_tail.first().copied();
                let (p_view, p_obs) = nodes[parent]
                    .state
                    .as_ref()
                    .expect("parent state is always materialized before selection");
                let (mut c_view, mut c_obs, mut terminal) = step_belief_state(
                    p_view,
                    p_obs,
                    &context,
                    &is_city,
                    &p_enemy,
                    &p_enemy_army,
                    action,
                );
                let mut consumed_tail = false;
                if terminal.is_none() && leaf_depth >= 3 {
                    let follow = next_planned.or_else(|| {
                        greedy_continuation(&c_view, &c_obs, &context, &is_city, &goal_pot)
                    });
                    if next_planned.is_some() {
                        consumed_tail = true;
                    }
                    let (v2, o2, t2) = step_belief_state(
                        &c_view,
                        &c_obs,
                        &context,
                        &is_city,
                        &p_enemy,
                        &p_enemy_army,
                        follow,
                    );
                    c_view = v2;
                    c_obs = o2;
                    terminal = t2;
                }
                if consumed_tail && !nodes[leaf].plan_tail.is_empty() {
                    nodes[leaf].plan_tail.remove(0);
                }
                if let Some(term_v) = terminal {
                    nodes[leaf].terminal = Some(term_v);
                    nodes[leaf].expanded = true;
                    backup(&mut nodes, leaf, term_v, false);
                    done_sims += 1;
                    continue;
                }
                nodes[leaf].state = Some((c_view, c_obs));
            }
            apply_virtual_loss(&mut nodes, leaf);
            nodes[leaf].pending = true;
            let start = batch_inputs.len();
            batch_inputs.resize(start + board_inputs, 0.0);
            let (_, leaf_obs) = nodes[leaf].state.as_ref().expect("leaf state materialized");
            leaf_obs.encode(&mut batch_inputs[start..start + board_inputs]);
            pending_nodes.push(leaf);
        }

        if pending_nodes.is_empty() {
            if done_sims == 0 {
                break;
            }
            continue;
        }

        let batch_outputs = evaluator.forward_grid_batch(
            &batch_inputs,
            pending_nodes.len(),
            token_rows,
            token_cols,
        );

        for (idx, &leaf) in pending_nodes.iter().enumerate() {
            nodes[leaf].pending = false;
            let leaf_out = &batch_outputs[idx * board_outputs..(idx + 1) * board_outputs];
            let answer = Answer::new(leaf_out);
            let v_nn = sigmoid(answer.win());
            let planned_next = nodes[leaf].plan_tail.first().copied();
            let (v_leaf, children) = {
                let (leaf_view, leaf_obs) =
                    nodes[leaf].state.as_ref().expect("leaf state materialized");
                let v_static = static_board_eval(leaf_view, leaf_obs, &goal_pot);
                let v_leaf =
                    (1.0 - config.static_eval_weight) * v_nn + config.static_eval_weight * v_static;
                let children = top_policy_children(
                    leaf_view,
                    leaf_obs,
                    &context,
                    &goal_pot,
                    answer,
                    planned_next,
                    config.child_width,
                );
                (v_leaf, children)
            };
            if !nodes[leaf].expanded && !children.is_empty() {
                let start = nodes.len();
                let child_depth = nodes[leaf].depth.saturating_add(1);
                let rest_tail: Vec<Attack> = if nodes[leaf].plan_tail.len() > 1 {
                    nodes[leaf].plan_tail[1..].to_vec()
                } else {
                    Vec::new()
                };
                for (act, prior) in children {
                    let tail = if planned_next.is_some() && act == planned_next {
                        rest_tail.clone()
                    } else {
                        Vec::new()
                    };
                    nodes.push(TreeNode::new_child(act, leaf, child_depth, prior, tail));
                }
                nodes[leaf].children_start = start;
                nodes[leaf].children_len = nodes.len() - start;
                nodes[leaf].expanded = true;
            }
            backup(&mut nodes, leaf, v_leaf, true);
            done_sims += 1;
        }
    }

    // 4. Select best root child using Lower Confidence Bound (Q - c / sqrt(N)) among visited
    // children so high-prior blunders lose to genuinely better verified moves even at low sims.
    let start = nodes[0].children_start;
    let end = start + nodes[0].children_len;
    let lcb = |node: &TreeNode| -> f32 {
        if node.visits == 0 {
            f32::NEG_INFINITY
        } else {
            #[expect(clippy::cast_precision_loss, reason = "visit counts are small")]
            let n = node.visits as f32;
            node.mean_q(0.0) - 0.10 / n.sqrt()
        }
    };
    let best_idx = (start..end)
        .max_by(|&a, &b| {
            let na = &nodes[a];
            let nb = &nodes[b];
            lcb(na)
                .total_cmp(&lcb(nb))
                .then_with(|| na.visits.cmp(&nb.visits))
                .then_with(|| na.prior.total_cmp(&nb.prior))
                .then_with(|| option_attack_key(nb.action).cmp(&option_attack_key(na.action)))
        })
        .unwrap_or(start);
    nodes[best_idx].action
}

#[expect(clippy::cast_precision_loss, reason = "visit counts are small")]
fn select_leaf(nodes: &[TreeNode], c_puct: f32) -> usize {
    let mut current = 0_usize;
    loop {
        let node = &nodes[current];
        if !node.expanded || node.children_len == 0 || node.terminal.is_some() {
            return current;
        }
        let parent_n = (node.visits + node.virtual_loss).max(1) as f32;
        let sqrt_parent = parent_n.sqrt();
        let fpu = (node.mean_q(0.5) - FPU_REDUCTION).clamp(0.0, 1.0);
        let start = node.children_start;
        let end = start + node.children_len;
        let mut best_child = start;
        let mut best_score = f32::NEG_INFINITY;
        for (offset, child) in nodes[start..end].iter().enumerate() {
            let idx = start + offset;
            let q = child.effective_q(fpu);
            let n = (child.visits + child.virtual_loss) as f32;
            let u = c_puct * child.prior * sqrt_parent / (1.0 + n);
            let score = q + u;
            if score > best_score {
                best_score = score;
                best_child = idx;
            }
        }
        current = best_child;
    }
}

fn apply_virtual_loss(nodes: &mut [TreeNode], mut idx: usize) {
    loop {
        nodes[idx].virtual_loss += 1;
        if idx == 0 {
            break;
        }
        idx = nodes[idx].parent;
    }
}

fn backup(nodes: &mut [TreeNode], mut idx: usize, value: f32, release_virtual_loss: bool) {
    loop {
        if release_virtual_loss {
            nodes[idx].virtual_loss = nodes[idx].virtual_loss.saturating_sub(1);
        }
        nodes[idx].visits += 1;
        nodes[idx].value_sum += value;
        if idx == 0 {
            break;
        }
        idx = nodes[idx].parent;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "merges NN priors, guaranteed macro gather/city/defense plans, and top beam raids"
)]
fn build_root_candidates(
    view: &View,
    context: &Context,
    home_dist: &[usize],
    home_path_cost: &[i32],
    thoughts: &Thoughts,
    beam_nodes: &[BeamNode],
    macro_options: &[BeamNode],
    root_width: usize,
) -> Vec<(Option<Attack>, f32)> {
    let mut candidates: Vec<(Option<Attack>, f32)> = Vec::with_capacity(root_width);
    let is_safe = |attack: Option<Attack>| match attack {
        Some(a) if a.start == context.home => {
            !leaves_home_lethal(view, context, home_dist, home_path_cost, a)
        }
        _ => true,
    };

    // Reserve slots for guaranteed strategic macros (home defense, city take, front gather)
    // plus top beam raids alongside top NN moves so PUCT always compares macro vs micro.
    let nn_slots = root_width.saturating_sub(5).max(1);
    for &(attack, prob) in &thoughts.moves {
        if candidates.len() >= nn_slots {
            break;
        }
        if is_safe(attack) {
            candidates.push((attack, prob.max(1e-4)));
        }
    }

    for node in macro_options {
        if candidates.len() >= root_width {
            break;
        }
        let attack = Some(node.first_move);
        if (node.home_unsafe && !node.saved_home) || !is_safe(attack) {
            continue;
        }
        let floor = 0.08;
        if let Some(existing) = candidates.iter_mut().find(|(c, _)| *c == attack) {
            existing.1 = existing.1.max(floor);
        } else {
            let nn_prob = thoughts
                .moves
                .iter()
                .find(|&&(m, _)| m == attack)
                .map_or(0.0, |&(_, p)| p);
            candidates.push((attack, nn_prob.max(floor)));
        }
    }

    for (rank, node) in beam_nodes.iter().enumerate() {
        if candidates.len() >= root_width {
            break;
        }
        let attack = Some(node.first_move);
        if (node.home_unsafe && !node.saved_home) || !is_safe(attack) {
            continue;
        }
        let floor = if rank == 0 { 0.12 } else { 0.06 };
        if let Some(existing) = candidates.iter_mut().find(|(c, _)| *c == attack) {
            existing.1 = existing.1.max(floor);
        } else {
            let nn_prob = thoughts
                .moves
                .iter()
                .find(|&&(m, _)| m == attack)
                .map_or(0.0, |&(_, p)| p);
            candidates.push((attack, nn_prob.max(floor)));
        }
    }

    // Fill any remaining slots with next safe NN moves.
    for &(attack, prob) in &thoughts.moves {
        if candidates.len() >= root_width {
            break;
        }
        if is_safe(attack) && !candidates.iter().any(|&(c, _)| c == attack) {
            candidates.push((attack, prob.max(1e-4)));
        }
    }

    // Fallback if every move was marked home-lethal: keep raw NN moves.
    if candidates.is_empty() {
        for &(attack, prob) in thoughts.moves.iter().take(root_width) {
            candidates.push((attack, prob.max(1e-4)));
        }
    }

    let sum: f32 = candidates.iter().map(|&(_, p)| p).sum();
    if sum > 0.0 {
        for (_, p) in &mut candidates {
            *p /= sum;
        }
    }
    candidates
}

fn top_policy_children(
    view: &View,
    observer: &Observer,
    context: &Context,
    goal_pot: &[f32],
    answer: Answer<'_>,
    planned_next: Option<Attack>,
    limit: usize,
) -> Vec<(Option<Attack>, f32)> {
    let frame = observer.frame();
    let pass_action = frame.pass_action();
    let mut scored: Vec<(Option<Attack>, f32)> = observer
        .actions()
        .chain([pass_action])
        .map(|code| (frame.attack(code), answer.action(code)))
        .collect();
    if scored.is_empty() {
        return Vec::new();
    }
    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| option_attack_key(a.0).cmp(&option_attack_key(b.0)))
    });
    let max_logit = scored[0].1;

    // Ensure coherent multi-turn continuation of a carried macro plan or active moving stack.
    let preferred = planned_next
        .filter(|&a| {
            view.terrain[a.start] == context.me
                && view.armies[a.start] >= 2
                && !matches!(
                    view.terrain[a.end],
                    Terrain::Mountain | Terrain::FogObstacle
                )
        })
        .or_else(|| {
            observer.last_move().and_then(|last| {
                let stack = last.end;
                if view.terrain[stack] != context.me || view.armies[stack] < 4 {
                    return None;
                }
                let mobile = view.armies[stack] - 1;
                view.grid
                    .neighbors(stack)
                    .filter(|&n| {
                        n != last.start
                            && !matches!(view.terrain[n], Terrain::Mountain | Terrain::FogObstacle)
                            && (view.terrain[n] == context.me || mobile > view.armies[n])
                    })
                    .max_by(|&a, &b| {
                        let score = |t: usize| {
                            let kill = if context.enemy_home == Some(t) {
                                100.0
                            } else if view.terrain[t] == context.enemy {
                                4.0 + if observer.is_known_city(t) { 8.0 } else { 0.0 }
                            } else if view.terrain[t] == Terrain::Empty
                                && !observer.is_known_city(t)
                            {
                                1.5
                            } else {
                                0.5
                            };
                            kill + 3.0 * goal_pot.get(t).copied().unwrap_or(0.0)
                        };
                        score(a).total_cmp(&score(b))
                    })
                    .map(|end| Attack {
                        start: stack,
                        end,
                        half: false,
                    })
            })
        });

    scored.truncate(limit);
    if let Some(cont) = preferred {
        let floor_logit = if planned_next == Some(cont) {
            max_logit - 0.5
        } else {
            max_logit - 1.5
        };
        if let Some(existing) = scored.iter_mut().find(|(act, _)| *act == Some(cont)) {
            existing.1 = existing.1.max(floor_logit);
        } else if scored.len() >= 2 {
            let last_slot = scored.len() - 1;
            let cont_logit = frame
                .action(cont)
                .map_or(floor_logit, |c| answer.action(c).max(floor_logit));
            scored[last_slot] = (Some(cont), cont_logit);
        }
    }

    let mut sum = 0.0_f32;
    for (_, val) in &mut scored {
        *val = (*val - max_logit).exp();
        sum += *val;
    }
    if sum > 0.0 {
        for (_, val) in &mut scored {
            *val /= sum;
        }
    }
    scored
}

#[expect(
    clippy::too_many_arguments,
    reason = "simulates a candidate plan padded to a fixed turn horizon"
)]
fn simulate_horizon(
    view: &View,
    observer: &Observer,
    context: &Context,
    is_city: &[bool],
    p_enemy: &[f32],
    p_enemy_army: &[f32],
    goal_pot: &[f32],
    plan: &[Attack],
    horizon: usize,
) -> (View, Observer, Option<f32>) {
    let steps = horizon.max(1);
    let mut cur_view = view.clone();
    let mut cur_obs = observer.clone();
    for step_idx in 0..steps {
        let attack = if step_idx < plan.len() {
            Some(plan[step_idx])
        } else if plan.is_empty() && step_idx == 0 {
            None
        } else {
            greedy_continuation(&cur_view, &cur_obs, context, is_city, goal_pot)
        };
        let (next_view, next_obs, terminal) = step_belief_state(
            &cur_view,
            &cur_obs,
            context,
            is_city,
            p_enemy,
            p_enemy_army,
            attack,
        );
        cur_view = next_view;
        cur_obs = next_obs;
        if terminal.is_some() {
            return (cur_view, cur_obs, terminal);
        }
    }
    (cur_view, cur_obs, None)
}

/// Fast legal continuation used to pad shorter candidate plans to the common macro horizon.
fn greedy_continuation(
    view: &View,
    observer: &Observer,
    context: &Context,
    is_city: &[bool],
    goal_pot: &[f32],
) -> Option<Attack> {
    let stack = observer
        .last_move()
        .map(|m| m.end)
        .filter(|&t| view.terrain[t] == context.me && view.armies[t] >= 3)
        .or_else(|| {
            (0..context.size)
                .filter(|&t| {
                    t != context.home && view.terrain[t] == context.me && view.armies[t] >= 2
                })
                .max_by_key(|&t| view.armies[t])
        })?;
    let mobile = view.armies[stack] - 1;
    let prev_start = observer.last_move().map(|m| m.start);
    view.grid
        .neighbors(stack)
        .filter(|&n| {
            !matches!(view.terrain[n], Terrain::Mountain | Terrain::FogObstacle)
                && (view.terrain[n] == context.me || mobile > view.armies[n])
                && !(is_city[n]
                    && view.terrain[n] == Terrain::Empty
                    && mobile <= view.armies[n] + 4)
        })
        .max_by(|&a, &b| {
            let score = |t: usize| {
                let mut s = 2.5 * goal_pot.get(t).copied().unwrap_or(0.0);
                if context.enemy_home == Some(t) {
                    s += 100.0;
                } else if view.terrain[t] == context.enemy {
                    s += 5.0 + if is_city[t] { 10.0 } else { 0.0 };
                } else if view.terrain[t] == Terrain::Empty {
                    s += if is_city[t] { 4.0 } else { 1.8 };
                } else if view.terrain[t] == Terrain::Fog {
                    s += 1.4;
                } else if prev_start == Some(t) {
                    s -= 3.0;
                }
                s
            };
            score(a).total_cmp(&score(b))
        })
        .map(|end| Attack {
            start: stack,
            end,
            half: false,
        })
}

fn step_belief_state(
    view: &View,
    observer: &Observer,
    context: &Context,
    is_city: &[bool],
    p_enemy: &[f32],
    p_enemy_army: &[f32],
    attack: Option<Attack>,
) -> (View, Observer, Option<f32>) {
    let mut sim_view = view.clone();
    let mut sim_obs = observer.clone();

    if let Some(attack) = attack
        && let Some(term) = apply_legal_move(
            &mut sim_view,
            observer,
            context,
            p_enemy,
            p_enemy_army,
            attack,
        )
    {
        sim_obs.moved(Some(attack));
        sim_obs.update(&sim_view);
        return (sim_view, sim_obs, Some(term));
    }

    let enemy_acted = apply_visible_enemy_reply(&mut sim_view, context, is_city, attack);
    if enemy_acted == EnemyReply::KilledHome {
        sim_obs.moved(attack);
        sim_obs.update(&sim_view);
        return (sim_view, sim_obs, Some(0.0));
    }

    advance_visible_turn(
        &mut sim_view,
        observer,
        context,
        is_city,
        enemy_acted == EnemyReply::Captured,
    );
    sim_obs.moved(attack);
    sim_obs.update(&sim_view);
    (sim_view, sim_obs, None)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "estimated fog defense fits cleanly in i32"
)]
fn apply_legal_move(
    view: &mut View,
    observer: &Observer,
    context: &Context,
    p_enemy: &[f32],
    p_enemy_army: &[f32],
    attack: Attack,
) -> Option<f32> {
    if view.terrain[attack.start] != context.me || view.armies[attack.start] < 2 {
        return None;
    }
    let moving = if attack.half {
        view.armies[attack.start] / 2
    } else {
        view.armies[attack.start] - 1
    };
    if moving < 1 {
        return None;
    }
    view.armies[attack.start] -= moving;
    let end = attack.end;
    if view.terrain[end] == context.me {
        view.armies[end] += moving;
        return None;
    }

    let (def, was_enemy) = if view.terrain[end] == context.enemy {
        (view.armies[end], true)
    } else if view.terrain[end] == Terrain::Empty {
        (view.armies[end], false)
    } else {
        // Fog tile: estimate legally from memory + NN beliefs.
        if observer.remembered_terrain(end) == context.enemy {
            (observer.remembered_army(end).max(1), true)
        } else {
            let pe = p_enemy.get(end).copied().unwrap_or(0.0);
            if pe > 0.35 {
                let est = p_enemy_army.get(end).copied().unwrap_or(1.5).round() as i32;
                (est.max(1), true)
            } else {
                (0, false)
            }
        }
    };

    if moving > def {
        let killed_enemy_home = context.enemy_home == Some(end);
        view.terrain[end] = context.me;
        view.armies[end] = moving - def;
        for score in &mut view.scores {
            if score.player == view.player {
                score.army = (score.army - i64::from(def)).max(1);
                score.land += 1;
            } else if was_enemy {
                score.army = (score.army - i64::from(def)).max(0);
                score.land = score.land.saturating_sub(1);
            }
        }
        if killed_enemy_home {
            return Some(1.0);
        }
    } else {
        if !matches!(view.terrain[end], Terrain::Fog | Terrain::FogObstacle) {
            view.armies[end] = def - moving;
        }
        for score in &mut view.scores {
            if score.player == view.player || was_enemy {
                score.army = (score.army - i64::from(moving)).max(0);
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnemyReply {
    None,
    Captured,
    KilledHome,
}

fn apply_visible_enemy_reply(
    view: &mut View,
    context: &Context,
    is_city: &[bool],
    candidate: Option<Attack>,
) -> EnemyReply {
    // Priority 1: Lethal capture of our general.
    if view.terrain[context.home] == context.me
        && let Some(killer) = view
            .grid
            .neighbors(context.home)
            .filter(|&n| {
                view.terrain[n] == context.enemy && view.armies[n] - 1 > view.armies[context.home]
            })
            .max_by_key(|&n| view.armies[n])
    {
        let moving = view.armies[killer] - 1;
        let def = view.armies[context.home];
        view.armies[killer] = 1;
        view.terrain[context.home] = context.enemy;
        view.armies[context.home] = moving - def;
        return EnemyReply::KilledHome;
    }

    // Priority 2: Counter-capture our newly moved stack, take an adjacent city/tile, OR
    // advance the largest visible enemy stack 1 step closer to our general.
    let mut best_reply: Option<(i32, usize, usize)> = None;
    let moved_end = candidate.map(|a| a.end);
    for tile in 0..context.size {
        if view.terrain[tile] != context.enemy || view.armies[tile] < 2 {
            continue;
        }
        let moving = view.armies[tile] - 1;
        let d_cur = view.grid.distance(tile, context.home);
        for next in view.grid.neighbors(tile) {
            if matches!(view.terrain[next], Terrain::Mountain | Terrain::FogObstacle) {
                continue;
            }
            if view.terrain[next] == context.me && moving > view.armies[next] {
                let val = if moved_end == Some(next) {
                    300 + view.armies[next] * 4
                } else if is_city[next] {
                    600 + view.armies[next] * 4
                } else {
                    40 + view.armies[next] * 3
                        + if view.grid.distance(next, context.home) < d_cur {
                            60
                        } else {
                            0
                        }
                };
                if best_reply.is_none_or(|(best_v, _, _)| val > best_v) {
                    best_reply = Some((val, tile, next));
                }
            } else if moving >= 4
                && (view.terrain[next] == context.enemy
                    || (view.terrain[next] == Terrain::Empty && !is_city[next]))
                && view.grid.distance(next, context.home) < d_cur
            {
                let val = 15 + moving.min(80);
                if best_reply.is_none_or(|(best_v, _, _)| val > best_v) {
                    best_reply = Some((val, tile, next));
                }
            }
        }
    }

    if let Some((_, from, to)) = best_reply {
        let moving = view.armies[from] - 1;
        view.armies[from] = 1;
        if view.terrain[to] == context.enemy {
            view.armies[to] += moving;
            return EnemyReply::None;
        }
        if view.terrain[to] == Terrain::Empty {
            view.terrain[to] = context.enemy;
            view.armies[to] = moving;
            for score in &mut view.scores {
                if score.player != view.player {
                    score.land += 1;
                }
            }
            return EnemyReply::Captured;
        }
        let def = view.armies[to];
        view.terrain[to] = context.enemy;
        view.armies[to] = moving - def;
        for score in &mut view.scores {
            if score.player == view.player {
                score.army = (score.army - i64::from(def)).max(0);
                score.land = score.land.saturating_sub(1);
            } else {
                score.army = (score.army - i64::from(def)).max(0);
                score.land += 1;
            }
        }
        return EnemyReply::Captured;
    }
    EnemyReply::None
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "city count fits cleanly in i64"
)]
fn advance_visible_turn(
    view: &mut View,
    observer: &Observer,
    context: &Context,
    is_city: &[bool],
    enemy_captured_visible: bool,
) {
    view.turn += 1;
    let recruit = view.turn.is_multiple_of(2);
    let farm = view.turn.is_multiple_of(50);

    let mut my_cities = 0_i64;
    for tile in 0..view.grid.size() {
        let terrain = view.terrain[tile];
        if terrain == context.me && is_city[tile] {
            my_cities += 1;
        }
        if !recruit && !farm {
            continue;
        }
        let owned = matches!(terrain, Terrain::Player(_));
        if !owned {
            continue;
        }
        let is_gen = view.generals.contains(&Some(tile));
        let mut add = 0;
        if recruit && (is_gen || is_city[tile]) {
            add += 1;
        }
        if farm {
            add += 1;
        }
        view.armies[tile] += add;
    }

    // Keep public scores synchronized with recruit/farm growth and conservative fog tempo.
    let opp_cities = i64::from((observer.inferred_enemy_cities().round() as i32).max(0));
    let half_board = u32::try_from(context.size / 2).unwrap_or(200);
    for score in &mut view.scores {
        if score.player == view.player {
            if recruit {
                score.army += 1 + my_cities;
            }
            if farm {
                score.army += i64::from(score.land);
            }
        } else {
            if recruit {
                score.army += 1 + opp_cities;
            }
            if farm {
                score.army += i64::from(score.land);
            }
            // Conservative fog tempo so passive passing visibly loses ground in V(s').
            if !enemy_captured_visible
                && view.turn < 400
                && view.turn.is_multiple_of(3)
                && score.land < half_board
            {
                score.land += 1;
            }
        }
    }
}

fn gather_all_candidates(
    view: &View,
    observer: &Observer,
    context: &Context,
    scratch: &mut SearchScratch,
) {
    scratch.front_gather = None;
    scratch.city_gather = None;
    scratch.home_gather = None;
    scratch.backline_mobilize = None;
    beam_search(view, observer, context, scratch);
    add_front_gather_candidate(view, context, scratch);
    add_backline_mobilize_candidate(view, context, scratch);
    add_city_gather_candidate(view, observer, context, scratch);
    add_home_defense_gather_candidate(view, context, scratch);
    scratch.best_nodes.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| attack_key(a.first_move).cmp(&attack_key(b.first_move)))
    });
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

#[expect(
    clippy::too_many_lines,
    reason = "runs BFS, greedy branch selection, and multi-branch leaf execution over scratch buffers"
)]
fn bounded_gather_tree(
    view: &View,
    context: &Context,
    scratch: &mut SearchScratch,
    root: usize,
    budget: usize,
    final_target: Option<usize>,
) -> Option<(Attack, i32, Vec<Attack>)> {
    let size = context.size;
    let reserve = home_soft_reserve(view, context);
    let avail = |tile: usize| {
        let keep = if tile == context.home { reserve } else { 1 };
        (view.armies[tile] - keep).max(0)
    };

    scratch.gt_depth.clear();
    scratch.gt_depth.resize(size, INF);
    scratch.gt_parent.clear();
    scratch.gt_parent.resize(size, INF);
    scratch.gt_queue.clear();
    scratch.gt_reachable.clear();

    scratch.gt_depth[root] = 0;
    scratch.gt_queue.push(root);
    let mut head = 0;
    while head < scratch.gt_queue.len() {
        let tile = scratch.gt_queue[head];
        head += 1;
        let d = scratch.gt_depth[tile];
        if d >= budget {
            continue;
        }
        for next in view.grid.neighbors(tile) {
            if scratch.gt_depth[next] == INF && view.terrain[next] == context.me {
                scratch.gt_depth[next] = d + 1;
                scratch.gt_parent[next] = tile;
                scratch.gt_queue.push(next);
                scratch.gt_reachable.push(next);
            }
        }
    }
    if scratch.gt_reachable.is_empty() {
        return None;
    }
    scratch.gt_reachable.sort_unstable();

    scratch.gt_selected.clear();
    scratch.gt_selected.resize(size, false);
    scratch.gt_selected[root] = true;
    let mut edges_used = 0_usize;
    let mut total_gain = avail(root);

    while edges_used < budget {
        let mut best_branch: Option<(f32, usize, usize, i32)> = None;
        for &tile in &scratch.gt_reachable {
            if scratch.gt_selected[tile] {
                continue;
            }
            let mut cursor = tile;
            let mut needed = 0_usize;
            let mut gain = 0_i32;
            while !scratch.gt_selected[cursor] {
                gain += avail(cursor);
                needed += 1;
                cursor = scratch.gt_parent[cursor];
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
        while !scratch.gt_selected[cursor] {
            scratch.gt_selected[cursor] = true;
            cursor = scratch.gt_parent[cursor];
        }
        edges_used += needed;
        total_gain += gain;
    }

    scratch.gt_children.clear();
    scratch.gt_children.resize(size, 0);
    for &tile in &scratch.gt_reachable {
        if scratch.gt_selected[tile] && scratch.gt_parent[tile] != INF {
            scratch.gt_children[scratch.gt_parent[tile]] += 1;
        }
    }

    // Build full multi-branch deepest-first execution plan (up to MACRO_HORIZON steps)
    // so rollouts evaluate the ACTUAL consolidated stack / city capture!
    let mut children_left = scratch.gt_children.clone();
    let mut done = vec![false; size];
    let mut sim_avail: Vec<i32> = (0..size).map(avail).collect();
    let mut plan: Vec<Attack> = Vec::with_capacity(MACRO_HORIZON);
    let target_cost = final_target.map(|t| view.armies[t]);

    while plan.len() < MACRO_HORIZON {
        if let (Some(target), Some(cost)) = (final_target, target_cost)
            && sim_avail[root] > cost
        {
            plan.push(Attack {
                start: root,
                end: target,
                half: false,
            });
            break;
        }
        let mut best_leaf: Option<(usize, i32, usize)> = None;
        for &tile in &scratch.gt_reachable {
            if scratch.gt_selected[tile] && !done[tile] && children_left[tile] == 0 {
                let a = sim_avail[tile];
                if a > 0 {
                    let key = (scratch.gt_depth[tile], a, tile);
                    if best_leaf.is_none_or(|best| key > best) {
                        best_leaf = Some(key);
                    }
                }
            }
        }
        let Some((_, _, leaf)) = best_leaf else {
            break;
        };
        let next = scratch.gt_parent[leaf];
        if next == INF {
            break;
        }
        let half = leaf == context.home && reserve > 1 && view.armies[leaf] >= 4;
        let attack = Attack {
            start: leaf,
            end: next,
            half,
        };
        if plan.is_empty()
            && leaf == context.home
            && leaves_home_lethal(
                view,
                context,
                &scratch.home_dist,
                &scratch.home_path_cost,
                attack,
            )
        {
            return None;
        }
        let moved = if half {
            (sim_avail[leaf] / 2).max(1)
        } else {
            sim_avail[leaf]
        };
        sim_avail[leaf] = (sim_avail[leaf] - moved).max(0);
        sim_avail[next] += moved;
        done[leaf] = true;
        children_left[next] = children_left[next].saturating_sub(1);
        plan.push(attack);
    }

    let first_move = *plan.first()?;
    Some((first_move, total_gain, plan))
}

#[expect(
    clippy::cast_precision_loss,
    reason = "armies and turn counts fit cleanly in f32"
)]
fn add_front_gather_candidate(view: &View, context: &Context, scratch: &mut SearchScratch) {
    let w = &context.weights.0;
    let size = context.size;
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
                scratch.goal_pot[tile] * 2.8 + front + army + keep_rally
            };
            score(a).total_cmp(&score(b))
        });
    let Some(root) = rally else {
        return;
    };

    let budget = usize::try_from(context.rem_to_farm.saturating_sub(8))
        .unwrap_or(10)
        .clamp(6, 14);
    let Some((attack, total_gain, plan)) =
        bounded_gather_tree(view, context, scratch, root, budget, None)
    else {
        return;
    };

    let concentration = max_stack as f32 / context.my_army.max(1) as f32;
    let scatter = if context.rem_to_farm > 12 {
        (0.40 - concentration).max(0.0) / 0.40
    } else {
        0.0
    };
    let lp = scratch.log_prob(context.width, context.size, attack);
    let progress = (scratch.goal_pot[attack.end] - scratch.goal_pot[attack.start]).max(0.0);
    let score = w[0] * (lp / 3.0)
        + w[19] * ((total_gain as f32).sqrt() / 4.0)
        + w[20] * scatter
        + w[1] * 0.5 * progress
        + w[2] * scratch.goal_pot[root];
    let mut node = make_synthetic_node(view, &scratch.goal_pot, attack, lp, total_gain, score);
    node.macro_plan = Some(plan);
    scratch.front_gather = Some(node.clone());
    upsert_candidate(&mut scratch.best_nodes, node);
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
    scratch: &mut SearchScratch,
) {
    if view.turn < 65 || context.nearest_enemy_home_dist <= 6 {
        return;
    }
    let w = &context.weights.0;
    let mut best_city: Option<(f32, usize, Option<usize>, i32)> = None;
    for city in 0..context.size {
        if !scratch.is_city[city] {
            continue;
        }
        let terrain = if matches!(view.terrain[city], Terrain::Fog | Terrain::FogObstacle) {
            observer.remembered_terrain(city)
        } else {
            view.terrain[city]
        };
        if matches!(terrain, Terrain::Player(_)) {
            continue;
        }
        let cost = if matches!(view.terrain[city], Terrain::Fog | Terrain::FogObstacle) {
            observer.remembered_army(city).max(40)
        } else {
            view.armies[city]
        };
        if cost > 52 {
            continue;
        }
        let remain = context.my_army - cost;
        if remain * 100 < context.opp_army * 56 {
            continue;
        }
        let d_home = scratch.home_dist[city];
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
    let opp_est = (opp_cities as f32).max(observer.inferred_enemy_cities());
    let urgency = if (my_cities as f32) < opp_est {
        1.25
    } else if context.my_army > context.opp_army + 15 {
        1.05
    } else if my_cities < 3 && view.turn >= 100 {
        0.95
    } else {
        return;
    };

    if let Some(anchor) = anchor {
        let Some((attack, total_gain, plan)) =
            bounded_gather_tree(view, context, scratch, anchor, 10, Some(city))
        else {
            return;
        };
        if total_gain <= cost + 2 {
            return;
        }
        let lp = scratch.log_prob(context.width, context.size, attack);
        let score = w[0] * (lp / 3.0) + w[21] * urgency + 0.3 * ((total_gain - cost) as f32).sqrt();
        let mut node = make_synthetic_node(view, &scratch.goal_pot, attack, lp, total_gain, score);
        node.macro_plan = Some(plan);
        scratch.city_gather = Some(node.clone());
        upsert_candidate(&mut scratch.best_nodes, node);
    } else {
        bfs_walkable(
            view,
            &scratch.walkable,
            city,
            &mut scratch.bfs_dist,
            &mut scratch.bfs_queue,
        );
        let reserve = home_soft_reserve(view, context);
        let stack = (0..context.size)
            .filter(|&t| {
                let keep = if t == context.home { reserve } else { 1 };
                view.terrain[t] == context.me
                    && view.armies[t] - keep > cost + 2
                    && scratch.bfs_dist[t] <= 6
            })
            .min_by_key(|&t| scratch.bfs_dist[t]);
        let Some(stack) = stack else {
            return;
        };
        let mut plan = Vec::with_capacity(MACRO_HORIZON);
        let mut cur = stack;
        while cur != city && plan.len() < MACRO_HORIZON {
            let Some(next) = view
                .grid
                .neighbors(cur)
                .filter(|&n| {
                    !matches!(view.terrain[n], Terrain::Mountain | Terrain::FogObstacle)
                        && scratch.bfs_dist[n] < scratch.bfs_dist[cur]
                })
                .min_by_key(|&n| scratch.bfs_dist[n])
            else {
                break;
            };
            plan.push(Attack {
                start: cur,
                end: next,
                half: false,
            });
            cur = next;
        }
        let Some(&attack) = plan.first() else {
            return;
        };
        if stack == context.home
            && leaves_home_lethal(
                view,
                context,
                &scratch.home_dist,
                &scratch.home_path_cost,
                attack,
            )
        {
            return;
        }
        let lp = scratch.log_prob(context.width, context.size, attack);
        let score = w[0] * (lp / 3.0) + w[21] * urgency * 0.9;
        let mut node = make_synthetic_node(
            view,
            &scratch.goal_pot,
            attack,
            lp,
            view.armies[stack],
            score,
        );
        node.macro_plan = Some(plan);
        scratch.city_gather = Some(node.clone());
        upsert_candidate(&mut scratch.best_nodes, node);
    }
}

#[expect(clippy::cast_precision_loss, reason = "armies fit cleanly in f32")]
fn add_home_defense_gather_candidate(view: &View, context: &Context, scratch: &mut SearchScratch) {
    if context.nearest_enemy_home_dist > 6 {
        return;
    }
    let desired = (context.opp_army / 3).clamp(12, 55);
    if view.armies[context.home] >= desired {
        return;
    }
    let Some((attack, total_gain, plan)) =
        bounded_gather_tree(view, context, scratch, context.home, 6, None)
    else {
        return;
    };
    let w = &context.weights.0;
    let lp = scratch.log_prob(context.width, context.size, attack);
    let deficit = (desired - view.armies[context.home]) as f32;
    let urgency = (deficit / desired.max(1) as f32).clamp(0.2, 1.2);
    let score = w[0] * (lp / 3.0) + w[22] * urgency + 0.4 * (total_gain as f32).sqrt();
    let mut node = make_synthetic_node(view, &scratch.goal_pot, attack, lp, total_gain, score);
    node.macro_plan = Some(plan);
    scratch.home_gather = Some(node.clone());
    upsert_candidate(&mut scratch.best_nodes, node);
}

/// Mobilizes a large backline stack (including surplus army on home) along the shortest walkable
/// path toward the highest `goal_pot` peak so mega-stacks do not sit idle far from the front.
#[expect(
    clippy::cast_precision_loss,
    reason = "armies and distances fit cleanly in f32"
)]
fn add_backline_mobilize_candidate(view: &View, context: &Context, scratch: &mut SearchScratch) {
    if view.turn < 80 {
        return;
    }
    let reserve = home_soft_reserve(view, context);
    let avail = |tile: usize| {
        let keep = if tile == context.home { reserve } else { 1 };
        (view.armies[tile] - keep).max(0)
    };
    let Some(goal) = context.enemy_home.or_else(|| {
        (0..context.size).max_by(|&a, &b| scratch.goal_pot[a].total_cmp(&scratch.goal_pot[b]))
    }) else {
        return;
    };
    bfs_walkable(
        view,
        &scratch.walkable,
        goal,
        &mut scratch.bfs_dist,
        &mut scratch.bfs_queue,
    );
    let min_army = (context.my_army / 6).clamp(18, 80);
    let Some(start) = (0..context.size)
        .filter(|&t| {
            view.terrain[t] == context.me
                && avail(t) >= min_army
                && scratch.bfs_dist[t] >= 7
                && scratch.bfs_dist[t] < INF
        })
        .max_by_key(|&t| avail(t))
    else {
        return;
    };
    let mut plan = Vec::with_capacity(MACRO_HORIZON);
    let mut cur = start;
    let first_half = start == context.home && reserve > 1 && view.armies[start] >= 4;
    while cur != goal && plan.len() < MACRO_HORIZON {
        let Some(next) = view
            .grid
            .neighbors(cur)
            .filter(|&n| scratch.walkable[n] && scratch.bfs_dist[n] < scratch.bfs_dist[cur])
            .min_by_key(|&n| {
                (
                    scratch.bfs_dist[n],
                    usize::from(view.terrain[n] != context.me),
                )
            })
        else {
            break;
        };
        let half = plan.is_empty() && first_half;
        let step = Attack {
            start: cur,
            end: next,
            half,
        };
        if plan.is_empty()
            && cur == context.home
            && leaves_home_lethal(
                view,
                context,
                &scratch.home_dist,
                &scratch.home_path_cost,
                step,
            )
        {
            return;
        }
        plan.push(step);
        cur = next;
    }
    let Some(&attack) = plan.first() else {
        return;
    };
    let lp = scratch.log_prob(context.width, context.size, attack);
    let w = &context.weights.0;
    let stack = avail(start);
    let score = w[0] * (lp / 3.0)
        + w[19] * ((stack as f32).sqrt() / 4.0)
        + w[1] * (scratch.goal_pot[cur] - scratch.goal_pot[start]).max(0.0);
    let mut node = make_synthetic_node(view, &scratch.goal_pot, attack, lp, stack, score);
    node.macro_plan = Some(plan);
    scratch.backline_mobilize = Some(node.clone());
    upsert_candidate(&mut scratch.best_nodes, node);
}

fn make_synthetic_node(
    view: &View,
    goal_pot: &[f32],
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
        first_slot: u16::MAX,
        tile: attack.end,
        army: moving + view.armies[attack.end],
        start_army: moving,
        visited,
        len: 2,
        macro_plan: None,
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
        start_goal_pot: goal_pot[attack.start],
        max_goal_pot: goal_pot[attack.end],
        continues_stack: false,
        backtrack: false,
        score,
    }
}

fn count_cities(view: &View, observer: &Observer, me: Terrain, enemy: Terrain) -> (usize, usize) {
    let mut mine = 0;
    let mut theirs = 0;
    for tile in 0..view.grid.size() {
        if !observer.is_known_city(tile) && !view.cities.contains(&tile) {
            continue;
        }
        let terrain = if matches!(view.terrain[tile], Terrain::Fog | Terrain::FogObstacle) {
            observer.remembered_terrain(tile)
        } else {
            view.terrain[tile]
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

#[expect(
    clippy::too_many_lines,
    reason = "beam search reuses scratch buffers in one tight loop"
)]
fn beam_search(view: &View, observer: &Observer, context: &Context, scratch: &mut SearchScratch) {
    let size = context.size;
    scratch.current.clear();
    scratch.best_nodes.clear();
    scratch.fog_reveal_cache.clear();
    scratch.fog_reveal_cache.resize(size, -1.0);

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
                let home_unsafe = start == context.home
                    && leaves_home_lethal(
                        view,
                        context,
                        &scratch.home_dist,
                        &scratch.home_path_cost,
                        first_move,
                    );
                let first_log_p = scratch.log_prob(context.width, size, first_move);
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
                    first_slot: 0,
                    tile: start,
                    army: moving + 1,
                    start_army: moving,
                    visited,
                    len: 1,
                    macro_plan: None,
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
                    start_goal_pot: scratch.goal_pot[start],
                    max_goal_pot: scratch.goal_pot[start],
                    continues_stack,
                    backtrack,
                    score: f32::NEG_INFINITY,
                };
                if let Some(mut next_node) = step_node(
                    view,
                    observer,
                    context,
                    &scratch.is_city,
                    &scratch.p_gen,
                    &scratch.p_enemy,
                    &scratch.goal_pot,
                    &scratch.threat_path,
                    &mut scratch.fog_reveal_cache,
                    seed,
                    end,
                    moving,
                ) {
                    let slot = u16::try_from(scratch.best_nodes.len()).unwrap_or(u16::MAX);
                    next_node.first_slot = slot;
                    scratch.best_nodes.push(next_node.clone());
                    scratch.current.push(next_node);
                }
            }
        }
    }

    let num_first = scratch.best_nodes.len();
    prune_layer(
        &mut scratch.current,
        &mut scratch.kept,
        &mut scratch.per_tile,
        &mut scratch.per_first,
        size,
        num_first,
        BEAM_WIDTH,
    );

    for _depth in 1..DEPTH {
        if scratch.current.is_empty() {
            break;
        }
        scratch.next_layer.clear();
        for index in 0..scratch.current.len() {
            let node = scratch.current[index].clone();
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
                if let Some(child) = step_node(
                    view,
                    observer,
                    context,
                    &scratch.is_city,
                    &scratch.p_gen,
                    &scratch.p_enemy,
                    &scratch.goal_pot,
                    &scratch.threat_path,
                    &mut scratch.fog_reveal_cache,
                    node.clone(),
                    next,
                    moving,
                ) {
                    let slot = usize::from(child.first_slot);
                    if child.score > scratch.best_nodes[slot].score {
                        scratch.best_nodes[slot] = child.clone();
                    }
                    scratch.next_layer.push(child);
                }
            }
        }
        prune_layer(
            &mut scratch.next_layer,
            &mut scratch.kept,
            &mut scratch.per_tile,
            &mut scratch.per_first,
            size,
            num_first,
            BEAM_WIDTH,
        );
        std::mem::swap(&mut scratch.current, &mut scratch.next_layer);
    }
}

fn prune_layer(
    layer: &mut Vec<BeamNode>,
    kept: &mut Vec<BeamNode>,
    per_tile: &mut Vec<u8>,
    per_first: &mut Vec<u8>,
    size: usize,
    num_first: usize,
    width: usize,
) {
    layer.sort_by(|a, b| b.score.total_cmp(&a.score));
    kept.clear();
    per_tile.clear();
    per_tile.resize(size, 0);
    per_first.clear();
    per_first.resize(num_first, 0);
    for node in layer.iter() {
        let tile_count = &mut per_tile[node.tile];
        let first_count = &mut per_first[usize::from(node.first_slot)];
        if *tile_count >= 2 || *first_count >= 4 {
            continue;
        }
        *tile_count += 1;
        *first_count += 1;
        kept.push(node.clone());
        if kept.len() >= width {
            break;
        }
    }
    std::mem::swap(layer, kept);
}

#[expect(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "army counts fit cleanly in f32; handles every terrain transition in one pass"
)]
fn step_node(
    view: &View,
    observer: &Observer,
    context: &Context,
    is_city: &[bool],
    p_gen: &[f32],
    p_enemy: &[f32],
    goal_pot: &[f32],
    threat_path: &[bool],
    fog_reveal_cache: &mut [f32],
    mut node: BeamNode,
    next: usize,
    moving: i32,
) -> Option<BeamNode> {
    let step_idx = node.depth() + 1;
    let terrain = view.terrain[next];

    // Attacks execute BEFORE recruit/farm growth on `view.turn`, so a strike landing on
    // `step_idx` faces only `growth(view.turn, step_idx - 1)`.
    if Some(next) == context.enemy_home {
        let def = view.armies[next] + growth(view.turn, step_idx - 1);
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
            && (next == context.home || threat_path[next])
            && step_idx <= threat.dist
            && moving >= threat.surplus
        {
            node.saved_home = true;
        }
    } else if terrain == context.enemy {
        let extra = if is_city[next] {
            growth(view.turn, step_idx - 1)
        } else {
            0
        };
        let def = view.armies[next] + extra;
        if moving > def {
            node.army = moving - def;
            node.enemy_tiles += 1;
            if is_city[next] {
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
        if is_city[next] {
            node.neutral_cities += 1;
        } else {
            node.empty_tiles += 1;
        }
        node.net_army_spent += def + 1;
    } else {
        let est_def = if observer.remembered_terrain(next) == context.enemy {
            observer.remembered_army(next).max(1)
        } else if p_enemy[next] > 0.35 {
            2
        } else {
            0
        };
        if moving <= est_def {
            return None;
        }
        node.army = moving - est_def;
        node.fog_enemy_exp += p_enemy[next];
        if p_enemy[next] < 0.5 {
            node.empty_tiles += 1;
        }
        node.net_army_spent += est_def + 1;
        let cached = fog_reveal_cache[next];
        let reveal = if cached >= 0.0 {
            cached
        } else {
            let sum: f32 = view
                .grid
                .surroundings(next)
                .filter(|&tile| !observer.is_seen(tile))
                .map(|tile| 0.15 + 6.0 * p_gen[tile])
                .sum();
            let capped = sum.min(2.5);
            fog_reveal_cache[next] = capped;
            capped
        };
        node.fog_reveal += reveal;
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
    node.max_goal_pot = node.max_goal_pot.max(goal_pot[next]);
    node.score = score_node(&node, context, goal_pot);
    Some(node)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "counts and armies are small enough for f32"
)]
fn score_node(node: &BeamNode, context: &Context, goal_pot: &[f32]) -> f32 {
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
        + w[2] * goal_pot[node.tile]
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

#[expect(
    clippy::too_many_lines,
    reason = "populates reusable context scratch buffers in one sequential pass"
)]
fn build_context(
    view: &View,
    observer: &Observer,
    outputs: &[f32],
    thoughts: &Thoughts,
    weights: SearchWeights,
    scratch: &mut SearchScratch,
) -> Option<Context> {
    let me = Terrain::Player(u8::try_from(view.player).ok()?);
    let enemy = Terrain::Player(u8::from(view.player == 0));
    let home = view.generals.get(view.player).copied().flatten()?;
    let width = view.grid.width;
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

    scratch.is_city.clear();
    scratch
        .is_city
        .extend((0..size).map(|tile| observer.is_known_city(tile)));
    for &city in &view.cities {
        scratch.is_city[city] = true;
    }

    let answer = Answer::new(outputs);
    let enemy_home = observer.enemy_home();
    scratch.p_gen.clear();
    scratch.p_gen.resize(size, 0.0);
    if let Some(target) = enemy_home {
        scratch.p_gen[target] = 1.0;
    } else if thoughts.general.len() == size {
        scratch.p_gen.copy_from_slice(&thoughts.general);
    }

    scratch.p_enemy.clear();
    scratch.p_enemy.resize(size, 0.0);
    scratch.p_enemy_army.clear();
    scratch.p_enemy_army.resize(size, 0.0);
    for tile in 0..size {
        if view.terrain[tile] == enemy {
            scratch.p_enemy[tile] = 1.0;
            #[expect(clippy::cast_precision_loss, reason = "armies fit f32")]
            {
                scratch.p_enemy_army[tile] = view.armies[tile] as f32;
            }
        } else if view.terrain[tile] == Terrain::Fog {
            let slot = observer.frame().slot(tile);
            let prob = sigmoid(answer.enemy_land(slot));
            scratch.p_enemy[tile] = if observer.remembered_terrain(tile) == enemy {
                prob.max(0.75)
            } else {
                prob
            };
            let patch_log = answer.enemy_army_patch(slot / CELLS).clamp(0.0, 1.5);
            let patch_army = (patch_log * 8.0).exp_m1();
            scratch.p_enemy_army[tile] = (patch_army / 3.0).clamp(1.0, 5000.0);
        }
    }

    scratch.walkable.clear();
    scratch.walkable.extend((0..size).map(|tile| {
        let terrain = view.terrain[tile];
        if matches!(terrain, Terrain::Mountain | Terrain::FogObstacle) {
            return false;
        }
        let neutral_city = scratch.is_city[tile]
            && !matches!(terrain, Terrain::Player(_))
            && !matches!(observer.remembered_terrain(tile), Terrain::Player(_));
        !neutral_city
    }));

    build_goal_potential(view, enemy_home, scratch);
    let (nearest_enemy_home_dist, has_nearby_enemy) =
        build_home_map(view, observer, home, enemy, scratch);
    let threat = if has_nearby_enemy {
        detect_threat(
            view,
            home,
            enemy,
            &scratch.home_dist,
            &scratch.home_path_cost,
        )
    } else {
        None
    };
    scratch.threat_path.clear();
    if let Some(threat) = threat {
        scratch.threat_path.resize(size, false);
        let mut cursor = threat.tile;
        while cursor != home && cursor < size {
            scratch.threat_path[cursor] = true;
            cursor = scratch.toward_home[cursor];
        }
    }

    let rem_to_farm = 50 - (view.turn % 50);

    Some(Context {
        width,
        size,
        me,
        enemy,
        home,
        enemy_home,
        my_army,
        opp_army,
        my_land,
        opp_land,
        nearest_enemy_home_dist,
        has_nearby_enemy,
        threat,
        rem_to_farm,
        last_move: observer.last_move(),
        weights,
    })
}

#[expect(
    clippy::cast_precision_loss,
    reason = "board distances fit cleanly in f32"
)]
fn build_goal_potential(view: &View, enemy_home: Option<usize>, scratch: &mut SearchScratch) {
    let size = view.grid.size();
    let mut peaks = [(0_usize, 0.0_f32); 3];
    let mut peak_len = 0_usize;
    if let Some(home) = enemy_home {
        peaks[0] = (home, 1.0);
        peak_len = 1;
    } else {
        for (tile, &prob) in scratch.p_gen.iter().enumerate() {
            if prob <= 0.005 {
                continue;
            }
            let mut pos = peak_len;
            while pos > 0 && prob > peaks[pos - 1].1 {
                if pos < 3 {
                    peaks[pos] = peaks[pos - 1];
                }
                pos -= 1;
            }
            if pos < 3 {
                peaks[pos] = (tile, prob);
                if peak_len < 3 {
                    peak_len += 1;
                }
            }
        }
        let sum: f32 = peaks[..peak_len].iter().map(|&(_, p)| p).sum();
        if sum > 0.0 {
            for peak in &mut peaks[..peak_len] {
                peak.1 /= sum;
            }
        } else {
            peak_len = 0;
        }
    }

    scratch.goal_pot.clear();
    scratch.goal_pot.resize(size, 0.0);
    for &(peak, weight) in &peaks[..peak_len] {
        bfs_walkable(
            view,
            &scratch.walkable,
            peak,
            &mut scratch.bfs_dist,
            &mut scratch.bfs_queue,
        );
        for tile in 0..size {
            let d = scratch.bfs_dist[tile];
            if d < INF {
                scratch.goal_pot[tile] += weight / (1.0 + d as f32 / 5.0);
            }
        }
    }
}

fn bfs_walkable(
    view: &View,
    walkable: &[bool],
    start: usize,
    dist: &mut Vec<usize>,
    queue: &mut Vec<usize>,
) {
    let size = view.grid.size();
    dist.clear();
    dist.resize(size, INF);
    queue.clear();
    dist[start] = 0;
    queue.push(start);
    let mut head = 0;
    while head < queue.len() {
        let tile = queue[head];
        head += 1;
        let next_d = dist[tile] + 1;
        for next in view.grid.neighbors(tile) {
            if dist[next] != INF || !walkable[next] {
                continue;
            }
            dist[next] = next_d;
            queue.push(next);
        }
    }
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

fn defend_dist(view: &View) -> usize {
    MAX_DEFEND_DIST.min((view.grid.width.min(view.grid.height) / 2).max(2))
}

fn build_home_map(
    view: &View,
    observer: &Observer,
    home: usize,
    enemy: Terrain,
    scratch: &mut SearchScratch,
) -> (usize, bool) {
    let size = view.grid.size();
    let max_d = defend_dist(view);
    scratch.home_dist.clear();
    scratch.home_dist.resize(size, INF);
    scratch.toward_home.clear();
    scratch.toward_home.resize(size, INF);
    scratch.bfs_queue.clear();
    scratch.home_dist[home] = 0;
    scratch.bfs_queue.push(home);
    let mut head = 0;
    while head < scratch.bfs_queue.len() {
        let tile = scratch.bfs_queue[head];
        head += 1;
        let d = scratch.home_dist[tile];
        if d >= max_d {
            continue;
        }
        for next in view.grid.neighbors(tile) {
            if scratch.home_dist[next] != INF || !is_remembered_passable(view, observer, next) {
                continue;
            }
            scratch.home_dist[next] = d + 1;
            scratch.toward_home[next] = tile;
            scratch.bfs_queue.push(next);
        }
    }

    let mut nearest_enemy_home_dist = INF;
    let mut has_nearby_enemy = false;
    for tile in 0..size {
        let d = scratch.home_dist[tile];
        if d == INF {
            continue;
        }
        if view.terrain[tile] == enemy {
            if d < nearest_enemy_home_dist {
                nearest_enemy_home_dist = d;
            }
            if d <= max_d && view.armies[tile] >= 2 {
                has_nearby_enemy = true;
            }
        } else if observer.remembered_terrain(tile) == enemy && d < nearest_enemy_home_dist {
            nearest_enemy_home_dist = d;
        }
    }

    if !has_nearby_enemy {
        return (nearest_enemy_home_dist, false);
    }

    scratch.home_path_cost.clear();
    scratch.home_path_cost.resize(size, i32::MAX);
    scratch.heap.clear();
    scratch.home_path_cost[home] = 0;
    scratch.heap.push((Reverse(0), home));
    while let Some((Reverse(cost), tile)) = scratch.heap.pop() {
        if cost > scratch.home_path_cost[tile] || scratch.home_dist[tile] >= max_d {
            continue;
        }
        let step_cost = if tile == home || view.terrain[tile] == enemy {
            0
        } else {
            view.armies[tile] + 1
        };
        let next_cost = cost.saturating_add(step_cost);
        for next in view.grid.neighbors(tile) {
            if scratch.home_dist[next] > max_d || !is_remembered_passable(view, observer, next) {
                continue;
            }
            if next_cost < scratch.home_path_cost[next] {
                scratch.home_path_cost[next] = next_cost;
                scratch.heap.push((Reverse(next_cost), next));
            }
        }
    }
    (nearest_enemy_home_dist, true)
}

fn detect_threat(
    view: &View,
    home: usize,
    enemy: Terrain,
    home_dist: &[usize],
    home_path_cost: &[i32],
) -> Option<Threat> {
    let max_d = defend_dist(view);
    let mut worst: Option<Threat> = None;
    for tile in 0..view.grid.size() {
        if view.terrain[tile] != enemy || home_dist[tile] > max_d || view.armies[tile] < 2 {
            continue;
        }
        let d = home_dist[tile];
        let defense = view.armies[home] + growth(view.turn, d.saturating_sub(1));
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

fn leaves_home_lethal(
    view: &View,
    context: &Context,
    home_dist: &[usize],
    home_path_cost: &[i32],
    attack: Attack,
) -> bool {
    if !context.has_nearby_enemy {
        return false;
    }
    let moving = if attack.half {
        view.armies[context.home] / 2
    } else {
        view.armies[context.home] - 1
    };
    let remaining = view.armies[context.home] - moving;
    let max_d = defend_dist(view);
    for tile in 0..context.size {
        if view.terrain[tile] != context.enemy || home_dist[tile] > max_d || view.armies[tile] < 2 {
            continue;
        }
        let enemy_army = if tile == attack.end {
            if moving > view.armies[tile] {
                continue;
            }
            view.armies[tile] - moving
        } else {
            view.armies[tile]
        };
        if enemy_army < 2 {
            continue;
        }
        let d = home_dist[tile];
        let defense = remaining + growth(view.turn, d.saturating_sub(1));
        if (enemy_army - 1) - home_path_cost[tile] > defense {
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

fn sigmoid(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use shuai_sim::prelude::{Bot, Game, Setup, random_map};

    use super::*;
    use crate::{Frame, OUTPUTS, Shape, Shuai, TOKENS};

    fn tiny_network(seed: u64) -> Arc<Network> {
        let shape = Shape {
            width: 32,
            layers: 1,
            heads: 2,
            hidden: 64,
            dynamics: 0,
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
        let config = SearchConfig {
            simulations: 16,
            batch_size: 4,
            ..SearchConfig::default()
        };
        let play_12 = |setup: &Setup| {
            let mut game = Game::new(setup).unwrap();
            let mut bot = Shuai::search(Arc::clone(&network)).with_search_config(config);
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
                &thoughts,
                SearchConfig::default(),
                &|| false,
            ),
            Some(kill)
        );
    }

    #[test]
    fn search_respects_deadline_callback_and_simulation_budget() {
        #[derive(Debug)]
        struct CountingEval {
            inner: Arc<Network>,
            calls: AtomicUsize,
        }
        impl Evaluator for CountingEval {
            fn forward(&self, inputs: &[f32]) -> Vec<f32> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.forward(inputs)
            }
            fn forward_grid_batch(
                &self,
                inputs: &[f32],
                count: usize,
                token_rows: usize,
                token_cols: usize,
            ) -> Vec<f32> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner
                    .forward_grid_batch(inputs, count, token_rows, token_cols)
            }
        }

        let setup = random_map(&[1, 2], 7);
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..16 {
            game.tick();
        }
        let view = game.view(0, false);
        let net = tiny_network(5);

        let eval_zero = Arc::new(CountingEval {
            inner: Arc::clone(&net),
            calls: AtomicUsize::new(0),
        });
        let mut bot_zero = Shuai::search(Arc::clone(&net))
            .with_evaluator(eval_zero.clone())
            .with_search_config(SearchConfig {
                simulations: 0,
                ..SearchConfig::default()
            });
        let _ = bot_zero.decide(&view);
        assert_eq!(eval_zero.calls.load(Ordering::Relaxed), 1);

        let eval_stop = Arc::new(CountingEval {
            inner: Arc::clone(&net),
            calls: AtomicUsize::new(0),
        });
        let mut bot_stop = Shuai::search(Arc::clone(&net))
            .with_evaluator(eval_stop.clone())
            .with_search_config(SearchConfig {
                simulations: 64,
                batch_size: 4,
                ..SearchConfig::default()
            });
        let _ = bot_stop.decide_with_deadline(&view, &|| true);
        // Immediate deadline stop runs only the root evaluation.
        assert_eq!(eval_stop.calls.load(Ordering::Relaxed), 1);

        let eval_full = Arc::new(CountingEval {
            inner: Arc::clone(&net),
            calls: AtomicUsize::new(0),
        });
        let mut bot_full = Shuai::search(Arc::clone(&net))
            .with_evaluator(eval_full.clone())
            .with_search_config(SearchConfig {
                simulations: 16,
                batch_size: 4,
                ..SearchConfig::default()
            });
        let _ = bot_full.decide(&view);
        assert!(eval_full.calls.load(Ordering::Relaxed) >= 2);
    }

    #[test]
    fn rank_candidates_breaks_exact_score_ties_deterministically() {
        let setup: Setup = ". . . . .\n. . . . .\n. . A . .\n. . . . .\n. . . . B"
            .parse()
            .unwrap();
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..10 {
            game.tick();
        }
        let view = game.view(0, false);
        let observer = Observer::new(&view, Frame::new(view.grid).unwrap()).unwrap();
        let outputs = vec![0.0; TOKENS * OUTPUTS];
        let thoughts = Thoughts {
            win: 0.5,
            general: vec![0.0; view.grid.size()],
            moves: Vec::new(),
        };
        let first = rank_candidates(&view, &observer, &outputs, &thoughts, None);
        assert!(first.len() >= 4);
        for _ in 0..8 {
            assert_eq!(
                rank_candidates(&view, &observer, &outputs, &thoughts, None),
                first
            );
        }
        for pair in first.windows(2) {
            if pair[0].1.to_bits() == pair[1].1.to_bits() {
                assert!(attack_key(pair[0].0) <= attack_key(pair[1].0));
            }
        }
    }

    #[test]
    fn beam_search_finds_adjacent_general_kill_on_odd_pre_farm_turn() {
        let setup: Setup = "A . B".parse().unwrap();
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..49 {
            game.tick();
        }
        let mut view = game.view(0, false);
        assert_eq!(view.turn, 49);
        view.terrain[1] = Terrain::Player(0);
        view.armies[1] = 8; // moving = 7
        view.terrain[2] = Terrain::Player(1);
        view.armies[2] = 5; // margin = +2; growth(49, 1) was +2 and falsely rejected this kill
        view.generals[1] = Some(2);
        let observer = Observer::new(&view, Frame::new(view.grid).unwrap()).unwrap();
        let outputs = vec![0.0; TOKENS * OUTPUTS];
        let thoughts = Thoughts {
            win: 0.5,
            general: vec![0.0, 0.0, 1.0],
            moves: Vec::new(),
        };
        let mut rng = fastrand::Rng::with_seed(1);
        let cands =
            propose_selfplay_candidates(&view, &observer, &outputs, &thoughts, 6, 8, &mut rng);
        assert_eq!(cands.len(), 1);
        assert_eq!(
            cands[0].attack,
            Some(Attack {
                start: 1,
                end: 2,
                half: false,
            })
        );
        assert_eq!(cands[0].terminal, Some(1.0));
    }

    #[test]
    fn enemy_reply_advances_visible_stack_through_empty_tile_toward_home() {
        let setup: Setup = "A . B".parse().unwrap();
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..10 {
            game.tick();
        }
        let mut view = game.view(0, false);
        view.armies[0] = 5;
        view.terrain[1] = Terrain::Empty;
        view.armies[1] = 0;
        view.terrain[2] = Terrain::Player(1);
        view.armies[2] = 20;
        let observer = Observer::new(&view, Frame::new(view.grid).unwrap()).unwrap();
        let outputs = vec![0.0; TOKENS * OUTPUTS];
        let thoughts = Thoughts {
            win: 0.5,
            general: vec![0.0, 0.0, 1.0],
            moves: Vec::new(),
        };
        let mut scratch = SearchScratch::default();
        let ctx = build_context(
            &view,
            &observer,
            &outputs,
            &thoughts,
            SearchWeights::default(),
            &mut scratch,
        )
        .unwrap();
        let reply = apply_visible_enemy_reply(&mut view, &ctx, &scratch.is_city, None);
        assert_eq!(reply, EnemyReply::Captured);
        assert_eq!(view.terrain[1], Terrain::Player(1));
        assert_eq!(view.armies[1], 19);
    }

    #[test]
    fn failed_home_counterattack_is_flagged_lethal_while_killing_counterattack_is_safe() {
        let setup: Setup = "A . . B\n. . . .\n. . . .".parse().unwrap();
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..10 {
            game.tick();
        }
        let mut view = game.view(0, false);
        view.armies[0] = 10;
        view.terrain[1] = Terrain::Player(1);
        view.armies[1] = 20;
        let observer = Observer::new(&view, Frame::new(view.grid).unwrap()).unwrap();
        let outputs = vec![0.0; TOKENS * OUTPUTS];
        let thoughts = Thoughts {
            win: 0.5,
            general: vec![0.0; view.grid.size()],
            moves: Vec::new(),
        };
        let mut scratch = SearchScratch::default();
        let ctx = build_context(
            &view,
            &observer,
            &outputs,
            &thoughts,
            SearchWeights::default(),
            &mut scratch,
        )
        .unwrap();
        let suicide = Attack {
            start: 0,
            end: 1,
            half: false,
        };
        assert!(leaves_home_lethal(
            &view,
            &ctx,
            &scratch.home_dist,
            &scratch.home_path_cost,
            suicide,
        ));

        view.armies[0] = 25;
        let ctx2 = build_context(
            &view,
            &observer,
            &outputs,
            &thoughts,
            SearchWeights::default(),
            &mut scratch,
        )
        .unwrap();
        assert!(!leaves_home_lethal(
            &view,
            &ctx2,
            &scratch.home_dist,
            &scratch.home_path_cost,
            suicide,
        ));
    }

    #[test]
    fn tiny_board_defend_dist_scales_and_visible_three_step_kill_bypasses() {
        let setup: Setup =
            "A . . . . .\n. . . . . .\n. . . . . .\n. . . . . .\n. . . . . .\n. . . . . B"
                .parse()
                .unwrap();
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..10 {
            game.tick();
        }
        let view = game.view(0, false);
        assert_eq!(defend_dist(&view), 3);

        // Visible 3-step deterministic kill should bypass immediately in self-play.
        let mut view_kill = view;
        view_kill.terrain[1] = Terrain::Player(0);
        view_kill.armies[1] = 30;
        view_kill.terrain[2] = Terrain::Player(0);
        view_kill.armies[2] = 1;
        view_kill.terrain[3] = Terrain::Player(0);
        view_kill.armies[3] = 1;
        view_kill.terrain[4] = Terrain::Player(1);
        view_kill.armies[4] = 5;
        view_kill.generals[1] = Some(4);
        let observer = Observer::new(&view_kill, Frame::new(view_kill.grid).unwrap()).unwrap();
        let outputs = vec![0.0; TOKENS * OUTPUTS];
        let mut general = vec![0.0; view_kill.grid.size()];
        general[4] = 1.0;
        let thoughts = Thoughts {
            win: 0.5,
            general,
            moves: Vec::new(),
        };
        let mut rng = fastrand::Rng::with_seed(9);
        let cands =
            propose_selfplay_candidates(&view_kill, &observer, &outputs, &thoughts, 6, 8, &mut rng);
        assert_eq!(cands.len(), 1);
        assert_eq!(
            cands[0].attack,
            Some(Attack {
                start: 1,
                end: 2,
                half: false,
            })
        );
        assert_eq!(cands[0].terminal, Some(1.0));
    }
}
