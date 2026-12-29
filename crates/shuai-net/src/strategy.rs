//! Neural-belief-guided macro and tactical engine for 1v1 matches.
//!
//! Combines exact graph algorithms (perimeter expansion, deepest-first gather trees,
//! committed attack waves, city timing, and round-end land sweeps) with the neural network's
//! hidden-general belief map. Uses only legal observations in [`View`] and [`Observer`].

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use shuai_sim::prelude::{Attack, Terrain, View};

use crate::{Observer, Plan, Thoughts, is_safe_move};

pub(crate) const INF: usize = usize::MAX / 4;

/// How the strategy balances land, safety and attacks.
///
/// Each number scales one habit and 1 keeps it as it is, except for `watch`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Style {
    /// The army to gather before an attack.
    pub patience: f32,
    /// The army that stays at the general.
    pub caution: f32,
    /// The turns of each round spent on taking land.
    pub growth: f32,
    /// The moves that one gathering may take.
    pub reach: f32,
    /// How early a neutral city is worth its army. 0 never takes one.
    pub cities: f32,
    /// Moves between the general and a visible army that calls the own armies home. 0 leaves
    /// defense to [`tactical_move`](crate::tactical_move).
    pub watch: f32,
    /// Moves of one long gathering in each round, before a strike with all of it. 0 never
    /// gathers for that long.
    pub strike: f32,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            patience: 1.0,
            caution: 1.0,
            growth: 1.0,
            reach: 1.0,
            cities: 1.0,
            watch: 0.0,
            strike: 0.0,
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "armies and turns are small"
)]
#[expect(clippy::cast_precision_loss, reason = "armies and turns are small")]
fn scale(number: i32, by: f32) -> i32 {
    (number as f32 * by).round() as i32
}

/// Serializable snapshot of a [`Strategy`]'s style and sticky state.
#[derive(Debug, Clone, PartialEq)]
pub struct StrategySnapshot {
    pub style: Style,
    pub attack_tile: Option<usize>,
    pub city_target: Option<usize>,
    pub rally_tile: Option<usize>,
    pub gathering: Option<(Vec<Attack>, usize, usize)>,
}

/// Sticky macro state across turns so attack waves and city takes never oscillate.
#[derive(Debug, Default, Clone)]
pub struct Strategy {
    /// Active army stack currently marching on an attack wave.
    attack_tile: Option<usize>,
    /// Target city currently being gathered for or marched toward.
    city_target: Option<usize>,
    /// Cached rally tile for the current gather phase.
    rally_tile: Option<usize>,
    /// The long gathering under way, and the tile that it ends on.
    gathering: Option<(Plan, usize)>,
    style: Style,
}

impl Strategy {
    /// Starts a game in another style.
    #[must_use]
    pub fn new(style: Style) -> Self {
        Self {
            style,
            ..Self::default()
        }
    }

    /// Captures the strategy's full style and sticky state for exact checkpoint recovery.
    #[must_use]
    pub fn snapshot(&self) -> StrategySnapshot {
        StrategySnapshot {
            style: self.style,
            attack_tile: self.attack_tile,
            city_target: self.city_target,
            rally_tile: self.rally_tile,
            gathering: self.gathering.as_ref().map(|(plan, target)| {
                let (steps, next) = plan.parts();
                (steps.to_vec(), next, *target)
            }),
        }
    }

    /// Restores a strategy from a previously captured [`StrategySnapshot`].
    #[must_use]
    pub fn from_snapshot(snapshot: StrategySnapshot) -> Self {
        Self {
            style: snapshot.style,
            attack_tile: snapshot.attack_tile,
            city_target: snapshot.city_target,
            rally_tile: snapshot.rally_tile,
            gathering: snapshot.gathering.and_then(|(steps, next, target)| {
                Plan::from_parts(steps, next).map(|plan| (plan, target))
            }),
        }
    }

    /// Clears sticky state before another game.
    pub fn reset(&mut self) {
        self.attack_tile = None;
        self.city_target = None;
        self.rally_tile = None;
        self.gathering = None;
    }

    /// Decides a move, or takes the network's favorite safe one if no rule applies.
    #[must_use]
    pub fn choose(
        &mut self,
        view: &View,
        observer: &Observer,
        thoughts: &Thoughts,
    ) -> Option<Attack> {
        self.decide(view, observer, Some(thoughts)).or_else(|| {
            (thoughts.moves.iter())
                .find(|&&(candidate, _)| is_safe_move(view, candidate))
                .or_else(|| thoughts.moves.first())
                .and_then(|&(candidate, _)| candidate)
        })
    }

    /// Decides the next strategic/tactical move from legal observations and neural beliefs.
    #[expect(clippy::too_many_lines, reason = "lists the rules in order")]
    #[must_use]
    pub fn decide(
        &mut self,
        view: &View,
        observer: &Observer,
        thoughts: Option<&Thoughts>,
    ) -> Option<Attack> {
        if view.generals.len() != 2 {
            return None;
        }
        let me = Terrain::Player(u8::try_from(view.player).ok()?);
        let enemy = Terrain::Player(u8::from(view.player == 0));
        let home = view.generals[view.player]?;

        let scores = read_scores(view);
        let target = pick_enemy_target(view, observer, thoughts, home, enemy);
        let dist_home = bfs_distances(view, observer, &[home], true);
        let dist_target = bfs_distances(view, observer, &[target], true);
        let reserve = compute_home_reserve(view, observer, enemy, scores.opp_army, &dist_home);
        let reserve = scale(reserve, self.style.caution).max(1);

        // 1. Always take an adjacent enemy city or wipe a large adjacent enemy army.
        if let Some(attack) = adjacent_snipe(view, me, enemy, &dist_home)
            && is_safe_move(view, Some(attack))
        {
            self.attack_tile = Some(attack.end);
            return Some(attack);
        }

        if let Some(attack) = self.guard(view, me, enemy, home, &dist_home) {
            return Some(attack);
        }

        if let Some(attack) =
            self.gather_everything(view, observer, me, home, reserve, scores, &dist_target)
        {
            return Some(attack);
        }

        // 2. Continue an active committed attack wave until depleted or blocked.
        if let Some(attack) = self.continue_attack_wave(
            view,
            observer,
            target,
            me,
            enemy,
            home,
            reserve,
            &dist_target,
        ) {
            return Some(attack);
        }

        // 3. Early post-farm free perimeter expansion (turns 0..14 mod 50) when no enemy is close
        //    to our general: converts freshly-grown 2-army border tiles into 1-turn land gains.
        let expand = |early| {
            expand_perimeter(
                view,
                observer,
                me,
                enemy,
                home,
                reserve,
                &dist_target,
                early,
            )
            .filter(|&attack| is_safe_move(view, Some(attack)))
        };
        let phase = view.turn % 50;
        let rem = 50 - phase;
        let growth = self.style.growth;
        let turns = |number| scale(number, growth).unsigned_abs();
        let enemy_near = nearest_enemy_dist(view, observer, enemy, &dist_home) <= 7;
        if phase < turns(14)
            && !enemy_near
            && let Some(attack) = expand(true)
        {
            return Some(attack);
        }

        // 4. Launch a new committed attack wave once our largest stack crosses the threshold.
        if let Some(attack) = self.launch_attack_wave(
            view,
            observer,
            target,
            me,
            enemy,
            home,
            reserve,
            scores,
            &dist_target,
        ) {
            return Some(attack);
        }

        // 5. Economically profitable neutral city capture when safe and affordable.
        if view.turn >= 70
            && !enemy_near
            && let Some(attack) = self.try_capture_city(
                view,
                observer,
                me,
                enemy,
                home,
                reserve,
                scores,
                &dist_home,
                &dist_target,
            )
        {
            return Some(attack);
        }

        // 6. Round-end land sweep (last 14 turns before each 50-turn farm tick; longer if behind).
        let behind = scores.my_land + 3 < scores.opp_land;
        let sweep_window = turns(if behind { 20 } else { 14 });
        if rem <= sweep_window
            && let Some(attack) = expand(false)
        {
            return Some(attack);
        }

        // 7. Focused deepest-first gather into a sticky frontline rally tile toward `target`.
        if let Some(attack) = self.gather_for_strike(
            view,
            me,
            enemy,
            home,
            reserve,
            rem,
            &dist_target,
            &dist_home,
        ) {
            return Some(attack);
        }

        // 8. Fallback: expand any available tile toward the predicted enemy general.
        expand(false)
    }

    /// Follows a long gathering, or starts one when it can end with enough army.
    #[expect(
        clippy::too_many_arguments,
        reason = "uses scores, belief, and distance maps"
    )]
    fn gather_everything(
        &mut self,
        view: &View,
        observer: &Observer,
        me: Terrain,
        home: usize,
        reserve: i32,
        scores: Scores,
        dist_target: &[usize],
    ) -> Option<Attack> {
        let moves = usize::try_from(scale(1, self.style.strike)).unwrap_or(0);
        let starts = scale(14, self.style.growth).unsigned_abs().min(40);
        if self.gathering.is_none()
            && self.attack_tile.is_none()
            && moves > 0
            && view.turn >= 50
            && (starts..starts + 6).contains(&(view.turn % 50))
        {
            let (plan, root, army) =
                crate::plan::gathering(view, me, home, dist_target, moves, reserve)?;
            let needed = launch_threshold(scores.my_army, scores.opp_army, view.turn);
            if army >= scale(needed, self.style.patience) {
                self.gathering = Some((plan, root));
            }
        }
        let (plan, root) = self.gathering.as_mut()?;
        let step = (plan.step(observer)).filter(|&step| is_safe_move(view, Some(step)));
        if step.is_none() {
            // The wave takes over with everything that arrived.
            self.attack_tile = Some(*root);
            self.gathering = None;
        }
        step
    }

    /// Gathers at the general while a visible army that could take it walks there.
    fn guard(
        &mut self,
        view: &View,
        me: Terrain,
        enemy: Terrain,
        home: usize,
        dist_home: &[usize],
    ) -> Option<Attack> {
        let arrives = |start: usize| {
            let mut army = view.armies[start] - 1;
            let mut tile = start;
            while dist_home[tile] > 1 {
                let cost = |next: usize| match view.terrain[next] {
                    terrain if terrain == enemy => 1 - view.armies[next],
                    _ => view.armies[next] + 1,
                };
                tile = (view.grid.neighbors(tile))
                    .filter(|&next| dist_home[next] < dist_home[tile])
                    .min_by_key(|&next| cost(next))?;
                army -= cost(tile);
            }
            let grown = i32::try_from(dist_home[start] / 2).unwrap_or(0);
            (army > view.armies[home] + grown).then_some(dist_home[start])
        };
        let watch = usize::try_from(scale(1, self.style.watch)).unwrap_or(0);
        let moves = (0..view.grid.size())
            .filter(|&tile| {
                view.terrain[tile] == enemy
                    && view.armies[tile] > view.armies[home] / 2
                    && (1..=watch).contains(&dist_home[tile])
            })
            .filter_map(arrives)
            .min()?;
        let attack = gather_tree_move(view, me, home, 1, home, moves)?;
        self.attack_tile = None;
        self.rally_tile = None;
        self.gathering = None;
        is_safe_move(view, Some(attack)).then_some(attack)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "uses board, belief, and distance maps"
    )]
    fn continue_attack_wave(
        &mut self,
        view: &View,
        observer: &Observer,
        target: usize,
        me: Terrain,
        enemy: Terrain,
        home: usize,
        reserve: i32,
        dist_target: &[usize],
    ) -> Option<Attack> {
        let tile = self.attack_tile?;
        let min_keep = if observer.enemy_home().is_some() {
            4
        } else {
            6
        };
        if view.terrain[tile] != me || available(view, tile, home, reserve) < min_keep {
            self.attack_tile = None;
            return None;
        }
        let attack = push_toward(view, observer, tile, target, me, enemy, dist_target)?;
        if !is_safe_move(view, Some(attack)) {
            self.attack_tile = None;
            return None;
        }
        self.attack_tile = Some(attack.end);
        self.rally_tile = None;
        Some(attack)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "evaluates launch threshold from macro state"
    )]
    fn launch_attack_wave(
        &mut self,
        view: &View,
        observer: &Observer,
        target: usize,
        me: Terrain,
        enemy: Terrain,
        home: usize,
        reserve: i32,
        scores: Scores,
        dist_target: &[usize],
    ) -> Option<Attack> {
        let size = view.grid.size();
        let biggest = (0..size)
            .filter(|&tile| view.terrain[tile] == me && available(view, tile, home, reserve) > 0)
            .max_by_key(|&tile| {
                (
                    available(view, tile, home, reserve),
                    Reverse(dist_target[tile]),
                )
            })?;
        let stack_army = available(view, biggest, home, reserve);
        let patience = self.style.patience;
        let threshold = scale(
            launch_threshold(scores.my_army, scores.opp_army, view.turn),
            patience,
        );
        let on_front = view
            .grid
            .neighbors(biggest)
            .any(|n| view.terrain[n] == enemy);
        let known_kill = observer.enemy_home().is_some() && stack_army >= 15;
        let ready = stack_army >= threshold
            || (on_front
                && stack_army >= scale(14, patience)
                && stack_army * 4 >= scale(scores.opp_army, patience).max(1))
            || (known_kill && dist_target[biggest] <= 12);
        if !ready {
            return None;
        }
        let attack = push_toward(view, observer, biggest, target, me, enemy, dist_target)?;
        if !is_safe_move(view, Some(attack)) {
            return None;
        }
        self.attack_tile = Some(attack.end);
        self.rally_tile = None;
        Some(attack)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "evaluates city ROI and gather affordability"
    )]
    fn try_capture_city(
        &mut self,
        view: &View,
        observer: &Observer,
        me: Terrain,
        enemy: Terrain,
        home: usize,
        reserve: i32,
        scores: Scores,
        dist_home: &[usize],
        dist_target: &[usize],
    ) -> Option<Attack> {
        let (my_cities, opp_cities) = count_cities(view, observer, me, enemy);
        // Clear stale city target if already captured by anyone or unaffordable.
        if let Some(city) = self.city_target
            && (matches!(view.terrain[city], Terrain::Player(_))
                || scores.my_army - view.armies[city] < (scores.opp_army * 55) / 100)
        {
            self.city_target = None;
        }

        let want_city = self.city_target.is_some()
            || my_cities < opp_cities
            || scale(scores.my_army - scores.opp_army, self.style.cities) > 20
            || (self.style.cities > 0.0
                && scale(115, 1.0 / self.style.cities).unsigned_abs() <= view.turn
                && scores.my_army >= scores.opp_army - 5
                && my_cities < 3);
        if !want_city {
            return None;
        }

        let city = self
            .city_target
            .or_else(|| pick_best_city(view, scores, dist_home, dist_target))?;
        let cost = view.armies[city];
        if cost > 52 || scores.my_army - cost < (scores.opp_army * 55) / 100 {
            self.city_target = None;
            return None;
        }

        // Capture immediately if an adjacent owned tile has enough army.
        for neighbor in view.grid.neighbors(city) {
            if view.terrain[neighbor] == me && available(view, neighbor, home, reserve) > cost {
                let attack = Attack {
                    start: neighbor,
                    end: city,
                    half: false,
                };
                if is_safe_move(view, Some(attack)) {
                    self.city_target = None;
                    return Some(attack);
                }
            }
        }

        // Otherwise gather into the best owned neighbor of `city` if reachable in <= 10 turns.
        let anchor = view
            .grid
            .neighbors(city)
            .filter(|&n| view.terrain[n] == me)
            .max_by_key(|&n| view.armies[n]);
        if let Some(anchor) = anchor {
            let total = gatherable_army(view, me, home, reserve, anchor, 10);
            if total > cost + 2
                && let Some(attack) = gather_tree_move(view, me, home, reserve, anchor, 10)
                && is_safe_move(view, Some(attack))
            {
                self.city_target = Some(city);
                return Some(attack);
            }
        } else {
            let dist_city = bfs_distances(view, observer, &[city], false);
            let stack = (0..view.grid.size())
                .filter(|&t| {
                    view.terrain[t] == me
                        && available(view, t, home, reserve) > cost + 2
                        && dist_city[t] <= 6
                })
                .min_by_key(|&t| dist_city[t]);
            if let Some(stack) = stack
                && let Some(attack) =
                    push_toward(view, observer, stack, city, me, enemy, &dist_city)
                && is_safe_move(view, Some(attack))
            {
                self.city_target = Some(city);
                return Some(attack);
            }
        }
        self.city_target = None;
        None
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "uses rally hysteresis and distance maps"
    )]
    fn gather_for_strike(
        &mut self,
        view: &View,
        me: Terrain,
        enemy: Terrain,
        home: usize,
        reserve: i32,
        rem: u32,
        dist_target: &[usize],
        dist_home: &[usize],
    ) -> Option<Attack> {
        let rally = self
            .rally_tile
            .filter(|&t| view.terrain[t] == me && dist_target[t] < INF)
            .or_else(|| {
                let picked =
                    pick_rally_tile(view, me, enemy, home, reserve, dist_target, dist_home);
                self.rally_tile = picked;
                picked
            })?;
        let budget = usize::try_from(rem.saturating_sub(10))
            .unwrap_or(10)
            .clamp(6, 18);
        let budget = usize::try_from(scale(i32::try_from(budget).unwrap_or(18), self.style.reach))
            .unwrap_or(budget)
            .max(1);
        let attack = gather_tree_move(view, me, home, reserve, rally, budget)?;
        is_safe_move(view, Some(attack)).then_some(attack)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Scores {
    my_army: i32,
    my_land: i32,
    pub(crate) opp_army: i32,
    opp_land: i32,
}

pub(crate) fn read_scores(view: &View) -> Scores {
    let mut scores = Scores {
        my_army: 0,
        my_land: 0,
        opp_army: 0,
        opp_land: 0,
    };
    for score in &view.scores {
        let army = i32::try_from(score.army).unwrap_or(i32::MAX);
        let land = i32::try_from(score.land).unwrap_or(i32::MAX);
        if score.player == view.player {
            scores.my_army = army;
            scores.my_land = land;
        } else {
            scores.opp_army = army;
            scores.opp_land = land;
        }
    }
    scores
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

pub(crate) fn available(view: &View, tile: usize, home: usize, home_reserve: i32) -> i32 {
    let keep = if tile == home { home_reserve } else { 1 };
    (view.armies[tile] - keep).max(0)
}

fn nearest_enemy_dist(
    view: &View,
    observer: &Observer,
    enemy: Terrain,
    dist_home: &[usize],
) -> usize {
    let mut nearest = INF;
    for tile in 0..view.grid.size() {
        if view.terrain[tile] == enemy || observer.remembered_terrain(tile) == enemy {
            nearest = nearest.min(dist_home[tile]);
        }
    }
    nearest
}

pub(crate) fn compute_home_reserve(
    view: &View,
    observer: &Observer,
    enemy: Terrain,
    opp_army: i32,
    dist_home: &[usize],
) -> i32 {
    if view.turn < 75 {
        return 1;
    }
    let nearest = nearest_enemy_dist(view, observer, enemy, dist_home);
    if nearest <= 5 {
        (opp_army / 3).clamp(12, 48)
    } else if nearest <= 9 {
        (opp_army / 5).clamp(6, 28)
    } else {
        (opp_army / 12).clamp(2, 10)
    }
}

fn launch_threshold(my_army: i32, opp_army: i32, turn: u32) -> i32 {
    if turn < 100 {
        (my_army * 38 / 100).clamp(16, 28)
    } else {
        let base = (opp_army * 36 / 100).clamp(22, 85);
        base.min((my_army * 55 / 100).max(18))
    }
}

pub(crate) fn pick_best_city(
    view: &View,
    scores: Scores,
    dist_home: &[usize],
    dist_target: &[usize],
) -> Option<usize> {
    let mut best: Option<(i32, usize)> = None;
    for &city in &view.cities {
        if matches!(view.terrain[city], Terrain::Player(_)) {
            continue;
        }
        // Paths avoid neutral cities, so the way to one ends beside it.
        let reach = |distances: &[usize]| {
            let beside = view.grid.neighbors(city).map(|tile| distances[tile]).min();
            beside.map_or(INF, |distance| distance.saturating_add(1).min(INF))
        };
        let d_home = reach(dist_home);
        if d_home > 9 {
            continue;
        }
        let cost = view.armies[city];
        if cost > 52 || scores.my_army - cost < (scores.opp_army * 55) / 100 {
            continue;
        }
        let safe_pos = if d_home <= reach(dist_target) {
            20
        } else {
            -20
        };
        let score = safe_pos - cost - i32::try_from(d_home).unwrap_or(10) * 3;
        if best.is_none_or(|(s, _)| score > s) {
            best = Some((score, city));
        }
    }
    best.map(|(_, city)| city)
}

/// Picks the most likely enemy general tile using the neural network's belief map.
pub(crate) fn pick_enemy_target(
    view: &View,
    observer: &Observer,
    thoughts: Option<&Thoughts>,
    home: usize,
    enemy: Terrain,
) -> usize {
    if let Some(enemy_home) = observer.enemy_home() {
        return enemy_home;
    }
    if let Some(thoughts) = thoughts
        && let Some((best_tile, _)) = thoughts
            .general
            .iter()
            .enumerate()
            .filter(|&(tile, _)| observer.may_hide_general(tile))
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
    {
        return best_tile;
    }
    let size = view.grid.size();
    (0..size)
        .filter(|&tile| observer.may_hide_general(tile))
        .max_by_key(|&tile| view.grid.distance(home, tile))
        .or_else(|| (0..size).find(|&tile| view.terrain[tile] == enemy))
        .unwrap_or(home)
}

fn is_walkable(view: &View, observer: &Observer, tile: usize, avoid_neutral_cities: bool) -> bool {
    let terrain = view.terrain[tile];
    if matches!(terrain, Terrain::Mountain | Terrain::FogObstacle) {
        return false;
    }
    if avoid_neutral_cities
        && view.cities.contains(&tile)
        && !matches!(terrain, Terrain::Player(_))
        && !matches!(observer.remembered_terrain(tile), Terrain::Player(_))
    {
        return false;
    }
    true
}

pub(crate) fn bfs_distances(
    view: &View,
    observer: &Observer,
    starts: &[usize],
    avoid_neutral_cities: bool,
) -> Vec<usize> {
    let size = view.grid.size();
    let mut dist = vec![INF; size];
    let mut queue = VecDeque::new();
    for &start in starts {
        if start < size {
            dist[start] = 0;
            queue.push_back(start);
        }
    }
    while let Some(tile) = queue.pop_front() {
        let next_d = dist[tile] + 1;
        for next in view.grid.neighbors(tile) {
            if dist[next] == INF && is_walkable(view, observer, next, avoid_neutral_cities) {
                dist[next] = next_d;
                queue.push_back(next);
            }
        }
    }
    dist
}

/// Immediately captures an adjacent enemy city or wipes a large adjacent enemy army.
fn adjacent_snipe(view: &View, me: Terrain, enemy: Terrain, dist_home: &[usize]) -> Option<Attack> {
    let mut best: Option<(i32, Attack)> = None;
    for start in 0..view.grid.size() {
        if view.terrain[start] != me || view.armies[start] < 2 {
            continue;
        }
        let mobile = view.armies[start] - 1;
        for end in view.grid.neighbors(start) {
            if view.terrain[end] != enemy || mobile <= view.armies[end] {
                continue;
            }
            let is_city = view.cities.contains(&end);
            let is_big_stack = view.armies[end] >= 7;
            if !is_city && !is_big_stack {
                continue;
            }
            let close_bonus = if dist_home[end] <= 6 { 500 } else { 0 };
            let score = if is_city { 50_000 } else { 0 } + view.armies[end] * 100 + close_bonus;
            if best.is_none_or(|(best_score, _)| score > best_score) {
                best = Some((
                    score,
                    Attack {
                        start,
                        end,
                        half: false,
                    },
                ));
            }
        }
    }
    best.map(|(_, attack)| attack)
}

/// Drives a committed army stack toward `target`, favoring capturable enemy tiles and scouting.
fn push_toward(
    view: &View,
    observer: &Observer,
    stack: usize,
    target: usize,
    me: Terrain,
    enemy: Terrain,
    dist_target: &[usize],
) -> Option<Attack> {
    let mobile = view.armies[stack] - 1;
    if mobile < 1 {
        return None;
    }
    let mut best: Option<(i32, Attack)> = None;
    let cur_d = dist_target[stack];
    for next in view.grid.neighbors(stack) {
        if matches!(view.terrain[next], Terrain::Mountain | Terrain::FogObstacle) {
            continue;
        }
        let is_neutral_city =
            view.cities.contains(&next) && !matches!(view.terrain[next], Terrain::Player(_));
        if is_neutral_city && next != target && mobile <= view.armies[next] + 15 {
            continue;
        }
        if view.terrain[next] == enemy
            && mobile <= view.armies[next]
            && observer.enemy_home() != Some(next)
        {
            continue;
        }
        let progress = match dist_target[next].cmp(&cur_d) {
            std::cmp::Ordering::Less => 1100,
            std::cmp::Ordering::Equal => 250,
            std::cmp::Ordering::Greater => -350,
        };
        let tile_bonus = if Some(next) == observer.enemy_home() && mobile > view.armies[next] {
            100_000
        } else if view.terrain[next] == enemy && mobile > view.armies[next] {
            let city_bonus = if view.cities.contains(&next) { 5000 } else { 0 };
            1600 + city_bonus + view.armies[next] * 18
        } else if view.terrain[next] == Terrain::Empty && !is_neutral_city {
            let fog_reveal = view
                .grid
                .surroundings(next)
                .filter(|&s| !observer.is_seen(s))
                .count();
            650 + i32::try_from(fog_reveal).unwrap_or(0) * 70
        } else if view.terrain[next] == me {
            let backtrack = observer
                .last_move()
                .is_some_and(|last| last.end == stack && last.start == next);
            if backtrack {
                -2000
            } else {
                120 + (view.armies[next] - 1).min(45) * 12
            }
        } else {
            0
        };
        let target_bonus = if next == target { 2500 } else { 0 };
        let score = progress + tile_bonus + target_bonus;
        if best.is_none_or(|(s, _)| score > s) {
            best = Some((
                score,
                Attack {
                    start: stack,
                    end: next,
                    half: false,
                },
            ));
        }
    }
    best.map(|(_, attack)| attack)
}

/// Captures adjacent enemy or empty tiles (1 turn per tile).
///
/// When `small_tiles_only` is true (right after a farm tick), prefers burning freshly-grown
/// 2–5 army perimeter tiles without breaking a main stack.
#[expect(
    clippy::too_many_arguments,
    reason = "weights continuation, swing, and direction"
)]
fn expand_perimeter(
    view: &View,
    observer: &Observer,
    me: Terrain,
    enemy: Terrain,
    home: usize,
    reserve: i32,
    dist_target: &[usize],
    small_tiles_only: bool,
) -> Option<Attack> {
    let last_end = observer.last_move().map(|m| m.end);
    let mut best: Option<(i32, Attack)> = None;
    for start in 0..view.grid.size() {
        if view.terrain[start] != me {
            continue;
        }
        let mobile = available(view, start, home, reserve);
        if mobile < 1 || (small_tiles_only && mobile > 12) {
            continue;
        }
        let continue_bonus = if last_end == Some(start) { 550 } else { 0 };
        for end in view.grid.neighbors(start) {
            let terrain = view.terrain[end];
            if terrain == me || matches!(terrain, Terrain::Mountain | Terrain::FogObstacle) {
                continue;
            }
            let is_city = view.cities.contains(&end);
            if is_city && terrain != enemy {
                continue;
            }
            if mobile <= view.armies[end] {
                continue;
            }
            let swing = if terrain == enemy {
                2600 + if is_city { 5000 } else { 0 } + view.armies[end] * 12
            } else {
                1000
            };
            let exits = view
                .grid
                .neighbors(end)
                .filter(|&n| {
                    n != start
                        && (view.terrain[n] == Terrain::Empty || view.terrain[n] == enemy)
                        && !view.cities.contains(&n)
                })
                .count();
            let dir_bonus = if dist_target[end] < dist_target[start] {
                220
            } else {
                0
            };
            let size_bonus = if small_tiles_only {
                // Keep 2-army border pops moving before larger tiles.
                (12 - mobile).max(0) * 15
            } else {
                (mobile - view.armies[end]).min(20) * 15
            };
            let score = swing
                + continue_bonus
                + i32::try_from(exits).unwrap_or(0) * 130
                + dir_bonus
                + size_bonus;
            if best.is_none_or(|(s, _)| score > s) {
                best = Some((
                    score,
                    Attack {
                        start,
                        end,
                        half: false,
                    },
                ));
            }
        }
    }
    best.map(|(_, attack)| attack)
}

fn pick_rally_tile(
    view: &View,
    me: Terrain,
    enemy: Terrain,
    home: usize,
    reserve: i32,
    dist_target: &[usize],
    dist_home: &[usize],
) -> Option<usize> {
    let mut best: Option<(i32, usize)> = None;
    for tile in 0..view.grid.size() {
        if view.terrain[tile] != me || dist_target[tile] == INF {
            continue;
        }
        let adjacent_enemy = view.grid.neighbors(tile).any(|n| view.terrain[n] == enemy);
        let front_bonus = if adjacent_enemy { 350 } else { 0 };
        let army_bonus = available(view, tile, home, reserve).min(60) * 10;
        let score = front_bonus + army_bonus
            - i32::try_from(dist_target[tile]).unwrap_or(50) * 35
            - i32::try_from(dist_home[tile]).unwrap_or(0) * 2;
        if best.is_none_or(|(s, _)| score > s) {
            best = Some((score, tile));
        }
    }
    best.map(|(_, tile)| tile)
}

fn gatherable_army(
    view: &View,
    me: Terrain,
    home: usize,
    reserve: i32,
    root: usize,
    budget: usize,
) -> i32 {
    let tree = owned_tree(view, me, root, budget);
    let mut candidates: Vec<i32> = (0..view.grid.size())
        .filter(|&t| t != root && tree.depth[t] <= budget && available(view, t, home, reserve) > 0)
        .map(|t| available(view, t, home, reserve))
        .collect();
    candidates.sort_unstable_by(|a, b| b.cmp(a));
    available(view, root, home, reserve) + candidates.into_iter().take(budget).sum::<i32>()
}

pub(crate) struct OwnedTree {
    pub(crate) depth: Vec<usize>,
    pub(crate) parent: Vec<usize>,
}

fn owned_tree(view: &View, me: Terrain, root: usize, max_depth: usize) -> OwnedTree {
    let size = view.grid.size();
    let mut depth = vec![INF; size];
    let mut parent = vec![usize::MAX; size];
    let mut queue = VecDeque::new();
    depth[root] = 0;
    queue.push_back(root);
    while let Some(tile) = queue.pop_front() {
        let d = depth[tile];
        if d >= max_depth {
            continue;
        }
        for next in view.grid.neighbors(tile) {
            if depth[next] == INF && view.terrain[next] == me {
                depth[next] = d + 1;
                parent[next] = tile;
                queue.push_back(next);
            }
        }
    }
    OwnedTree { depth, parent }
}

/// Picks the land that gathers the most army into `root` within `budget` moves.
///
/// Returns the tree of ways to `root` and which tiles take part.
pub(crate) fn gather_tree(
    view: &View,
    me: Terrain,
    home: usize,
    reserve: i32,
    root: usize,
    budget: usize,
) -> (OwnedTree, Vec<bool>) {
    let size = view.grid.size();
    let tree = owned_tree(view, me, root, budget);
    let mut selected = vec![false; size];
    selected[root] = true;
    let mut edges_used = 0;

    while edges_used < budget {
        let mut best_branch: Option<(f32, usize, usize)> = None;
        for tile in 0..size {
            if selected[tile] || tree.depth[tile] > budget {
                continue;
            }
            let mut cur = tile;
            let mut needed = 0;
            let mut gain = 0;
            while !selected[cur] {
                gain += available(view, cur, home, reserve);
                needed += 1;
                cur = tree.parent[cur];
                if cur == usize::MAX {
                    needed = INF;
                    break;
                }
            }
            if needed == 0 || needed == INF || edges_used + needed > budget || gain <= 0 {
                continue;
            }
            #[expect(clippy::cast_precision_loss, reason = "armies and depths are small")]
            let ratio = gain as f32 / needed as f32;
            if best_branch.is_none_or(|(best_r, _, _)| ratio > best_r) {
                best_branch = Some((ratio, tile, needed));
            }
        }
        let Some((_, tile, needed)) = best_branch else {
            break;
        };
        let mut cur = tile;
        while !selected[cur] {
            selected[cur] = true;
            cur = tree.parent[cur];
        }
        edges_used += needed;
    }
    (tree, selected)
}

/// Pulls from the deepest leaf of the best gather tree, so armies merge inward into one wave.
fn gather_tree_move(
    view: &View,
    me: Terrain,
    home: usize,
    reserve: i32,
    root: usize,
    budget: usize,
) -> Option<Attack> {
    let size = view.grid.size();
    let (tree, selected) = gather_tree(view, me, home, reserve, root, budget);
    let mut child_count = vec![0_usize; size];
    for tile in 0..size {
        if selected[tile] && tile != root && tree.parent[tile] != usize::MAX {
            child_count[tree.parent[tile]] += 1;
        }
    }

    let mut heap: BinaryHeap<(usize, i32, usize)> = BinaryHeap::new();
    for tile in 0..size {
        if selected[tile] && tile != root && child_count[tile] == 0 {
            let avail = available(view, tile, home, reserve);
            if avail > 0 {
                heap.push((tree.depth[tile], avail, tile));
            }
        }
    }
    let (_, _, leaf) = heap.pop()?;
    let parent = tree.parent[leaf];
    (parent != usize::MAX).then_some(Attack {
        start: leaf,
        end: parent,
        half: false,
    })
}

#[cfg(test)]
mod tests {
    use shuai_sim::prelude::{Game, Setup};

    use super::*;
    use crate::Frame;

    #[test]
    fn picks_a_neutral_city_beside_its_land() {
        // Paths go around neutral cities, but a path may still end in one.
        let mut setup: Setup = "A . . . . .\n. 5 . . . .\n. . . . . .\n. . . . . B"
            .parse()
            .unwrap();
        setup.speed = 1.0;
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..40 {
            game.tick();
        }
        let view = game.view(0, false);
        let observer = Observer::new(&view, crate::Frame::new(view.grid).unwrap()).unwrap();
        let from = |tile| bfs_distances(&view, &observer, &[tile], true);
        let city = pick_best_city(&view, read_scores(&view), &from(0), &from(23));
        assert_eq!(city, Some(7));
    }

    #[test]
    fn deepest_first_gather_pulls_outer_leaf_before_inner_tile() {
        let setup: Setup = "A . . . B\n. . . . .".parse().unwrap();
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..40 {
            game.tick();
        }
        for (start, end) in [(0, 1), (1, 2)] {
            game.push_attack(
                0,
                Attack {
                    start,
                    end,
                    half: true,
                },
                1,
            );
            game.tick();
        }
        for _ in 0..50 {
            game.tick();
        }
        let view = game.view(0, false);
        let attack = gather_tree_move(&view, Terrain::Player(0), 0, 1, 2, 5)
            .expect("should gather along owned chain");
        assert_eq!(attack.start, 0);
        assert_eq!(attack.end, 1);
    }

    #[test]
    fn uses_neural_belief_target_when_enemy_general_is_hidden() {
        let setup: Setup = "A . . . . . . . . B".parse().unwrap();
        let game = Game::new(&setup).unwrap();
        let view = game.view(0, false);
        let observer = Observer::new(&view, Frame::new(setup.grid).unwrap()).unwrap();
        let mut general = vec![0.0_f32; setup.grid.size()];
        general[9] = 0.9;
        let thoughts = Thoughts {
            win: 0.5,
            general,
            moves: Vec::new(),
        };
        let target = pick_enemy_target(&view, &observer, Some(&thoughts), 0, Terrain::Player(1));
        assert_eq!(target, 9);
    }
}
