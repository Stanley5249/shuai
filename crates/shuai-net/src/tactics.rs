use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use shuai_sim::opening::{Opening, ROUND};
use shuai_sim::prelude::{Attack, Terrain, View};

/// Maximum search depth for exact forced general kills.
const MAX_KILL_STEPS: usize = 14;
/// Maximum distance from our general at which a lethal enemy threat overrides the network.
///
/// With 8, the check forced about 13 moves per game that the network would not have played, and the
/// same network won 33% against itself without it. Against an army next to home it costs nothing.
const MAX_DEFEND_STEPS: usize = 1;

/// A move that needs no network, and the path of its army.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// The move to make now. `None` is to wait.
    pub attack: Option<Attack>,
    /// The tiles that the army visits, from the one that it leaves first.
    pub path: Vec<usize>,
}

impl From<Attack> for Plan {
    fn from(attack: Attack) -> Self {
        Self {
            attack: Some(attack),
            path: vec![attack.start, attack.end],
        }
    }
}

/// Outcome of advancing a planned opening by one turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpeningStep {
    /// Execute this opening move now.
    Move(Attack),
    /// Deliberately wait on this turn for the next scheduled wave.
    Wait,
    /// Opening finished or interrupted; hand over to the network.
    Done,
}

/// Maximum tick slip tolerated during a live opening before handing control to the network.
const MAX_OPENING_SLIP: usize = 4;

/// Tracks a Verus-proved optimal opening plan for the first 50 turns.
#[derive(Debug, Clone)]
pub struct OpeningPlan {
    opening: Opening,
    next: usize,
    slip: usize,
}

impl OpeningPlan {
    /// Plans an optimal opening from the first turn's view.
    #[must_use]
    pub fn start(view: &View) -> Option<Self> {
        if view.turn > 1 || view.generals.len() != 2 {
            return None;
        }
        let opening = Opening::for_view(view)?;
        Some(Self {
            opening,
            next: 0,
            slip: 0,
        })
    }

    /// Returns the planned move for `view`, `Wait`, or `Done` when finished or interrupted.
    pub fn step(&mut self, view: &View) -> OpeningStep {
        let turn = view.turn as usize;
        if turn >= ROUND || enemy_visible(view) {
            return OpeningStep::Done;
        }
        let Ok(me) = u8::try_from(view.player) else {
            return OpeningStep::Done;
        };
        let me = Terrain::Player(me);
        let Some(step) = self.opening.moves.get(self.next) else {
            return OpeningStep::Done;
        };
        let scheduled = step.turn + self.slip;
        if scheduled < turn {
            let new_slip = turn - step.turn;
            if new_slip > MAX_OPENING_SLIP {
                return OpeningStep::Done;
            }
            self.slip = new_slip;
        } else if scheduled > turn {
            return OpeningStep::Wait;
        }
        if view.terrain[step.start] != me || view.armies[step.start] < 2 {
            return OpeningStep::Done;
        }
        self.next += 1;
        OpeningStep::Move(Attack {
            start: step.start,
            end: step.end,
            half: step.half,
        })
    }

    /// Follows one army from `attack`, or from the next move without it, until another army moves.
    fn path(&self, attack: Option<Attack>) -> Vec<usize> {
        let mut path = attack.map_or_else(Vec::new, |attack| vec![attack.start, attack.end]);
        for step in &self.opening.moves[self.next..] {
            match path.last() {
                None => path.push(step.start),
                Some(&last) if last != step.start => break,
                Some(_) => {}
            }
            path.push(step.end);
        }
        path
    }
}

/// Plans the move for `view` if a direct threat or the `opening` decides it.
///
/// Drops the opening when it is over. Uses only what `view` legally shows.
pub fn plan_move(opening: &mut Option<OpeningPlan>, view: &View) -> Option<Plan> {
    if let Some(plan) = tactical_move(view) {
        *opening = None;
        return Some(plan);
    }
    let plan = opening.as_mut()?;
    let attack = match plan.step(view) {
        OpeningStep::Move(attack) => Some(attack),
        OpeningStep::Wait => None,
        OpeningStep::Done => {
            *opening = None;
            return None;
        }
    };
    let path = plan.path(attack);
    Some(Plan { attack, path })
}

/// Checks for exact tactical wins (forced general capture) or emergency general defense.
fn tactical_move(view: &View) -> Option<Plan> {
    if view.generals.len() != 2 {
        return None;
    }
    kill_general(view).or_else(|| defend_general(view).map(Plan::from))
}

fn enemy_visible(view: &View) -> bool {
    let Ok(me) = u8::try_from(view.player) else {
        return false;
    };
    view.terrain
        .iter()
        .any(|&terrain| matches!(terrain, Terrain::Player(owner) if owner != me))
}

/// Counts general growth that occurs strictly before an attack arriving in `steps` ticks executes.
///
/// Each tick executes moves before incrementing `turn` and growing armies, so an arrival in
/// `steps` ticks lands on `turn + steps - 1` (growing only on turns `turn + 1..=turn + steps - 1`).
fn general_growth(turn: u32, steps: usize) -> i32 {
    let end = turn.saturating_add(u32::try_from(steps.saturating_sub(1)).unwrap_or(u32::MAX));
    let recruits = end / 2 - turn / 2;
    let farmed = end / 50 - turn / 50;
    i32::try_from(recruits + farmed).unwrap_or(i32::MAX)
}

fn is_passable(terrain: Terrain) -> bool {
    !matches!(
        terrain,
        Terrain::Mountain | Terrain::Fog | Terrain::FogObstacle
    )
}

#[derive(Clone, Copy)]
struct Node {
    tile: usize,
    parent: Option<usize>,
}

/// Finds a shortest guaranteed path to capture a visible enemy general within [`MAX_KILL_STEPS`].
fn kill_general(view: &View) -> Option<Plan> {
    let target = view.generals.get(1 - view.player).copied().flatten()?;
    if !is_passable(view.terrain[target]) {
        return None;
    }
    let me = Terrain::Player(u8::try_from(view.player).ok()?);
    let size = view.grid.size();

    let mut best = vec![0_i32; (MAX_KILL_STEPS + 1) * size];
    let mut nodes: Vec<Node> = Vec::new();
    let mut heap: BinaryHeap<(Reverse<usize>, i32, usize)> = BinaryHeap::new();

    for tile in 0..size {
        if view.terrain[tile] == me && view.armies[tile] >= 2 {
            let mobile = view.armies[tile] - 1;
            best[tile] = mobile;
            let id = nodes.len();
            nodes.push(Node { tile, parent: None });
            heap.push((Reverse(0), mobile, id));
        }
    }

    let mut is_city = vec![false; size];
    for &city in &view.cities {
        is_city[city] = true;
    }

    while let Some((Reverse(steps), army, node_id)) = heap.pop() {
        let node = nodes[node_id];
        if army < best[steps * size + node.tile] || steps >= MAX_KILL_STEPS {
            continue;
        }
        let next_steps = steps + 1;
        for next in view.grid.neighbors(node.tile) {
            if !is_passable(view.terrain[next])
                || path_back(&nodes, node_id).any(|tile| tile == next)
            {
                continue;
            }
            if next == target {
                let needed = view.armies[target] + general_growth(view.turn, next_steps);
                if army > needed {
                    let mut path: Vec<usize> = path_back(&nodes, node_id).collect();
                    path.reverse();
                    path.push(target);
                    return Some(Plan {
                        attack: Some(Attack {
                            start: path[0],
                            end: path[1],
                            half: false,
                        }),
                        path,
                    });
                }
                continue;
            }
            let next_army = if view.terrain[next] == me {
                army + (view.armies[next] - 1).max(0)
            } else {
                let extra = if matches!(view.terrain[next], Terrain::Player(_)) && is_city[next] {
                    general_growth(view.turn, next_steps)
                } else {
                    0
                };
                army - view.armies[next] - extra - 1
            };
            if next_army < 1 {
                continue;
            }
            let slot = next_steps * size + next;
            if next_army > best[slot] {
                best[slot] = next_army;
                let id = nodes.len();
                nodes.push(Node {
                    tile: next,
                    parent: Some(node_id),
                });
                heap.push((Reverse(next_steps), next_army, id));
            }
        }
    }
    None
}

/// Returns the tiles on the way to a node, last one first.
fn path_back(nodes: &[Node], last: usize) -> impl Iterator<Item = usize> {
    std::iter::successors(Some(nodes[last]), |node| node.parent.map(|id| nodes[id]))
        .map(|node| node.tile)
}

struct HomeMap {
    dist: Vec<usize>,
    toward_home: Vec<usize>,
    path_cost: Vec<i32>,
}

fn home_map(view: &View, home: usize, enemy: Terrain, reach: usize) -> HomeMap {
    let size = view.grid.size();
    let mut dist = vec![usize::MAX; size];
    let mut toward_home = vec![usize::MAX; size];
    let mut queue = VecDeque::new();
    dist[home] = 0;
    queue.push_back(home);
    while let Some(tile) = queue.pop_front() {
        let d = dist[tile];
        if d >= reach {
            continue;
        }
        for next in view.grid.neighbors(tile) {
            if dist[next] != usize::MAX || !is_passable(view.terrain[next]) {
                continue;
            }
            dist[next] = d + 1;
            toward_home[next] = tile;
            queue.push_back(next);
        }
    }

    let mut path_cost = vec![i32::MAX; size];
    let mut cost_heap: BinaryHeap<(Reverse<i32>, usize)> = BinaryHeap::new();
    path_cost[home] = 0;
    cost_heap.push((Reverse(0), home));
    while let Some((Reverse(cost), tile)) = cost_heap.pop() {
        if cost > path_cost[tile] || dist[tile] >= reach {
            continue;
        }
        let step_cost = if tile == home || view.terrain[tile] == enemy {
            0
        } else {
            view.armies[tile] + 1
        };
        let next_cost = cost.saturating_add(step_cost);
        for next in view.grid.neighbors(tile) {
            if dist[next] > reach || !is_passable(view.terrain[next]) {
                continue;
            }
            if next_cost < path_cost[next] {
                path_cost[next] = next_cost;
                cost_heap.push((Reverse(next_cost), next));
            }
        }
    }
    HomeMap {
        dist,
        toward_home,
        path_cost,
    }
}

/// Defends our general when a visible enemy army has a lethal path to it within [`MAX_DEFEND_STEPS`].
fn defend_general(view: &View) -> Option<Attack> {
    let home = view.generals.get(view.player).copied().flatten()?;
    let me = Terrain::Player(u8::try_from(view.player).ok()?);
    let enemy = Terrain::Player(u8::try_from(1 - view.player).ok()?);
    let map = home_map(view, home, enemy, MAX_DEFEND_STEPS);

    let mut urgent: Option<(usize, i32, usize)> = None;
    for tile in 0..view.grid.size() {
        if view.terrain[tile] != enemy || map.dist[tile] > MAX_DEFEND_STEPS || view.armies[tile] < 2
        {
            continue;
        }
        let d = map.dist[tile];
        let home_defense = view.armies[home] + general_growth(view.turn, d);
        let surplus = (view.armies[tile] - 1) - map.path_cost[tile] - home_defense;
        if surplus > 0 {
            let is_worse = urgent
                .is_none_or(|(best_d, best_s, _)| d < best_d || (d == best_d && surplus > best_s));
            if is_worse {
                urgent = Some((d, surplus, tile));
            }
        }
    }
    let (threat_dist, surplus, threat_tile) = urgent?;
    intercept_threat(view, home, me, enemy, threat_tile, surplus)
        .or_else(|| gather_defense(view, home, me, &map, threat_dist, threat_tile))
}

fn intercept_threat(
    view: &View,
    home: usize,
    me: Terrain,
    enemy: Terrain,
    threat_tile: usize,
    surplus: i32,
) -> Option<Attack> {
    let other_adjacent_enemies = view
        .grid
        .neighbors(home)
        .filter(|&n| n != threat_tile && view.terrain[n] == enemy && view.armies[n] >= 2)
        .count();
    let mut best: Option<(i32, Attack)> = None;
    for neighbor in view.grid.neighbors(threat_tile) {
        if view.terrain[neighbor] != me || view.armies[neighbor] < 2 {
            continue;
        }
        let mobile = view.armies[neighbor] - 1;
        if neighbor == home && (mobile <= view.armies[threat_tile] || other_adjacent_enemies > 0) {
            continue;
        }
        if mobile > view.armies[threat_tile] || mobile >= surplus {
            let score = if neighbor == home { 0 } else { 10_000 }
                + if mobile > view.armies[threat_tile] {
                    5_000
                } else {
                    0
                }
                + mobile;
            if best.is_none_or(|(best_score, _)| score > best_score) {
                best = Some((
                    score,
                    Attack {
                        start: neighbor,
                        end: threat_tile,
                        half: false,
                    },
                ));
            }
        }
    }
    best.map(|(_, attack)| attack)
}

fn gather_defense(
    view: &View,
    home: usize,
    me: Terrain,
    map: &HomeMap,
    threat_dist: usize,
    threat_tile: usize,
) -> Option<Attack> {
    let size = view.grid.size();
    let mut threat_path = vec![false; size];
    let mut cursor = threat_tile;
    while cursor != home && cursor != usize::MAX {
        threat_path[cursor] = true;
        cursor = map.toward_home[cursor];
    }

    // Pull from the furthest army that can still reach home in time so armies merge into
    // one wave instead of arriving piecemeal one tile at a time.
    let mut best: Option<(i32, Attack)> = None;
    for tile in 0..size {
        if tile == home || view.terrain[tile] != me || view.armies[tile] < 2 {
            continue;
        }
        let d = map.dist[tile];
        if d == usize::MAX || d > threat_dist {
            continue;
        }
        let mut best_next: Option<(i32, usize)> = None;
        for next in view.grid.neighbors(tile) {
            if map.dist[next] != d - 1 || !is_passable(view.terrain[next]) {
                continue;
            }
            let next_score = if threat_path[next] { 100 } else { 0 }
                + if view.terrain[next] == me {
                    20 + view.armies[next].min(50)
                } else {
                    0
                };
            if best_next.is_none_or(|(s, _)| next_score > s) {
                best_next = Some((next_score, next));
            }
        }
        if let Some((bonus, next)) = best_next {
            // Favor larger armies and prefer pulling from the outer edge (`d` close to
            // `threat_dist`) when merging onto an owned inner tile.
            let merge_bonus = if view.terrain[next] == me && view.armies[next] >= 2 {
                i32::try_from(d).unwrap_or(0) * 40
            } else {
                0
            };
            let score = view.armies[tile] * 10 + bonus + merge_bonus;
            if best.is_none_or(|(s, _)| score > s) {
                best = Some((
                    score,
                    Attack {
                        start: tile,
                        end: next,
                        half: false,
                    },
                ));
            }
        }
    }
    best.map(|(_, attack)| attack)
}

#[cfg(test)]
mod tests {
    use shuai_sim::opening::OpeningMove;
    use shuai_sim::prelude::{Game, Setup};

    use super::*;

    #[test]
    fn kills_visible_enemy_general_along_shortest_surplus_path() {
        let position = |army: i32| {
            let mut terrain = vec![Terrain::Player(0); 5];
            terrain[4] = Terrain::Player(1);
            Game::resume(shuai_sim::prelude::Position {
                grid: shuai_sim::prelude::Grid {
                    width: 5,
                    height: 1,
                },
                turn: 60,
                terrain,
                armies: vec![50, 1, army, 1, 20],
                cities: vec![],
                generals: [0, 4],
            })
        };
        let game = position(30);
        let view = game.view(0, false);
        assert_eq!(view.generals[1], Some(4));
        let path = |view: &View| tactical_move(view).map(|plan| plan.path);
        assert_eq!(path(&view), Some(vec![2, 3, 4]));
        assert_eq!(
            path(&position(20).view(0, false)),
            Some(vec![0, 1, 2, 3, 4])
        );
    }

    #[test]
    fn a_path_follows_one_army_until_another_moves() {
        let moves = [(1, 0, 1), (2, 1, 2), (3, 1, 5), (4, 5, 6)];
        let mut plan = OpeningPlan {
            opening: Opening {
                moves: (moves.into_iter())
                    .map(|(turn, start, end)| OpeningMove {
                        turn,
                        start,
                        end,
                        half: false,
                    })
                    .collect(),
                captures: 0,
                is_optimal: false,
            },
            next: 0,
            slip: 0,
        };
        assert_eq!(plan.path(None), [0, 1, 2]);
        plan.next = 1;
        let first = Attack {
            start: 0,
            end: 1,
            half: false,
        };
        assert_eq!(plan.path(Some(first)), [0, 1, 2]);
        plan.next = 2;
        assert_eq!(plan.path(None), [1, 5, 6]);
    }

    #[test]
    fn defends_general_against_lethal_adjacent_threat() {
        let setup: Setup = "A . . B\n. . . .".parse().unwrap();
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..30 {
            game.tick();
        }
        game.push_attack(
            0,
            Attack {
                start: 0,
                end: 4,
                half: true,
            },
            1,
        );
        game.tick();
        for _ in 0..20 {
            game.tick();
        }
        for (start, end) in [(3, 2), (2, 1)] {
            game.push_attack(
                1,
                Attack {
                    start,
                    end,
                    half: false,
                },
                1,
            );
            game.tick();
        }
        let view = game.view(0, false);
        let attack = defend_general(&view).expect("should defend against lethal threat");
        assert_eq!(attack.start, 4);
        assert_eq!(attack.end, 0);
    }

    #[test]
    fn defends_exact_one_army_lethal_adjacent_threat_on_odd_turn() {
        // On an odd turn (19), an adjacent enemy attacks BEFORE turn 20 recruitment.
        // Home has 10 armies, adjacent enemy has 12 (sends 11 > 10), so home dies unless defended.
        let game = Game::resume(shuai_sim::prelude::Position {
            grid: shuai_sim::prelude::Grid {
                width: 4,
                height: 1,
            },
            turn: 19,
            terrain: vec![
                Terrain::Player(0),
                Terrain::Player(0),
                Terrain::Player(1),
                Terrain::Player(1),
            ],
            armies: vec![5, 10, 12, 10],
            cities: vec![],
            generals: [1, 3],
        });
        let view = game.view(0, false);
        assert_eq!(general_growth(19, 1), 0);
        let defense =
            defend_general(&view).expect("odd-turn 1-army lethal threat must be defended");
        assert_eq!(defense.start, 0);
        assert_eq!(defense.end, 1);
    }

    #[test]
    fn leaves_a_distant_threat_to_the_network() {
        // The enemy could take home in three steps, but nobody knows that it will.
        let position = |threat: usize| {
            let mut terrain = vec![Terrain::Player(0); 6];
            let mut armies = vec![5, 2, 1, 1, 1, 10];
            terrain[5] = Terrain::Player(1);
            terrain[threat] = Terrain::Player(1);
            armies[threat] = 40;
            Game::resume(shuai_sim::prelude::Position {
                grid: shuai_sim::prelude::Grid {
                    width: 6,
                    height: 1,
                },
                turn: 60,
                terrain,
                armies,
                cities: vec![],
                generals: [1, 5],
            })
            .view(0, false)
        };
        assert!(tactical_move(&position(2)).is_some());
        assert_eq!(tactical_move(&position(4)), None);
    }
}
