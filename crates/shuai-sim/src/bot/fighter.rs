use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use super::memory::Memory;
use crate::game::Attack;
use crate::opening::{Opening, OpeningMove, ROUND};
use crate::view::{Terrain, View};

/// Turns at the start of a round that collect the army for its push.
const GATHER_TURNS: usize = 24;
const DISTANCE_COST: i32 = 2;

/// Plays a whole game for two by fixed rules.
///
/// It opens with a planned expansion. After that, it spends the start of each round on
/// collecting one large army and pushes that toward the opponent's general. In between
/// it captures land, and it drops everything to stop an army that can reach its general.
#[derive(Debug, Default)]
pub struct Fighter {
    memory: Option<Memory>,
    /// The planned moves still to make, in order.
    opening: VecDeque<OpeningMove>,
    push: Option<Push>,
}

/// The one large army of a round.
#[derive(Debug, Clone, Copy)]
struct Push {
    /// Where the army is, or gathers.
    tile: usize,
    /// The turn it stops gathering.
    leaves_at: usize,
}

impl Fighter {
    /// Returns the next move. Expects the views of one game in order, and copes with missing
    /// turns.
    pub fn decide(&mut self, view: &View) -> Option<Attack> {
        let turn = view.turn as usize;
        let memory = if let Some(memory) = &mut self.memory {
            memory
        } else {
            self.opening = Opening::for_view(view)?.moves.into();
            self.memory.insert(Memory::new(view)?)
        };
        memory.update(view);
        let situation = Situation { view, memory, turn };
        if let Some(defense) = situation.defend() {
            return Some(defense);
        }
        if turn < ROUND {
            while let Some(next) = self.opening.front() {
                if next.turn > turn {
                    return None;
                }
                let OpeningMove {
                    start, end, half, ..
                } = *next;
                self.opening.pop_front();
                if view.is_mine(start) && view.armies[start] > 1 {
                    return Some(Attack { start, end, half });
                }
            }
            return situation.expand();
        }
        let round = turn - turn % ROUND;
        // The first turn of a round can be missing.
        let is_over = self.push.is_none_or(|push| push.leaves_at < round);
        if is_over && turn - round < GATHER_TURNS / 2 {
            self.push = situation.rally().map(|tile| Push {
                tile,
                leaves_at: round + GATHER_TURNS,
            });
        }
        if let Some(push) = &mut self.push {
            if turn < push.leaves_at
                && let Some((_, next)) = situation.gather(push.tile, push.leaves_at - turn)
            {
                return Some(next);
            }
            if let Some(next) = situation.advance(push.tile) {
                push.tile = next.end;
                return Some(next);
            }
            self.push = None;
        }
        situation.expand()
    }
}

/// One turn's view with everything remembered.
struct Situation<'a> {
    view: &'a View,
    memory: &'a Memory,
    turn: usize,
}

impl Situation<'_> {
    fn is_mine(&self, tile: usize) -> bool {
        self.view.is_mine(tile)
    }

    /// Returns our tile where this round's army gets large and close to the opponent's
    /// general.
    fn rally(&self) -> Option<usize> {
        let target = self.memory.likely_enemy_home(self.view.player)?;
        let distances = self.memory.distances([target]);
        (0..distances.len())
            .filter(|&tile| self.is_mine(tile) && distances[tile] != usize::MAX)
            .max_by_key(|&tile| {
                let gathered = self.gather(tile, GATHER_TURNS).map_or(0, |(army, _)| army);
                let distance = i32::try_from(distances[tile]).unwrap_or(i32::MAX);
                gathered + self.view.armies[tile] - DISTANCE_COST * distance
            })
    }

    /// Plans to collect the largest army on a tile within some moves. Returns that army,
    /// without the target's own, and the first move.
    ///
    /// It starts from every tile's shortest way to the target, and drops the least
    /// useful tiles at the ends until the moves suffice.
    fn gather(&self, target: usize, moves: usize) -> Option<(i32, Attack)> {
        let grid = self.view.grid;
        let mut parent = vec![usize::MAX; grid.size()];
        let mut depth = vec![0; grid.size()];
        let mut children = vec![0; grid.size()];
        let mut order = vec![target];
        parent[target] = target;
        let mut position = 0;
        while let Some(&tile) = order.get(position) {
            position += 1;
            for next in grid.neighbors(tile) {
                if self.is_mine(next) && parent[next] == usize::MAX {
                    parent[next] = tile;
                    depth[next] = depth[tile] + 1;
                    children[tile] += 1;
                    order.push(next);
                }
            }
        }
        let value = |tile: usize| self.view.armies[tile] - 1;
        let mut total: i32 = order[1..].iter().map(|&tile| value(tile)).sum();
        let mut count = order.len() - 1;
        let mut ends: BinaryHeap<_> = (order[1..].iter())
            .filter(|&&tile| children[tile] == 0)
            .map(|&tile| Reverse((value(tile), tile)))
            .collect();
        while let Some(&Reverse((least, tile))) = ends.peek() {
            if count <= moves && least > 0 {
                break;
            }
            ends.pop();
            total -= least;
            count -= 1;
            let next = parent[tile];
            children[next] -= 1;
            if children[next] == 0 && next != target {
                ends.push(Reverse((value(next), next)));
            }
        }
        let start =
            (ends.into_iter().map(|Reverse((_, tile))| tile)).max_by_key(|&tile| depth[tile])?;
        Some((total, attack(start, parent[start])))
    }

    /// Moves an army one step toward the opponent's general, or returns `None` if the
    /// army is spent.
    fn advance(&self, from: usize) -> Option<Attack> {
        let army = self.view.armies[from];
        if !self.is_mine(from) || army < 3 {
            return None;
        }
        let target = self.memory.likely_enemy_home(self.view.player)?;
        let next = self.route(from, target)?;
        let blocked = !self.is_mine(next) && self.memory.armies[next] >= army - 1;
        (!blocked).then(|| attack(from, next))
    }

    /// Returns the first step of the cheapest way. It prefers to cross the opponent's land.
    fn route(&self, from: usize, target: usize) -> Option<usize> {
        let army = self.view.armies[from].max(1);
        let cost = |tile: usize| {
            if self.is_mine(tile) {
                12
            } else if self.memory.is_enemy(tile, self.view.player) {
                8 + 40 * self.memory.armies[tile] / army
            } else {
                10
            }
        };
        let mut costs = vec![i32::MAX; self.view.grid.size()];
        costs[target] = 0;
        let mut queue = BinaryHeap::from([(Reverse(0), target)]);
        while let Some((Reverse(spent), tile)) = queue.pop() {
            if tile == from {
                break;
            }
            if spent > costs[tile] {
                continue;
            }
            let spent = spent + cost(tile);
            for next in self.view.grid.neighbors(tile) {
                if self.memory.is_open(next) && spent < costs[next] {
                    costs[next] = spent;
                    queue.push((Reverse(spent), next));
                }
            }
        }
        (self.view.grid.neighbors(from))
            .filter(|&next| costs[next] != i32::MAX && self.memory.is_open(next))
            .min_by_key(|&next| costs[next] + cost(next))
    }

    /// Stops the most urgent army that would take our general, if there is one.
    fn defend(&self) -> Option<Attack> {
        let home = self.memory.home;
        let distances = self.memory.distances([home]);
        let guard = self.view.armies[home];
        let threat = (0..distances.len())
            .filter(|&tile| {
                matches!(self.view.terrain[tile], Terrain::Player(_)) && !self.is_mine(tile)
            })
            .filter(|&tile| distances[tile] != usize::MAX)
            .filter(|&tile| {
                let growth = i32::try_from(distances[tile] / 2).unwrap_or(0);
                distances[tile] < 12 && self.view.armies[tile] - 1 > guard + growth
            })
            .min_by_key(|&tile| distances[tile])?;
        let time = distances[threat];
        // Meeting the army is best, because it also saves the land on its way.
        for moves in 1..=time {
            if let Some((army, next)) = self.gather(threat, moves)
                && army > self.view.armies[threat]
            {
                return Some(next);
            }
        }
        self.gather(home, time).map(|(_, next)| next)
    }

    /// Captures land with the army that wastes the fewest moves on it.
    fn expand(&self) -> Option<Attack> {
        let size = self.view.grid.size();
        let player = self.view.player;
        let open = (0..size).filter(|&tile| !self.is_mine(tile) && self.memory.is_open(tile));
        let distances = self.memory.distances(open);
        let left = ROUND - self.turn % ROUND;
        let mut best = None;
        for start in (0..size).filter(|&tile| self.is_mine(tile) && self.view.armies[tile] > 1) {
            let army = self.view.armies[start] - 1;
            for end in self.view.grid.neighbors(start) {
                if !self.memory.is_open(end) || distances[end] >= distances[start] {
                    continue;
                }
                let captures_now = !self.is_mine(end);
                if captures_now && army <= self.memory.armies[end] {
                    continue;
                }
                let walk = distances[end];
                if walk >= left {
                    continue;
                }
                let captures = usize::try_from(army).unwrap_or(0).min(left - walk).min(8);
                let gain = captures + usize::from(self.memory.is_enemy(end, player)) * captures;
                let score = 1000 * gain / (walk + captures);
                best = best.max(Some((score, Reverse(army), start, end)));
            }
        }
        best.map(|(_, _, start, end)| attack(start, end))
    }
}

fn attack(start: usize, end: usize) -> Attack {
    Attack {
        start,
        end,
        half: false,
    }
}
