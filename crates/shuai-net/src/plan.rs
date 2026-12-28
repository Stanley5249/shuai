use std::cmp::Reverse;
use std::sync::Arc;

use shuai_sim::prelude::{Attack, Terrain, View};

use crate::strategy::{
    INF, available, bfs_distances, compute_home_reserve, gather_tree, pick_best_city,
    pick_enemy_target, read_scores,
};
use crate::{Observer, Thoughts};

/// Moves to spend on gathering before a strike.
const STRIKES: [usize; 3] = [6, 12, 20];
/// Moves to spend on gathering against an army in sight, or at home.
const DEFENSES: [usize; 2] = [5, 12];
/// Moves to spend on gathering for a city, at most.
const CITY: usize = 16;
/// An army in sight that is worth meeting.
const THREAT: i32 = 10;
/// The army that one step of the way to the target is worth when choosing where to gather.
const STEP: i32 = 2;

/// Moves that only pay off together, such as gathering an army and striking with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    steps: Arc<[Attack]>,
    next: usize,
}

impl Plan {
    fn new(steps: Vec<Attack>) -> Option<Self> {
        (!steps.is_empty()).then(|| Self {
            steps: steps.into(),
            next: 0,
        })
    }

    /// Returns the steps and cursor of this plan for checkpointing.
    #[must_use]
    pub fn parts(&self) -> (&[Attack], usize) {
        (&self.steps, self.next)
    }

    /// Reconstructs a plan from saved steps and cursor.
    #[must_use]
    pub fn from_parts(steps: Vec<Attack>, next: usize) -> Option<Self> {
        (!steps.is_empty() && next <= steps.len()).then(|| Self {
            steps: steps.into(),
            next,
        })
    }

    /// Takes the next move that is still possible, or `None` once the plan is over.
    pub fn step(&mut self, observer: &Observer) -> Option<Attack> {
        while let Some(&step) = self.steps.get(self.next) {
            self.next += 1;
            if observer.can_play(step) {
                return Some(step);
            }
        }
        None
    }
}

/// Proposes plans to strike the likely general, meet an army, defend the own general or take
/// a city.
#[must_use]
pub fn plans(view: &View, observer: &Observer, thoughts: &Thoughts) -> Vec<Plan> {
    let me = Terrain::Player(u8::from(view.player == 1));
    let enemy = Terrain::Player(u8::from(view.player == 0));
    let Some(home) = view.generals[view.player] else {
        return Vec::new();
    };
    let target = pick_enemy_target(view, observer, Some(thoughts), home, enemy);
    let from_home = bfs_distances(view, observer, &[home], true);
    let to_target = bfs_distances(view, observer, &[target], true);
    let scores = read_scores(view);
    let reserve = compute_home_reserve(view, observer, enemy, scores.opp_army, &from_home);
    let board = Board { view, me, home };

    let mut plans = Vec::new();
    let mut add = |plan: Option<Plan>| {
        if let Some(plan) = plan
            && !plans.contains(&plan)
        {
            plans.push(plan);
        }
    };
    for moves in STRIKES {
        // A strike can take the army of the own general along.
        add(board.gather_and_go(&to_target, moves, reserve));
    }
    add(board.gather_and_go(&to_target, STRIKES[2], 1));
    let threat = (0..view.grid.size())
        .filter(|&tile| view.terrain[tile] == enemy && view.armies[tile] >= THREAT)
        .max_by_key(|&tile| (view.armies[tile], Reverse(from_home[tile])));
    if let Some(threat) = threat {
        let to_threat = bfs_distances(view, observer, &[threat], true);
        for moves in DEFENSES {
            add(board.gather_and_go(&to_threat, moves, 1));
        }
    }
    for moves in DEFENSES {
        add(Plan::new(board.gather(home, moves, 1).0));
    }
    if let Some(city) = pick_best_city(view, scores, &from_home, &to_target) {
        let to_city = bfs_distances(view, observer, &[city], true);
        let cost = view.armies[city] + 1;
        add((2..=CITY).step_by(2).find_map(|moves| {
            let root = board.best_root(&to_city, moves, 1)?;
            let (steps, army) = board.gather(root, moves, 1);
            (army > cost)
                .then(|| board.go(steps, root, &to_city))
                .flatten()
        }));
    }
    plans
}

/// Plans a gathering for later attacks and returns it with its last tile and army.
pub(crate) fn gathering(
    view: &View,
    me: Terrain,
    home: usize,
    distances: &[usize],
    moves: usize,
    reserve: i32,
) -> Option<(Plan, usize, i32)> {
    let board = Board { view, me, home };
    let root = board.best_root(distances, moves, reserve)?;
    let (steps, army) = board.gather(root, moves, reserve);
    Some((Plan::new(steps)?, root, army))
}

struct Board<'a> {
    view: &'a View,
    me: Terrain,
    home: usize,
}

impl Board<'_> {
    /// Gathers for some moves at the best place, then walks to where `distances` is 0.
    fn gather_and_go(&self, distances: &[usize], moves: usize, reserve: i32) -> Option<Plan> {
        let root = self.best_root(distances, moves, reserve)?;
        self.go(self.gather(root, moves, reserve).0, root, distances)
    }

    /// Finds the tile that gathers the most army for its distance to the target.
    fn best_root(&self, distances: &[usize], moves: usize, reserve: i32) -> Option<usize> {
        let mut roots: Vec<usize> = (0..distances.len())
            .filter(|&tile| self.view.terrain[tile] == self.me && distances[tile] < INF)
            .collect();
        let army = |tile: usize| available(self.view, tile, self.home, reserve);
        // The closest tiles and the largest armies are enough to find a good place.
        roots.sort_by_key(|&tile| (distances[tile], Reverse(army(tile))));
        let mut few: Vec<usize> = roots.iter().copied().take(3).collect();
        roots.sort_by_key(|&tile| (Reverse(army(tile)), distances[tile]));
        few.extend(roots.iter().copied().take(4));
        few.into_iter().max_by_key(|&root| {
            let steps = i32::try_from(distances[root]).unwrap_or(i32::MAX / STEP);
            self.gather(root, moves, reserve)
                .1
                .saturating_sub(STEP.saturating_mul(steps))
        })
    }

    /// Returns the moves that gather army into `root`, farthest first, and how much arrives.
    fn gather(&self, root: usize, moves: usize, reserve: i32) -> (Vec<Attack>, i32) {
        let (tree, is_used) = gather_tree(self.view, self.me, self.home, reserve, root, moves);
        let mut used: Vec<usize> = (0..is_used.len()).filter(|&tile| is_used[tile]).collect();
        used.sort_by_key(|&tile| Reverse(tree.depth[tile]));
        let army = (used.iter())
            .map(|&tile| available(self.view, tile, self.home, reserve))
            .sum();
        let steps = (used.into_iter())
            .filter(|&tile| tile != root)
            .map(|tile| Attack {
                start: tile,
                end: tree.parent[tile],
                half: false,
            })
            .collect();
        (steps, army)
    }

    /// Continues with a walk down the distances.
    fn go(&self, mut steps: Vec<Attack>, root: usize, distances: &[usize]) -> Option<Plan> {
        let mut tile = root;
        while distances[tile] > 0 {
            let cost = |next: usize| {
                if self.view.terrain[next] == self.me {
                    -self.view.armies[next]
                } else {
                    self.view.armies[next]
                }
            };
            let next = (self.view.grid.neighbors(tile))
                .filter(|&next| distances[next] < distances[tile])
                .min_by_key(|&next| cost(next))?;
            steps.push(Attack {
                start: tile,
                end: next,
                half: false,
            });
            tile = next;
        }
        Plan::new(steps)
    }
}

#[cfg(test)]
mod tests {
    use shuai_sim::prelude::*;

    use super::*;
    use crate::{Frame, OUTPUTS, TOKENS};

    #[test]
    fn plans_gather_an_army_and_carry_it_away() {
        let mut game = Game::new(&random_map(&[1, 2], 3)).unwrap();
        let mut rng = fastrand::Rng::with_seed(3);
        let view = game.view(0, false);
        let mut observer = Observer::new(&view, Frame::new(view.grid).unwrap()).unwrap();
        for turn in 0..200 {
            let actions: Vec<usize> = observer.actions().collect();
            if !actions.is_empty() {
                let action = actions[rng.u32(..) as usize % actions.len()];
                game.push_attack(0, observer.frame().attack(action).unwrap(), turn);
            }
            game.tick();
            observer.update(&game.view(0, false));
        }
        let outputs = vec![0.0; TOKENS * OUTPUTS];
        let view = game.view(0, false);
        let largest = |view: &View| {
            (0..view.armies.len())
                .filter(|&tile| view.is_mine(tile))
                .map(|tile| view.armies[tile])
                .max()
                .unwrap()
        };
        let plans = plans(&view, &observer, &Thoughts::read(&observer, &outputs));
        assert!(plans.len() >= 4, "{}", plans.len());
        let mut most = 0;
        for mut plan in plans {
            let (mut game, mut observer) = (game.clone(), observer.clone());
            for turn in 200..230 {
                let Some(step) = plan.step(&observer) else {
                    break;
                };
                game.push_attack(0, step, turn);
                game.tick();
                observer.update(&game.view(0, false));
                most = most.max(largest(&game.view(0, false)));
            }
        }
        assert!(most > 2 * largest(&view), "{most} from {}", largest(&view));
    }
}
