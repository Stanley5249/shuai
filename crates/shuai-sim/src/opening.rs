//! Plans the first round: which moves own the most land when it ends.
//!
//! Every army taken from the general can capture one tile, so land is limited by the
//! armies made in time and by the moves spent on tiles that are already owned. The
//! search tries paths from the general one after another and gives up on each branch
//! that cannot reach the wanted land any more.

use std::collections::{HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::LazyLock;

use crate::generate;
use crate::grid::Grid;
use crate::view::{Terrain, View};

/// When every tile gets its first army, which is when the opening ends.
pub const ROUND: usize = 50;
/// The armies a general makes in a round, which is one every other turn.
const ARMIES: usize = ROUND / 2;
/// Search steps before the best plan so far is good enough, or about a third of a second.
const MAX_STEPS: u64 = 5_000_000;
/// Search steps before a search starts again with other choices.
const FIRST_ATTEMPT: u64 = 2_000;
/// The dead ends kept in memory, which take about 40 MB.
const MAX_FAILURES: usize = 1 << 21;
/// Armies the first path may take, in the order that they usually lead to a full plan.
const FIRST_PATHS: [usize; ARMIES - 1] = [
    12, 11, 13, 10, 9, 14, 8, 15, 7, 16, 6, 17, 5, 18, 4, 19, 3, 20, 2, 21, 1, 22, 23, 24,
];

/// One move of an opening.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpeningMove {
    /// The turn to make the move on.
    pub turn: usize,
    /// The tile the army leaves.
    pub start: usize,
    /// The tile the army enters.
    pub end: usize,
}

/// The moves of the first round, in order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Opening {
    /// The moves by turn. Turns without a move wait for more armies.
    pub moves: Vec<OpeningMove>,
    /// How many tiles the moves capture, without the general.
    pub captures: usize,
    /// Whether no opening captures more.
    pub is_optimal: bool,
}

impl Opening {
    /// Plans the opening of a view's player, or returns `None` if its general is not in view.
    #[must_use]
    pub fn for_view(view: &View) -> Option<Self> {
        let general = view.generals[view.player]?;
        let mut passable: Vec<bool> = (view.terrain.iter())
            .map(|terrain| matches!(terrain, Terrain::Empty | Terrain::Fog))
            .collect();
        for &city in &view.cities {
            passable[city] = false;
        }
        Some(plan_opening(view.grid, general, &passable))
    }
}

/// Plans an opening from `general` over the tiles that are `passable`.
///
/// The same map always gives the same plan. Cities count as impassable, because they
/// cost more armies than an opening has.
///
/// # Panics
/// Panics if `passable` does not have one entry for each tile of `grid`.
#[must_use]
pub fn plan_opening(grid: Grid, general: usize, passable: &[bool]) -> Opening {
    assert_eq!(passable.len(), grid.size(), "every tile needs an entry");
    let mut search = Search::new(grid, general, passable);
    let mut attempt = FIRST_ATTEMPT;
    loop {
        let target = search.best.captures + 1;
        match search.improve(target, attempt) {
            Attempt::Found => attempt = FIRST_ATTEMPT,
            Attempt::Unfinished if search.steps < MAX_STEPS => attempt *= 2,
            Attempt::Unfinished => return search.best,
            Attempt::Impossible => {
                search.best.is_optimal = true;
                return search.best;
            }
        }
    }
}

enum Attempt {
    Found,
    Unfinished,
    Impossible,
}

struct Search {
    general: usize,
    neighbors: Vec<Vec<usize>>,
    /// Moves from the general to each tile, at least.
    distances: Vec<usize>,
    /// Random numbers whose sum names a set of owned tiles.
    keys: Vec<u64>,
    /// Random numbers that name a turn with some armies waiting.
    moments: Vec<u64>,
    /// Situations at the general that cannot reach the target, or any higher one. Each is
    /// a random number for the owned tiles, the turn and the waiting armies, so a mix-up
    /// is possible, but not in one of a million openings.
    failures: HashSet<u64, BuildHasherDefault<KeyHasher>>,
    random: fastrand::Rng,
    target: usize,
    steps: u64,
    limit: u64,

    owned: Vec<bool>,
    owned_key: u64,
    /// By distance: the tiles left to capture that are at most this far.
    free_within: [usize; ROUND],
    /// The path that last crossed each tile, because no path needs to cross a tile twice.
    crossed: Vec<usize>,
    path: usize,
    moves: Vec<OpeningMove>,
    best: Opening,
}

/// Where the search stands within one path.
#[derive(Clone, Copy)]
struct Army {
    tile: usize,
    size: usize,
    turn: usize,
    left_at: usize,
}

impl Search {
    fn new(grid: Grid, general: usize, passable: &[bool]) -> Self {
        let neighbors: Vec<Vec<usize>> = (0..grid.size())
            .map(|tile| {
                grid.neighbors(tile)
                    .filter(|&tile| passable[tile])
                    .collect()
            })
            .collect();
        let mut distances = vec![ROUND; grid.size()];
        distances[general] = 0;
        let mut queue = VecDeque::from([general]);
        while let Some(tile) = queue.pop_front() {
            for &next in &neighbors[tile] {
                if distances[next] == ROUND {
                    distances[next] = distances[tile] + 1;
                    queue.push_back(next);
                }
            }
        }
        let mut free_within = [0; ROUND];
        for (within, free) in free_within.iter_mut().enumerate() {
            *free = (distances.iter())
                .filter(|&&distance| (1..=within).contains(&distance))
                .count();
        }
        let mut owned = vec![false; grid.size()];
        owned[general] = true;
        let mut random = fastrand::Rng::with_seed(0);
        Self {
            general,
            neighbors,
            distances,
            keys: (0..grid.size()).map(|_| random.u64(..)).collect(),
            moments: (0..ROUND * ROUND).map(|_| random.u64(..)).collect(),
            failures: HashSet::default(),
            random,
            target: 0,
            steps: 0,
            limit: 0,
            owned,
            owned_key: 0,
            free_within,
            crossed: vec![0; grid.size()],
            path: 0,
            moves: Vec::new(),
            best: Opening::default(),
        }
    }

    /// Looks for a plan with `target` captures, with some steps for each first path.
    fn improve(&mut self, target: usize, steps: u64) -> Attempt {
        self.target = target;
        let mut finished = true;
        for armies in FIRST_PATHS {
            let turn = 2 * armies;
            if self.bound(turn, armies) < target {
                continue;
            }
            self.limit = (self.steps + steps).min(MAX_STEPS);
            if self.leave(turn, armies, 0) {
                return Attempt::Found;
            }
            finished &= self.steps < self.limit;
        }
        if finished {
            Attempt::Impossible
        } else {
            Attempt::Unfinished
        }
    }

    /// Continues with `armies` waiting at the general, by leaving now or later.
    fn wait(&mut self, turn: usize, armies: usize, captures: usize) -> bool {
        if turn >= ROUND {
            return false;
        }
        if captures + self.bound(turn, armies) < self.target {
            return false;
        }
        let situation = self.owned_key ^ self.moments[turn * ROUND + armies];
        if self.failures.contains(&situation) {
            return false;
        }
        if armies > 0 && self.leave(turn, armies, captures) {
            return true;
        }
        // Only a new army is worth waiting for.
        let next = turn + 2 - turn % 2;
        if self.wait(next, armies + 1, captures) {
            return true;
        }
        if self.steps < self.limit && self.failures.len() < MAX_FAILURES {
            self.failures.insert(situation);
        }
        false
    }

    fn leave(&mut self, turn: usize, armies: usize, captures: usize) -> bool {
        self.path += 1;
        let crossed = std::mem::replace(&mut self.crossed[self.general], self.path);
        let army = Army {
            tile: self.general,
            size: armies,
            turn,
            left_at: turn,
        };
        let found = self.walk(army, captures);
        self.crossed[self.general] = crossed;
        self.path -= 1;
        found
    }

    /// Moves an army on in every useful way, and returns whether that reached the target.
    fn walk(&mut self, army: Army, captures: usize) -> bool {
        if captures >= self.target {
            self.best.moves.clone_from(&self.moves);
            self.best.captures = captures;
            return true;
        }
        self.steps += 1;
        if self.steps >= self.limit {
            return false;
        }
        let Army { turn, size, .. } = army;
        let made = |until: usize| until / 2 - army.left_at / 2;
        if size > 0 && turn < ROUND {
            let end = turn + size;
            let possible = if end < ROUND {
                size + self.bound(end, made(end))
            } else {
                ROUND - turn
            };
            if captures + possible < self.target {
                return false;
            }
            let (count, steps) = self.steps_from(army.tile);
            for &next in &steps[..count] {
                if self.step(army, next, captures) {
                    return true;
                }
            }
        }
        // The path ends here, even if it strands some armies.
        self.wait(turn, made(turn), captures)
    }

    /// Returns the tiles to try next. It prefers captures, away from the general, that
    /// leave few free tiles behind.
    fn steps_from(&mut self, tile: usize) -> (usize, [usize; 4]) {
        let mut steps = [(usize::MAX, 0); 4];
        let mut count = 0;
        for &next in &self.neighbors[tile] {
            if self.crossed[next] == self.path {
                continue;
            }
            let free = (self.neighbors[next].iter())
                .filter(|&&tile| !self.owned[tile])
                .count();
            let returns = self.distances[next] < self.distances[tile];
            let score = free
                + 4 * usize::from(self.owned[next])
                + 2 * usize::from(returns)
                + generate::index_below(&mut self.random, 3);
            steps[count] = (score, next);
            count += 1;
        }
        steps[..count].sort_unstable();
        (count, steps.map(|(_, tile)| tile))
    }

    fn step(&mut self, army: Army, next: usize, captures: usize) -> bool {
        let moved = Army {
            tile: next,
            turn: army.turn + 1,
            ..army
        };
        let crossed = std::mem::replace(&mut self.crossed[next], self.path);
        self.moves.push(OpeningMove {
            turn: army.turn,
            start: army.tile,
            end: next,
        });
        let found = if self.owned[next] {
            self.walk(moved, captures)
        } else {
            self.set_owned(next, true);
            let smaller = Army {
                size: army.size - 1,
                ..moved
            };
            let found = self.leaves_enough(army.left_at) && self.walk(smaller, captures + 1);
            self.set_owned(next, false);
            found
        };
        self.moves.pop();
        self.crossed[next] = crossed;
        found
    }

    fn set_owned(&mut self, tile: usize, owned: bool) {
        self.owned[tile] = owned;
        self.owned_key ^= self.keys[tile];
        for free in &mut self.free_within[self.distances[tile]..] {
            if owned {
                *free -= 1;
            } else {
                *free += 1;
            }
        }
    }

    /// Returns whether later paths still find enough free tiles near the general.
    ///
    /// Paths that leave with `moves` left get no further than that, and have to capture
    /// what the armies made before them cannot.
    fn leaves_enough(&self, left_at: usize) -> bool {
        (1..ROUND - left_at)
            .all(|moves| self.free_within[moves] + (ROUND - 1 - moves) / 2 >= self.target)
    }

    /// Returns the most captures that later paths can still make.
    fn bound(&self, turn: usize, armies: usize) -> usize {
        let near = self.free_within[1];
        usize::from(BOUNDS[near][self.free_within[2] - near][turn][armies])
    }
}

/// By turn and waiting armies: the most captures until the round ends.
type Bounds = [[u8; ARMIES + 1]; ROUND + 1];

/// By the free tiles one step and two steps from the general.
static BOUNDS: LazyLock<[[Bounds; 9]; 5]> = LazyLock::new(|| {
    let mut bounds = [[[[0; ARMIES + 1]; ROUND + 1]; 9]; 5];
    for near in 0..5 {
        for far in 0..9 {
            for turn in (0..ROUND).rev() {
                for armies in 0..=ARMIES {
                    bounds[near][far][turn][armies] = bound(&bounds, near, far, turn, armies);
                }
            }
        }
    }
    bounds
});

/// Returns one entry of [`BOUNDS`] from those with fewer free tiles or a later turn.
///
/// A path enters the free land through a tile one step away, or it wastes a move to get
/// to one that is two steps away. Its next capture is one step further out. So each path
/// uses up the tiles near the general, and paths waste more moves when those run out.
fn bound(bounds: &[[Bounds; 9]; 5], near: usize, far: usize, turn: usize, armies: usize) -> u8 {
    let made = |until: usize| until / 2 - turn / 2;
    let mut most = bounds[near][far][turn + 1][(armies + made(turn + 1)).min(ARMIES)];
    for captures in 1..=armies {
        let mut leave = |waste: usize, near: Option<usize>, far: Option<usize>| {
            let end = turn + waste + captures;
            if let (Some(near), Some(far), true) = (near, far, end <= ROUND) {
                let later = bounds[near][far][end][made(end)];
                most = most.max(later + u8::try_from(captures).expect("a round is short"));
            }
        };
        leave(
            0,
            near.checked_sub(1),
            far.checked_sub(usize::from(captures > 1)),
        );
        leave(1, near.checked_sub(1), Some(far));
        leave(1, Some(near), far.checked_sub(1));
        leave(2, Some(near), Some(far));
    }
    most
}

/// Passes a key through, because the keys are random already.
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, _: &[u8]) {
        unreachable!("the keys are integers")
    }

    fn write_u64(&mut self, key: u64) {
        self.0 = key;
    }
}

#[cfg(test)]
mod tests;
