//! Finds the best plan, one entered tile at a time.
//!
//! A plan grows from its last wave to its first. Every partial plan has a bound, and one
//! that cannot beat the goal is dropped.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::rc::Rc;

use super::OpeningMove;
use super::bound::{Bound, Trees};
use super::land::{HOME, Land, Side, Tiles};
use super::moves::{self, Tree};
use super::wave::{Later, Target};

/// How much of the way down to the known plan the first look below the bound covers.
const FIRST_LOOK: i64 = 1000;

#[derive(Debug)]
pub(super) struct Search<'a> {
    land: &'a Land,
    target: Target,
    bound: &'a Bound<'a>,
    values: &'a [i64],
    /// What a plan has to exceed. It is the value of `moves` once there are any.
    goal: i64,
    pub(super) moves: Option<Vec<OpeningMove>>,
    /// The highest value among plans that nobody knows how to play.
    pub(super) unplayable: Option<i64>,
    /// How many more tiles the search may enter.
    pub(super) steps: usize,
}

/// The last waves of a plan. The earliest of them can still grow.
#[derive(Debug, Clone)]
struct Partial {
    /// Tiles that the waves capture.
    captured: Tiles,
    /// Tiles that they pass, so an earlier wave has to capture them.
    due: Tiles,
    /// Tiles that the growing wave leaves out, because other partial plans have them.
    tried: Tiles,
    /// The tiles that it can enter next.
    open: Rc<Open>,
    /// How many tiles it still has to enter.
    left: usize,
    later: Later,
    /// What the plan is worth so far, with prices.
    priced: i64,
    /// The waves, from the last one.
    waves: Vec<Rc<Tree>>,
}

/// A list of tiles that ends with the general, which counts as no tile.
#[derive(Debug)]
struct Open {
    tile: usize,
    /// The best trees at this tile and those before it.
    trees: Trees,
    before: Option<Rc<Open>>,
}

/// Finished waves that a plan already started with. What comes before them does not
/// depend on how they divide the work.
type Seen = HashSet<(Tiles, Tiles, Later)>;

/// Partial plans with their bounds.
type Partials = Vec<(i64, Partial)>;

impl<'a> Search<'a> {
    pub(super) fn new(
        land: &'a Land,
        target: Target,
        bound: &'a Bound<'a>,
        values: &'a [i64],
        goal: i64,
    ) -> Self {
        Self {
            land,
            target,
            bound,
            values,
            goal,
            moves: None,
            unplayable: None,
            steps: 0,
        }
    }

    /// Looks for good plans quickly. Of all partial plans with the same counts, it keeps
    /// the `width` with the highest bounds.
    pub(super) fn sample(&mut self, width: usize) {
        let mut seen = Seen::new();
        let mut partials = vec![self.start()];
        while !partials.is_empty() {
            // The order of the kinds decides between equal bounds, so it has to be fixed.
            let mut kinds: BTreeMap<(Later, usize), Partials> = BTreeMap::new();
            for partial in partials {
                for (bound, next) in self.grow(partial, &mut seen) {
                    let kind = kinds.entry((next.later, next.left)).or_default();
                    kind.push((bound, next));
                    if kind.len() >= 4 * width {
                        keep_best(kind, width);
                    }
                }
            }
            partials = kinds
                .into_values()
                .flat_map(|mut kind| {
                    keep_best(&mut kind, width);
                    kind.into_iter().map(|(_, partial)| partial)
                })
                .collect();
        }
    }

    /// Goes through all plans that beat the goal, or until it finds `any`.
    ///
    /// Returns whether it finished before it ran out of steps.
    pub(super) fn exhaust(&mut self, any: bool) -> bool {
        let mut seen = Seen::new();
        let mut partials = vec![(i64::MAX, self.start())];
        while let Some((bound, partial)) = partials.pop() {
            if any && self.moves.is_some() {
                break;
            }
            if bound <= self.goal {
                continue;
            }
            if self.steps == 0 {
                return false;
            }
            let others = partials.len();
            partials.extend(self.grow(partial, &mut seen));
            partials[others..].sort_by_key(|&(bound, _)| bound);
        }
        true
    }

    /// Finds the best plan by looking just below the bound first, and then further down.
    ///
    /// A goal near the bound drops most partial plans early, so either nothing is there
    /// or the plan it finds is almost the best. Returns whether the plan is the best.
    pub(super) fn close_in(&mut self) -> bool {
        let (known, limit) = (self.goal, self.bound.value());
        let mut depth = (limit - known) / FIRST_LOOK + 1;
        while self.goal == known && limit - depth > known {
            let goal = limit - depth;
            // Keep most of the steps, in case the best plan is further down.
            let saved = self.steps - self.steps / 4;
            self.goal = goal;
            self.steps -= saved;
            let is_done = self.exhaust(false);
            self.steps += saved;
            if self.goal == goal {
                self.goal = known;
            } else if is_done {
                return self.is_settled();
            }
            depth *= 2;
        }
        self.exhaust(false) && self.is_settled()
    }

    /// Returns whether no unplayable plan beats the best one.
    fn is_settled(&self) -> bool {
        self.unplayable.is_none_or(|value| value <= self.goal)
    }

    fn start(&self) -> Partial {
        Partial {
            captured: Tiles::default(),
            due: Tiles::default(),
            tried: Tiles::default(),
            open: Open::nothing(0),
            left: 0,
            later: Later::default(),
            priced: self.bound.refund,
            waves: vec![],
        }
    }

    /// Lists every way to enter one more tile, or takes the plan if it is finished.
    fn grow(&mut self, partial: Partial, seen: &mut Seen) -> Partials {
        let mut grown = vec![];
        if partial.left > 0 {
            let mut tried = partial.tried;
            let mut open = &partial.open;
            while let Some(before) = &open.before {
                self.enter(&partial, open.tile, before, tried, &mut grown);
                tried.insert(open.tile);
                open = before;
            }
            return grown;
        }
        if !self.is_worth(&partial, seen) {
            return grown;
        }
        if partial.later.captures == self.target.captures {
            self.offer(&partial);
            return grown;
        }
        let mut next = partial;
        next.waves.push(Rc::default());
        for entered in 1..=self.target.most_entered(next.later) {
            next.left = entered;
            let nothing = Open::nothing(entered);
            let mut tried = Tiles::default();
            for side in &self.land.sides[HOME] {
                if !next.captured.contains(side.tile) {
                    self.enter(&next, side.tile, &nothing, tried, &mut grown);
                    tried.insert(side.tile);
                }
            }
        }
        grown
    }

    /// Enters `tile`, by capturing it or passing it.
    fn enter(
        &mut self,
        partial: &Partial,
        tile: usize,
        open: &Rc<Open>,
        mut tried: Tiles,
        grown: &mut Partials,
    ) {
        self.steps = self.steps.saturating_sub(1);
        let wave = partial.waves.len() - 1;
        let left = partial.left - 1;
        tried.insert(tile);
        let mut open = open.clone();
        for side in &self.land.sides[tile] {
            let is_out = tried.contains(side.tile) || partial.captured.contains(side.tile);
            if !is_out && !open.has(side.tile) {
                open = self.open(open, *side, wave, left);
            }
        }
        for captures in [true, false] {
            let later = partial.later.after((1, usize::from(captures)));
            let priced = partial.priced + self.bound.enter(wave, tile, captures);
            let bound = priced + self.bound.finish(wave, &open.trees, left, later);
            let due = partial.due.len() + usize::from(!captures);
            let is_due = partial.due.contains(tile);
            if bound <= self.goal
                || later.captures + due - usize::from(is_due) > self.target.captures
            {
                continue;
            }
            let mut next = Partial {
                tried,
                open: open.clone(),
                left,
                later,
                priced,
                ..partial.clone()
            };
            Rc::make_mut(&mut next.waves[wave]).push((tile, captures));
            if captures {
                next.captured.insert(tile);
                next.due.remove(tile);
            } else {
                next.due.insert(tile);
            }
            grown.push((bound, next));
        }
    }

    fn open(&self, before: Rc<Open>, side: Side, wave: usize, most: usize) -> Rc<Open> {
        let trees = self.bound.trees(wave, side.tile, side.onward);
        Rc::new(Open {
            tile: side.tile,
            trees: before.trees.with(trees, most),
            before: Some(before),
        })
    }

    /// Returns whether finished waves can become a plan that no others lead to.
    fn is_worth(&self, partial: &Partial, seen: &mut Seen) -> bool {
        let Partial {
            captured,
            due,
            later,
            ..
        } = *partial;
        let left = self.target.captures - later.captures;
        let wave = partial.waves.last();
        wave.is_none_or(|wave| is_trimmed(self.land, wave))
            && is_reachable(self.land, &captured, &due, left)
            && seen.insert((captured, due, later))
    }

    /// Takes a finished plan if it beats the goal and can be played.
    fn offer(&mut self, partial: &Partial) {
        let value = partial.captured.iter().map(|tile| self.values[tile]).sum();
        debug_assert!(partial.priced >= value, "a plan gets back what it pays");
        if value <= self.goal {
            return;
        }
        let waves: Vec<Tree> = partial
            .waves
            .iter()
            .rev()
            .map(|wave| wave.to_vec())
            .collect();
        if let Some(moves) = moves::play(self.land, self.target.round, &waves) {
            self.goal = value;
            self.moves = Some(moves);
        } else {
            self.unplayable = self.unplayable.max(Some(value));
        }
    }
}

impl Open {
    fn nothing(most: usize) -> Rc<Self> {
        Rc::new(Self {
            tile: HOME,
            trees: Trees::none(most),
            before: None,
        })
    }

    fn has(&self, tile: usize) -> bool {
        self.tile == tile || self.before.as_ref().is_some_and(|before| before.has(tile))
    }
}

fn keep_best(partials: &mut Partials, width: usize) {
    if partials.len() > width {
        partials.select_nth_unstable_by_key(width, |&(bound, _)| -bound);
        partials.truncate(width);
    }
}

/// Returns whether a wave needs every tile that it passes.
fn is_trimmed(land: &Land, wave: &Tree) -> bool {
    let is_needed = |skipped: usize| {
        let mut entered = Tiles::default();
        let mut open = vec![HOME];
        while let Some(tile) = open.pop() {
            for side in &land.sides[tile] {
                let is_mine = wave.iter().any(|&(mine, _)| mine == side.tile);
                if is_mine && side.tile != skipped && !entered.contains(side.tile) {
                    entered.insert(side.tile);
                    open.push(side.tile);
                }
            }
        }
        (wave.iter()).any(|&(tile, captures)| captures && !entered.contains(tile))
    };
    (wave.iter()).all(|&(tile, captures)| captures || is_needed(tile))
}

/// Returns whether waves before the `captured` tiles can reach everything `due` and
/// capture `left` tiles.
fn is_reachable(land: &Land, captured: &Tiles, due: &Tiles, left: usize) -> bool {
    let mut missing = due.len();
    let mut free = 0;
    let mut reached = Tiles::default();
    let mut queue = VecDeque::from([(HOME, 0)]);
    while let Some((tile, distance)) = queue.pop_front() {
        if missing == 0 && free >= left {
            return true;
        }
        if distance == left {
            break;
        }
        for side in &land.sides[tile] {
            if !reached.contains(side.tile) && !captured.contains(side.tile) {
                reached.insert(side.tile);
                free += 1;
                missing -= usize::from(due.contains(side.tile));
                queue.push_back((side.tile, distance + 1));
            }
        }
    }
    missing == 0 && free >= left
}
