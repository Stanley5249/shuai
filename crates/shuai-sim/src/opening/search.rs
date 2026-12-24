//! Finds good plans, one entered tile at a time.
//!
//! A plan grows from its last wave to its first. Every partial plan has a bound, and one
//! that cannot beat the goal is dropped.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::rc::Rc;

use super::OpeningMove;
use super::bound::{Bound, Row};
use super::land::{HOME, Land, Side, Tiles};
use super::moves::{self, Tree};
use super::wave::{Later, Target};

#[derive(Debug)]
pub(super) struct Search<'a> {
    land: &'a Land,
    target: Target,
    bound: &'a Bound<'a>,
    values: &'a [i64],
    /// What a plan has to exceed. It is the value of `moves` once there are any.
    pub(super) goal: i64,
    pub(super) moves: Option<Vec<OpeningMove>>,
    /// How many more moves it may try to play plans.
    tries: usize,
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

/// How many moves to try for a plan before it counts as unplayable.
const TRIES_PER_PLAN: usize = 1_000;
/// How many moves to try for all plans. Where many plans fail, all may, and `settle` tells
/// that sooner.
const MOST_TRIES: usize = 300_000;

/// A list of tiles that ends with the general, which counts as no tile.
#[derive(Debug)]
struct Open {
    tile: usize,
    /// The best trees at this tile and those before it.
    trees: Vec<Row>,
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
            tries: MOST_TRIES,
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

    fn start(&self) -> Partial {
        Partial {
            captured: Tiles::default(),
            due: Tiles::default(),
            tried: Tiles::default(),
            open: Open::nothing(),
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
        let nothing = Open::nothing();
        for entered in 1..=self.target.most_entered(next.later) {
            next.left = entered;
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
        Rc::new(Open {
            tile: side.tile,
            trees: self.bound.open(wave, &before.trees, side, most),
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
            && is_reachable(self.land, &captured, &due, left, self.target.largest_wave())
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
        let most = self.tries.min(TRIES_PER_PLAN);
        let mut tries = most;
        let moves = moves::play(self.land, self.target.round, &waves, &mut tries);
        self.tries -= most - tries;
        if let Some(moves) = moves {
            self.goal = value;
            self.moves = Some(moves);
        }
    }
}

impl Open {
    fn nothing() -> Rc<Self> {
        Rc::new(Self {
            tile: HOME,
            trees: vec![],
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

/// Returns whether waves of up to `most` tiles, before the `captured` ones, can reach
/// everything `due` and capture `left` tiles.
fn is_reachable(land: &Land, captured: &Tiles, due: &Tiles, left: usize, most: usize) -> bool {
    let mut missing = due.len();
    let mut free = 0;
    let mut reached = Tiles::default();
    let mut queue = VecDeque::from([(HOME, 0)]);
    while let Some((tile, distance)) = queue.pop_front() {
        if missing == 0 && free >= left {
            return true;
        }
        if distance == left.min(most) {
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
