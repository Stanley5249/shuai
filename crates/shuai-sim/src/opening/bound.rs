//! An upper bound for the value of every plan.
//!
//! The bound lets a plan enter a tile more than once and pass a tile that nobody
//! captured, so the plan falls apart into trees that small tables can solve. Prices on
//! the tiles then make both expensive. Any prices give a valid bound, because a real
//! plan never pays more than it gets back.

use super::land::{HOME, Land, Side, Sides};
use super::wave::{Later, Size, Target};

/// The value of what cannot happen.
pub(super) const NEVER: i64 = i64::MIN / 64;
/// The same for one tree. It is small enough to add two.
const NO_TREE: i32 = -(1 << 29);
/// The highest value of a tile. It leaves room for prices in an `i32`.
pub(super) const MOST_VALUE: i64 = 1 << 18;
const MOST_PRICE: i64 = 1 << 22;
/// More than any wave enters in the turns of a round.
const MOST_ENTERED: usize = 16;
/// Waves with prices of their own, from the last one. Earlier waves pass for free.
const STAGES: usize = 6;
/// How often to change the prices.
const TRIES: usize = 150;
/// Tries without a better bound before the prices change in smaller steps.
const PATIENCE: usize = 12;

#[derive(Debug)]
pub(super) struct Bound<'a> {
    land: &'a Land,
    target: Target,
    stages: Vec<Stage>,
    /// What every plan gets back for the prices that it pays.
    pub(super) refund: i64,
}

/// The values of trees in one wave.
#[derive(Debug)]
struct Stage {
    largest: usize,
    /// What capturing each tile is worth, and what passing it costs.
    gains: Vec<i32>,
    tolls: Vec<i32>,
    /// The best tree at each tile that goes on through some sides.
    trees: Tables,
    /// The same without the tile itself.
    beyond: Tables,
    /// The best wave of each size.
    waves: Vec<i32>,
    /// What this wave and all before it are worth, by captures and passes after them.
    earlier: Vec<Vec<i64>>,
}

/// The best values for each tile, sides and size.
#[derive(Debug)]
struct Tables {
    cells: usize,
    values: Vec<i32>,
}

/// Prices on every tile.
#[derive(Debug, Clone)]
struct Prices {
    /// For capturing a tile again.
    again: Vec<i64>,
    /// For passing a tile in each wave that no wave before it captures.
    early: Vec<Vec<i64>>,
}

/// How often a plan does something on each tile, by wave.
struct Usage {
    captures: Vec<Vec<i64>>,
    passes: Vec<Vec<i64>>,
}

impl<'a> Bound<'a> {
    /// Finds the bound without any prices.
    pub(super) fn new(land: &'a Land, target: Target, values: &[i64]) -> Self {
        let mut captures = 0;
        let stages = (1..=STAGES)
            .map(|stage| {
                let largest = if stage == STAGES {
                    target.largest_wave()
                } else {
                    let most = target.round + captures - 2 * target.captures;
                    most.min(target.largest_wave())
                };
                captures = (captures + largest).min(target.captures);
                Stage::new(land, target, largest)
            })
            .collect();
        let mut bound = Self {
            land,
            target,
            stages,
            refund: 0,
        };
        bound.solve(values, &Prices::none(land));
        bound
    }

    /// Returns the bound for all plans.
    pub(super) fn value(&self) -> i64 {
        self.refund + self.earlier(0, Later::default())
    }

    /// Returns the most that `wave` and all before it can add.
    pub(super) fn earlier(&self, wave: usize, later: Later) -> i64 {
        let earlier = &self.stage(wave).earlier[later.captures];
        earlier.get(later.passes).copied().unwrap_or(NEVER)
    }

    /// Returns what entering one tile adds to a plan.
    pub(super) fn enter(&self, wave: usize, tile: usize, captures: bool) -> i64 {
        let stage = self.stage(wave);
        i64::from(if captures {
            stage.gains[tile]
        } else {
            -stage.tolls[tile]
        })
    }

    /// Returns the best values of a tree by its size.
    pub(super) fn trees(&self, wave: usize, tile: usize, sides: Sides) -> &[i32] {
        self.stage(wave).trees.table(tile, sides)
    }

    /// Returns the most that `entered` more tiles and all earlier waves can add.
    pub(super) fn finish(&self, wave: usize, trees: &Trees, entered: usize, later: Later) -> i64 {
        (trees.row(entered).iter().enumerate())
            .map(|(captures, &value)| {
                i64::from(value) + self.earlier(wave + 1, later.after((entered, captures)))
            })
            .fold(NEVER, i64::max)
    }

    fn stage(&self, wave: usize) -> &Stage {
        &self.stages[wave.min(STAGES - 1)]
    }

    /// Raises the price of what the best plan does wrong, step by step, until the bound
    /// is not above `enough`.
    pub(super) fn lower(mut self, values: &[i64], enough: i64) -> Self {
        let mut prices = Prices::none(self.land);
        let mut best = (i64::MAX, prices.clone());
        let mut step = MOST_VALUE / 16;
        let mut stale = 0;
        for _ in 0..TRIES {
            let value = self.solve(values, &prices);
            stale += 1;
            if value < best.0 {
                best = (value, prices.clone());
                stale = 0;
            }
            if stale == PATIENCE {
                stale = 0;
                step /= 2;
                prices = best.1.clone();
            }
            if step == 0 || value <= enough {
                break;
            }
            prices.adjust(&self.usage(), step);
        }
        self.solve(values, &best.1);
        self
    }

    fn solve(&mut self, values: &[i64], prices: &Prices) -> i64 {
        self.refund = prices.again.iter().sum();
        for tile in 1..self.land.tiles.len() {
            let mut gain = values[tile] - prices.again[tile];
            for (wave, stage) in self.stages.iter_mut().enumerate() {
                let toll = prices.early.get(wave).map_or(0, |early| early[tile]);
                stage.gains[tile] = i32::try_from(gain).expect("prices have a limit");
                stage.tolls[tile] = i32::try_from(toll).expect("prices have a limit");
                gain += toll;
            }
        }
        for wave in (0..STAGES).rev() {
            self.stages[wave].solve(self.land);
            self.solve_waves(wave);
        }
        self.value()
    }

    fn solve_waves(&mut self, wave: usize) {
        for captures in (0..self.target.captures).rev() {
            for passes in 0..self.target.round {
                let later = Later { captures, passes };
                let best = self.waves(wave, later).map(|(value, _)| value).max();
                self.stages[wave].earlier[captures][passes] =
                    best.map_or(NEVER, |best| best.max(NEVER));
            }
        }
    }

    /// Lists every size of a wave, with the value of it and all before it.
    fn waves(&self, wave: usize, later: Later) -> impl Iterator<Item = (i64, Size)> + '_ {
        let stage = self.stage(wave);
        let most = self.target.most_entered(later).min(stage.largest);
        (1..=most)
            .flat_map(|entered| (1..=entered).map(move |captures| (entered, captures)))
            .map(move |size| {
                let value = i64::from(stage.waves[index(size.0, size.1)]);
                (value + self.earlier(wave + 1, later.after(size)), size)
            })
    }

    /// Counts what the best plan does.
    fn usage(&self) -> Usage {
        let none = vec![vec![0; self.land.tiles.len()]; STAGES];
        let mut usage = Usage {
            captures: none.clone(),
            passes: none,
        };
        let mut later = Later::default();
        for wave in 0.. {
            let Some((_, size)) = self.waves(wave, later).max() else {
                break;
            };
            let stage = wave.min(STAGES - 1);
            let (captures, passes) = (&mut usage.captures[stage], &mut usage.passes[stage]);
            self.stages[stage].trace(self.land, size, captures, passes);
            later = later.after(size);
        }
        usage
    }
}

impl Prices {
    fn none(land: &Land) -> Self {
        let none = vec![0; land.tiles.len()];
        Self {
            again: none.clone(),
            early: vec![none; STAGES - 1],
        }
    }

    fn adjust(&mut self, usage: &Usage, step: i64) {
        for tile in 1..self.again.len() {
            let captures: i64 = usage.captures.iter().map(|wave| wave[tile]).sum();
            let change = |price: &mut i64, excess: i64| {
                *price = (*price + step * excess).clamp(0, MOST_PRICE);
            };
            change(&mut self.again[tile], captures - 1);
            let mut before = captures;
            for (wave, early) in self.early.iter_mut().enumerate() {
                before -= usage.captures[wave][tile];
                change(&mut early[tile], usage.passes[wave][tile] - before);
            }
        }
    }
}

impl Stage {
    fn new(land: &Land, target: Target, largest: usize) -> Self {
        Self {
            largest,
            gains: vec![0; land.tiles.len()],
            tolls: vec![0; land.tiles.len()],
            trees: Tables::new(land, largest),
            beyond: Tables::new(land, largest),
            waves: vec![],
            earlier: vec![vec![0; target.round]; target.captures + 1],
        }
    }

    /// Fills the tables, from small trees to large ones.
    fn solve(&mut self, land: &Land) {
        for entered in 1..=self.largest {
            for tile in 1..land.tiles.len() {
                if land.distances[tile] + entered > self.largest + 1 {
                    break;
                }
                for sides in 0..1 << land.sides[tile].len() {
                    if is_needed(land, tile, sides) {
                        self.solve_beyond(land, tile, sides, entered - 1);
                        self.solve_tree(tile, sides, entered);
                    }
                }
            }
        }
        self.waves = vec![NO_TREE; index(self.largest + 1, 0)];
        for side in &land.sides[HOME] {
            let trees = self.trees.table(side.tile, side.onward);
            for (best, &tree) in self.waves.iter_mut().zip(trees) {
                *best = tree.max(*best);
            }
        }
    }

    fn solve_beyond(&mut self, land: &Land, tile: usize, sides: Sides, entered: usize) {
        if sides == 0 || entered == 0 {
            return;
        }
        let side = land.sides[tile][sides.trailing_zeros() as usize];
        let rest = sides & (sides - 1);
        let mut best = [NO_TREE; MOST_ENTERED + 1];
        for here in 0..=entered {
            let trees = self.trees.row(side.tile, side.onward, here);
            let others = self.beyond.row(tile, rest, entered - here);
            join(&mut best[..=entered], trees, others);
        }
        self.beyond
            .row_mut(tile, sides, entered)
            .copy_from_slice(&best[..=entered]);
    }

    fn solve_tree(&mut self, tile: usize, sides: Sides, entered: usize) {
        let beyond = self.beyond.row(tile, sides, entered - 1);
        let trees = self.trees.row_mut(tile, sides, entered);
        trees.fill(NO_TREE);
        for (captures, value) in beyond.iter().enumerate() {
            trees[captures] = trees[captures].max(value - self.tolls[tile]);
            trees[captures + 1] = trees[captures + 1].max(value + self.gains[tile]);
        }
    }

    /// Counts what the best wave of a size does.
    fn trace(&self, land: &Land, size: Size, captures: &mut [i64], passes: &mut [i64]) {
        let best = self.waves[index(size.0, size.1)];
        let first = (land.sides[HOME].iter())
            .find(|side| self.trees.row(side.tile, side.onward, size.0)[size.1] == best);
        let mut trees: Vec<(Side, Size)> = first.map(|&side| (side, size)).into_iter().collect();
        while let Some((Side { tile, onward }, size)) = trees.pop() {
            let tree = self.trees.row(tile, onward, size.0)[size.1];
            let beyond = self.beyond.row(tile, onward, size.0 - 1);
            let is_capture = size.1 > 0 && beyond[size.1 - 1] + self.gains[tile] == tree;
            let usage = if is_capture {
                &mut *captures
            } else {
                &mut *passes
            };
            usage[tile] += 1;
            let mut left = (size.0 - 1, size.1 - usize::from(is_capture));
            let mut rest = onward;
            while rest != 0 {
                let next = land.sides[tile][rest.trailing_zeros() as usize];
                let best = self.beyond.row(tile, rest, left.0)[left.1];
                rest &= rest - 1;
                let split = splits(left).find(|&(here, others)| {
                    self.trees.row(next.tile, next.onward, here.0)[here.1]
                        + self.beyond.row(tile, rest, others.0)[others.1]
                        == best
                });
                let Some((here, others)) = split else { break };
                if here.0 > 0 {
                    trees.push((next, here));
                }
                left = others;
            }
        }
    }
}

impl Tables {
    /// Only entering nothing is possible, and it is worth nothing.
    fn new(land: &Land, largest: usize) -> Self {
        let cells = index(largest + 1, 0);
        let mut values = vec![NO_TREE; (land.tiles.len() << 4) * cells];
        values
            .iter_mut()
            .step_by(cells)
            .for_each(|value| *value = 0);
        Self { cells, values }
    }

    fn table(&self, tile: usize, sides: Sides) -> &[i32] {
        let start = (tile << 4 | usize::from(sides)) * self.cells;
        &self.values[start..start + self.cells]
    }

    fn row(&self, tile: usize, sides: Sides, entered: usize) -> &[i32] {
        &self.table(tile, sides)[index(entered, 0)..=index(entered, entered)]
    }

    fn row_mut(&mut self, tile: usize, sides: Sides, entered: usize) -> &mut [i32] {
        let start = (tile << 4 | usize::from(sides)) * self.cells;
        &mut self.values[start + index(entered, 0)..=start + index(entered, entered)]
    }
}

/// The best values of several trees together, by size.
#[derive(Debug, Clone)]
pub(super) struct Trees(Vec<i32>);

impl Trees {
    pub(super) fn none(most: usize) -> Self {
        let mut values = vec![NO_TREE; index(most + 1, 0)];
        values[0] = 0;
        Self(values)
    }

    pub(super) fn row(&self, entered: usize) -> &[i32] {
        &self.0[index(entered, 0)..=index(entered, entered)]
    }

    /// Adds a tree, for up to `most` tiles in total.
    pub(super) fn with(&self, tree: &[i32], most: usize) -> Self {
        let mut all = Self(vec![NO_TREE; index(most + 1, 0)]);
        for entered in 0..=most {
            let best = &mut all.0[index(entered, 0)..=index(entered, entered)];
            for here in 0..=entered {
                join(
                    best,
                    &tree[index(here, 0)..=index(here, here)],
                    self.row(entered - here),
                );
            }
        }
        all
    }
}

/// Raises `best` to the best sums of both, where the numbers of captures add up.
fn join(best: &mut [i32], one: &[i32], other: &[i32]) {
    for (captures, one) in one.iter().enumerate() {
        for (best, other) in best[captures..].iter_mut().zip(other) {
            *best = (one + other).max(*best);
        }
    }
}

fn index(entered: usize, captures: usize) -> usize {
    entered * (entered + 1) / 2 + captures
}

/// Returns whether a tree can still have exactly these sides to go through.
///
/// It uses the sides in order, after leaving out the one that leads back.
fn is_needed(land: &Land, tile: usize, sides: Sides) -> bool {
    let used = ((1 << land.sides[tile].len()) - 1) & !sides;
    sides == 0 || (used >> sides.trailing_zeros()).count_ones() <= 1
}

/// Lists the ways to divide a size between a branch and the rest.
pub(super) fn splits((entered, captures): Size) -> impl Iterator<Item = (Size, Size)> {
    (0..=entered).flat_map(move |here| {
        (captures.saturating_sub(entered - here)..=captures.min(here))
            .map(move |some| ((here, some), (entered - here, captures - some)))
    })
}
