//! An upper bound for the value of every plan.
//!
//! The bound lets a plan enter a tile more than once and pass a tile that nobody
//! captured, so the plan falls apart into trees that small tables can solve. Prices on
//! the tiles then make both expensive. Any prices give a valid bound, because a real
//! plan never pays more than it gets back.

#![expect(clippy::needless_range_loop, reason = "the proofs talk about indices")]

use super::land::{HOME, Land, NO_WAY, Side};
use super::wave::{Later, Size, Target};

/// The value of what cannot happen.
pub(super) const NEVER: i64 = -(1 << 50);
/// The value of what the tables do not cover.
const UNKNOWN: i64 = i64::MAX;
/// The value of a tree that cannot be. It is small enough to add two.
const NO_TREE: i32 = -(1 << 29);
/// The highest value of a tile. It leaves room for prices in an `i32`.
pub(super) const MOST_VALUE: i64 = 1 << 18;
const MOST_PRICE: i64 = 1 << 21;
/// What a tile costs where a plan may not use it.
const FORBIDDEN: i32 = 1 << 26;
/// The most tiles that a wave can enter for the tables to cover it.
const MOST_ENTERED: usize = 16;
/// Waves with prices of their own, from the last one. Earlier waves pass for free.
pub(super) const STAGES: usize = 6;

/// The best values by the number of captures.
pub(super) type Row = [i32; MOST_ENTERED + 1];

const NO_ROW: Row = [NO_TREE; MOST_ENTERED + 1];

/// The best trees of one size at one tile, by the side that leads back.
#[derive(Debug, Clone, Copy)]
struct Rows {
    trees: [Row; NO_WAY + 1],
    /// The best of a size less without the tile itself, by the first way on to use.
    beyond: [[Row; 3]; NO_WAY + 1],
}

/// Which waves may capture each tile, and the prices that go with it.
#[derive(Debug, Clone)]
pub(super) struct Node {
    /// The stage of the wave that captures each tile is at least this.
    pub(super) first: Vec<usize>,
    /// And at most this. `STAGES` stands for no wave.
    pub(super) last: Vec<usize>,
    pub(super) prices: Prices,
}

/// Prices of every tile: for passing it in each stage but the last before any wave
/// captures it, and in the last place for capturing it again.
pub(super) type Prices = Vec<[i64; STAGES]>;
/// The place of the price for capturing a tile again.
pub(super) const AGAIN: usize = STAGES - 1;

/// The best values of the waves of one stage.
#[derive(Debug)]
struct Stage {
    /// The most tiles that a wave of this stage enters.
    largest: usize,
    /// What capturing each tile is worth, and what passing it costs.
    gains: Vec<i32>,
    tolls: Vec<i32>,
    /// The best trees by size and tile.
    levels: Vec<Vec<Rows>>,
    /// The best waves by size.
    waves: Vec<Row>,
    /// What this wave and all before it are worth, by the captures left for them and
    /// the passes after them.
    earlier: Vec<Vec<i64>>,
}

/// How often a plan does something on each tile, by stage.
pub(super) struct Usage {
    pub(super) captures: Vec<Vec<i64>>,
    pub(super) passes: Vec<Vec<i64>>,
}

/// The bound for the plans of one node.
#[derive(Debug)]
pub(super) struct Bound<'a> {
    land: &'a Land,
    target: Target,
    stages: Vec<Stage>,
    /// What every plan gets back for the prices that it pays.
    pub(super) refund: i64,
}

impl<'a> Bound<'a> {
    pub(super) fn new(land: &'a Land, target: Target, values: &[i64], node: &Node) -> Self {
        let mut stages: Vec<Stage> = vec![];
        let mut refund = 0;
        let mut credits = vec![0];
        for tile in 1..land.sides.len() {
            let again = node.again(tile);
            refund += again;
            credits.push(values[tile] - again);
        }
        let mut reach = 0;
        for stage in 0..STAGES {
            let most = if stage + 1 == STAGES {
                target.largest_wave()
            } else {
                (target.round + reach)
                    .saturating_sub(2 * target.captures)
                    .min(target.largest_wave())
            };
            reach = (reach + most).min(target.captures);
            let (gains, tolls) = price(node, stage, &mut credits);
            let mut next = Stage {
                largest: most,
                gains,
                tolls,
                levels: vec![vec![]],
                waves: vec![NO_ROW],
                earlier: vec![],
            };
            next.solve(land);
            stages.push(next);
        }
        for stage in (0..STAGES).rev() {
            let earlier = solve_waves(&stages, stage, target);
            stages[stage].earlier = earlier;
        }
        Self {
            land,
            target,
            stages,
            refund,
        }
    }

    /// Returns the bound for all plans.
    pub(super) fn value(&self) -> i64 {
        self.refund
            .saturating_add(self.earlier(0, Later::default()))
    }

    /// Returns the most that `wave` and all before it can add.
    pub(super) fn earlier(&self, wave: usize, later: Later) -> i64 {
        let earlier = &self.stage(wave).earlier[self.target.captures - later.captures];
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

    /// Returns the best values of a tree with `entered` tiles that starts beyond a side.
    pub(super) fn tree(&self, wave: usize, side: Side, entered: usize) -> Row {
        let levels = &self.stage(wave).levels;
        if entered > 0 && (levels.get(entered)).is_none_or(|level| level.len() <= side.tile) {
            return NO_ROW;
        }
        tree(levels, side, entered)
    }

    /// Returns the most that `entered` more tiles and all earlier waves can add.
    pub(super) fn finish(&self, wave: usize, trees: &Trees, entered: usize, later: Later) -> i64 {
        (trees.0[entered][..=entered].iter().enumerate())
            .map(|(captures, &value)| {
                i64::from(value) + self.earlier(wave + 1, later.after((entered, captures)))
            })
            .fold(NEVER, i64::max)
    }

    /// Counts what the best plan does.
    pub(super) fn usage(&self) -> Usage {
        let none = vec![vec![0; self.land.tiles.len()]; STAGES];
        let mut usage = Usage {
            captures: none.clone(),
            passes: none,
        };
        let mut later = Later::default();
        for wave in 0.. {
            let stage = self.stage(wave);
            let most = self.target.most_entered(later).min(stage.largest);
            let best = (1..=most)
                .flat_map(|entered| (1..=entered).map(move |captures| (entered, captures)))
                .filter(|&(_, captures)| later.captures + captures <= self.target.captures)
                .map(|size| {
                    let value = i64::from(stage.waves[size.0][size.1]);
                    (value + self.earlier(wave + 1, later.after(size)), size)
                })
                .max();
            let Some((_, size)) = best else { break };
            let first = (self.land.sides[HOME].iter()).find(|&&side| {
                tree(&stage.levels, side, size.0)[size.1] == stage.waves[size.0][size.1]
            });
            if let Some(&side) = first {
                self.trace(wave.min(STAGES - 1), side, size, &mut usage);
            }
            later = later.after(size);
        }
        usage
    }

    /// Counts what the best tree of a size does.
    fn trace(&self, stage: usize, from: Side, size: Size, usage: &mut Usage) {
        let Stage { gains, levels, .. } = &self.stages[stage];
        let Side { tile, back } = from;
        let sides = &self.land.sides[tile];
        let best = tree(levels, from, size.0)[size.1];
        let row = beyond(levels, sides, tile, back, 0, size.0 - 1);
        let is_capture = size.1 > 0 && row[size.1 - 1] + gains[tile] == best;
        let counts = if is_capture {
            &mut usage.captures
        } else {
            &mut usage.passes
        };
        counts[stage][tile] += 1;
        let mut left = (size.0 - 1, size.1 - usize::from(is_capture));
        for way in 0..ways(sides, back) {
            let best = beyond(levels, sides, tile, back, way, left.0)[left.1];
            let next = sides[way + usize::from(way >= back)];
            let split = splits(left).find(|&(here, others)| {
                tree(levels, next, here.0)[here.1]
                    + beyond(levels, sides, tile, back, way + 1, others.0)[others.1]
                    == best
            });
            let Some((here, others)) = split else { break };
            if here.0 > 0 {
                self.trace(stage, next, here, usage);
            }
            left = others;
        }
    }

    fn stage(&self, wave: usize) -> &Stage {
        &self.stages[wave.min(STAGES - 1)]
    }
}

/// Returns what capturing each tile is worth in a stage, and what passing it costs.
///
/// A capture also gets the prices back that later waves may have to pay on the tile.
/// `credits` starts with the value without them, and grows with every stage.
#[expect(
    clippy::cast_possible_truncation,
    reason = "prices and values are small"
)]
fn price(node: &Node, stage: usize, credits: &mut [i64]) -> (Vec<i32>, Vec<i32>) {
    let (mut gains, mut tolls) = (vec![0], vec![0]);
    for tile in 1..credits.len() {
        let toll = node.toll(stage, tile);
        let (first, last) = (node.first[tile], node.last[tile]);
        gains.push(if first <= stage && stage <= last {
            credits[tile] as i32
        } else {
            -FORBIDDEN
        });
        // Passing takes a wave before this one that captures the tile. Those of the last
        // stage are not told apart.
        let can_pass = first < STAGES && (stage < last || stage + 1 == STAGES && last == stage);
        tolls.push(if can_pass { toll as i32 } else { FORBIDDEN });
        credits[tile] += toll;
    }
    (gains, tolls)
}

impl Node {
    /// Allows everything.
    pub(super) fn root(land: &Land) -> Self {
        let tiles = land.sides.len();
        Self {
            first: vec![0; tiles],
            last: vec![STAGES; tiles],
            prices: vec![[0; STAGES]; tiles],
        }
    }

    /// Returns the price for capturing a tile twice. If some wave has to capture the
    /// tile, the price can be a reward.
    pub(super) fn again(&self, tile: usize) -> i64 {
        let least = if self.last[tile] < STAGES {
            -MOST_PRICE
        } else {
            0
        };
        self.prices[tile][AGAIN].clamp(least, MOST_PRICE)
    }

    pub(super) fn toll(&self, stage: usize, tile: usize) -> i64 {
        if stage == AGAIN {
            0
        } else {
            self.prices[tile][stage].clamp(0, MOST_PRICE)
        }
    }
}

impl Stage {
    /// Fills the tables, from small trees to large ones.
    fn solve(&mut self, land: &Land) {
        for entered in 1..=self.largest {
            let mut level = vec![];
            for tile in 0..land.sides.len() {
                if land.distances[tile] + entered > self.largest + 1 {
                    break;
                }
                level.push(self.rows(land, tile, entered));
            }
            let mut best = NO_ROW;
            for side in &land.sides[HOME] {
                let row = &level[side.tile].trees[side.back];
                for captures in 0..=MOST_ENTERED {
                    best[captures] = best[captures].max(row[captures]);
                }
            }
            self.levels.push(level);
            self.waves.push(best);
        }
    }

    /// Finds the best trees with `entered` tiles that start at a tile.
    fn rows(&self, land: &Land, tile: usize, entered: usize) -> Rows {
        let mut rows = Rows {
            trees: [NO_ROW; NO_WAY + 1],
            beyond: [[NO_ROW; 3]; NO_WAY + 1],
        };
        let sides = &land.sides[tile];
        for back in 0..=NO_WAY {
            if tile == HOME || !(back < sides.len() || back == NO_WAY && land.distances[tile] == 1)
            {
                continue;
            }
            let ways = ways(sides, back);
            let mut row = beyond(
                &self.levels,
                sides,
                tile,
                back,
                ways.saturating_sub(1),
                entered - 1,
            );
            for way in (0..ways.saturating_sub(1)).rev() {
                let side = sides[way + usize::from(way >= back)];
                let mut best = NO_ROW;
                join(&mut best, &EMPTY, 0, &row, entered - 1);
                for here in 1..entered {
                    let rest = entered - 1 - here;
                    let others = beyond(&self.levels, sides, tile, back, way + 1, rest);
                    join(
                        &mut best,
                        &tree(&self.levels, side, here),
                        here,
                        &others,
                        rest,
                    );
                }
                rows.beyond[back][way] = best;
                row = best;
            }
            let trees = &mut rows.trees[back];
            for captures in 0..entered {
                let value = row[captures];
                trees[captures] = trees[captures].max(value - self.tolls[tile]);
                trees[captures + 1] = trees[captures + 1].max(value + self.gains[tile]);
            }
        }
        rows
    }
}

/// Entering nothing.
const EMPTY: Row = {
    let mut row = NO_ROW;
    row[0] = 0;
    row
};

/// Returns how many sides of a tile do not lead back.
fn ways(sides: &[Side], back: usize) -> usize {
    sides.len() - usize::from(back < sides.len())
}

/// Returns the best trees with `entered` tiles beyond a side.
fn tree(levels: &[Vec<Rows>], side: Side, entered: usize) -> Row {
    if entered == 0 {
        EMPTY
    } else {
        levels[entered][side.tile].trees[side.back]
    }
}

/// Returns the best `entered` tiles that a tree enters beyond a tile, through the ways
/// from `way` on.
fn beyond(
    levels: &[Vec<Rows>],
    sides: &[Side],
    tile: usize,
    back: usize,
    way: usize,
    entered: usize,
) -> Row {
    let ways = ways(sides, back);
    if way == ways {
        if entered == 0 { EMPTY } else { NO_ROW }
    } else if way + 1 == ways {
        tree(levels, sides[way + usize::from(way >= back)], entered)
    } else {
        levels[entered + 1][tile].beyond[back][way]
    }
}

/// Raises `best` to the best sums of both, where the numbers of captures add up.
fn join(best: &mut Row, one: &Row, here: usize, other: &Row, rest: usize) {
    for captures in 0..=here {
        for more in 0..=rest {
            let sum = one[captures] + other[more];
            if sum > best[captures + more] {
                best[captures + more] = sum;
            }
        }
    }
}

/// Finds what a wave of a stage and all before it are worth, by the captures left for
/// them and the passes after them. Needs the same for the next stage.
fn solve_waves(stages: &[Stage], stage: usize, target: Target) -> Vec<Vec<i64>> {
    let width = target.round - target.captures + 1;
    let mut earlier = vec![vec![0; width]];
    for left in 1..=target.captures {
        let mut row = vec![];
        for passes in 0..width {
            let later = Later {
                captures: target.captures - left,
                passes,
            };
            let most = target.most_entered(later);
            let mut best = NEVER;
            if most > stages[stage].largest {
                best = UNKNOWN;
            } else {
                for entered in 1..=most {
                    for captures in 1..=entered {
                        let after = if stage + 1 == STAGES {
                            &earlier
                        } else {
                            &stages[stage + 1].earlier
                        };
                        let after = after[left - captures][passes + entered - captures];
                        let value = if after == UNKNOWN {
                            UNKNOWN
                        } else {
                            i64::from(stages[stage].waves[entered][captures]) + after
                        };
                        best = best.max(value);
                    }
                }
            }
            row.push(best);
        }
        earlier.push(row);
    }
    earlier
}

/// The best values of several trees together, by size.
#[derive(Debug, Clone)]
pub(super) struct Trees(Vec<Row>);

impl Trees {
    pub(super) fn none(most: usize) -> Self {
        let mut rows = vec![NO_ROW; most + 1];
        rows[0] = EMPTY;
        Self(rows)
    }

    /// Adds a tree, for up to `most` tiles in total.
    pub(super) fn with(&self, tree: impl Fn(usize) -> Row, most: usize) -> Self {
        let mut all = vec![NO_ROW; most + 1];
        for here in 0..=most {
            let tree = tree(here);
            for rest in 0..=most - here {
                join(&mut all[here + rest], &tree, here, &self.0[rest], rest);
            }
        }
        Self(all)
    }
}

/// Lists the ways to divide a size between a branch and the rest.
fn splits((entered, captures): Size) -> impl Iterator<Item = (Size, Size)> {
    (0..=entered).flat_map(move |here| {
        (captures.saturating_sub(entered - here)..=captures.min(here))
            .map(move |some| ((here, some), (entered - here, captures - some)))
    })
}
