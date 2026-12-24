//! An upper bound for the value of every plan.
//!
//! The bound lets a plan enter a tile more than once and pass a tile that nobody
//! captured, so the plan falls apart into trees that small tables can solve. Prices on
//! the tiles then make both expensive. Any prices give a valid bound, because a real
//! plan never pays more than it gets back.

#![expect(clippy::needless_range_loop, reason = "the proofs talk about indices")]

#[cfg(verus_only)]
pub(super) mod plays;
#[cfg(verus_only)]
pub(super) mod proof;

#[cfg(verus_only)]
use {
    super::proof::{most_entered, total},
    proof::*,
    vstd::prelude::*,
};

use super::land::{HOME, Land, NO_WAY, Side};
use super::wave::{Later, Size, Target};

/// The value of what cannot happen.
#[cfg_attr(verus_only, verus_verify)]
pub(super) const NEVER: i64 = -0x4_0000_0000_0000;
/// The value of what the tables do not cover.
#[cfg_attr(verus_only, verus_verify)]
const UNKNOWN: i64 = i64::MAX;
/// The value of a tree that cannot be. It is small enough to add two.
#[cfg_attr(verus_only, verus_verify)]
const NO_TREE: i32 = -0x2000_0000;
/// The highest value of a tile. It leaves room for prices in an `i32`.
#[cfg_attr(verus_only, verus_verify)]
pub(super) const MOST_VALUE: i64 = 0x4_0000;
#[cfg_attr(verus_only, verus_verify)]
pub(super) const MOST_PRICE: i64 = 0x20_0000;
/// What a tile costs where a plan may not use it.
#[cfg_attr(verus_only, verus_verify)]
const FORBIDDEN: i32 = 0x400_0000;
/// The most tiles that a wave can enter for the tables to cover it.
#[cfg_attr(verus_only, verus_verify)]
const MOST_ENTERED: usize = 16;
/// Waves with prices of their own, from the last one. Earlier waves pass for free.
#[cfg_attr(verus_only, verus_verify)]
pub(super) const STAGES: usize = 6;

/// The best values by the number of captures.
pub(super) type Row = [i32; MOST_ENTERED + 1];

/// The best trees of one size at one tile, by the side that leads back.
#[cfg_attr(verus_only, verus_verify)]
#[derive(Debug, Clone, Copy)]
struct Rows {
    trees: [Row; NO_WAY + 1],
    /// The best of a size less without the tile itself, by the first way on to use.
    beyond: [[Row; 3]; NO_WAY + 1],
}

/// Which waves may capture each tile, and the prices that go with it.
#[cfg_attr(verus_only, verus_verify)]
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
#[cfg_attr(verus_only, verus_verify)]
pub(super) const AGAIN: usize = STAGES - 1;

/// The best values of the waves of one stage.
#[cfg_attr(verus_only, verus_verify)]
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
}

/// What a wave and all before it are worth, by the captures left for them and the passes
/// after them.
type Worths = Vec<Vec<i64>>;

/// How often a plan does something on each tile, by stage.
pub(super) struct Usage {
    pub(super) captures: Vec<Vec<i64>>,
    pub(super) passes: Vec<Vec<i64>>,
}

/// The bound for the plans of one node.
#[cfg_attr(verus_only, verus_verify)]
#[derive(Debug)]
pub(super) struct Bound<'a> {
    land: &'a Land,
    target: Target,
    stages: Vec<Stage>,
    /// For each stage, what its waves and all before them are worth.
    earlier: Vec<Worths>,
    /// What every plan gets back for the prices that it pays.
    pub(super) refund: i64,
}

#[cfg_attr(verus_only, verus_verify)]
impl<'a> Bound<'a> {
    #[cfg_attr(verus_only, verus_spec(bound =>
        requires
            is_sound(*land),
            target.is_possible(),
            node.is_for(*land),
            are_values(*land, values@),
        ensures
            bound.is_right(*land, target, *node, values@),
            bound.has_value(),
    ))]
    pub(super) fn new(land: &'a Land, target: Target, values: &[i64], node: &Node) -> Self {
        proof! { reveal(is_sound); reveal_with_fuel(total, 2); }
        let tiles = land.sides.len();
        let mut refund = 0;
        let mut credits: Vec<i64> = vec![0];
        #[cfg_attr(verus_only, verus_spec(
            invariant
                tiles == land.sides@.len() <= 0x10_0000,
                node.is_for(*land),
                are_values(*land, values@),
                refund == total(refunds(*node), tile as nat),
                -tile * 0x20_0000 <= refund <= tile * 0x20_0000,
                are_credits(credits@, *node, values@, 0, tile as int),
        ))]
        for tile in 1..tiles {
            let again = node.again(tile);
            refund += again;
            credits.push(values[tile] - again);
        }
        let mut stages: Vec<Stage> = vec![];
        let mut reach = 0;
        #[cfg_attr(verus_only, verus_spec(
            invariant
                is_sound(*land),
                target.is_possible(),
                0 < tiles == land.sides@.len(),
                node.is_for(*land),
                are_values(*land, values@),
                reach <= target.captures,
                stages@.len() == stage,
                stage < STAGES ==> are_credits(credits@, *node, values@, stage as int, tiles as int),
                forall|i: int| 0 <= i < stage ==> (#[trigger] stages@[i]).is_right(*land, *node, values@, i),
        ))]
        for stage in 0..STAGES {
            let mut largest = target.largest_wave();
            if stage + 1 < STAGES {
                largest = largest.min((target.round + reach).saturating_sub(2 * target.captures));
            }
            reach = (reach + largest).min(target.captures);
            proof! {
                assert forall|t: int| 0 < t < tiles implies -MOST_PRICE <= #[trigger] credits@[t] <= MOST_VALUE + STAGES * MOST_PRICE by {
                    node.credits_are_small(values@, stage as int, t);
                }
            }
            proof_decl! { let ghost before = credits@; }
            let (gains, tolls) = price(node, stage, &mut credits);
            proof! {
                assert forall|t: int| #![trigger gains@[t]] #![trigger tolls@[t]] 0 < t < tiles implies gains@[t] == node.gain(values@, stage as int, t)
                    && tolls@[t] == node.cost(stage as int, t) && -FORBIDDEN <= gains@[t] <= MOST_GAIN
                    && 0 <= tolls@[t] <= FORBIDDEN by {
                    assert(node.is_priced(stage as int, t, before[t] as int, gains@[t] as int, tolls@[t] as int));
                }
            }
            let mut next = Stage {
                largest,
                gains,
                tolls,
                levels: vec![vec![]],
                waves: vec![row(NO_TREE)],
            };
            proof! { assert(next.levels@[0]@.len() == 0); }
            next.solve(land);
            proof! { next.waves_are_within(*land); }
            stages.push(next);
        }
        let mut earlier: Vec<Worths> = vec![];
        let mut stage = STAGES;
        #[cfg_attr(verus_only, verus_spec(
            invariant
                is_sound(*land),
                target.is_possible(),
                stage <= STAGES,
                stages@.len() == STAGES,
                forall|i: int| 0 <= i < STAGES ==> (#[trigger] stages@[i]).is_right(*land, *node, values@, i),
                earlier@.len() == STAGES - stage,
                forall|i: int| stage <= i < STAGES ==> are_worths(
                    #[trigger] stages@[i], target, earlier@[i - stage]@, next_worths(earlier@, i - stage)),
            decreases stage,
        ))]
        while stage > 0 {
            stage -= 1;
            proof! { assert(stages@[stage as int].has_waves());
            assert(stage + 1 < STAGES ==> stages@[stage + 1].has_waves()); }
            let worths = solve_waves(&stages[stage], earlier.first(), target);
            proof! {
                let new = earlier@.insert(0, worths);
                assert forall|i: int| stage <= i < STAGES implies are_worths(
                    #[trigger] stages@[i], target, new[i - stage]@, next_worths(new, i - stage)) by {
                    assert(i > stage ==> new[i - stage] == earlier@[i - stage - 1]);
                }
            }
            earlier.insert(0, worths);
        }
        proof! { assert(stages@[0].has_waves()); }
        Self {
            land,
            target,
            stages,
            earlier,
            refund,
        }
    }

    /// Returns the bound for all plans.
    #[cfg_attr(verus_only, verus_spec(value =>
        requires self.has_value(),
        ensures value == self.worth(),
    ))]
    pub(super) fn value(&self) -> i64 {
        match self.earlier[0][self.target.captures][0] {
            UNKNOWN => UNKNOWN,
            worth => self.refund + worth,
        }
    }
}

impl Bound<'_> {
    /// Returns the most that `wave` and all before it can add.
    pub(super) fn earlier(&self, wave: usize, later: Later) -> i64 {
        let earlier = &self.earlier[wave.min(STAGES - 1)][self.target.captures - later.captures];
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
            return row(NO_TREE);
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
            let next = onward(sides, back, way);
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
#[cfg_attr(verus_only, verus_spec(prices =>
    requires
        stage < STAGES,
        node.first@.len() == node.last@.len() == node.prices@.len() == old(credits)@.len() > 0,
        forall|t: int| 0 < t < old(credits)@.len()
            ==> -MOST_PRICE <= #[trigger] old(credits)@[t] <= MOST_VALUE + STAGES * MOST_PRICE,
    ensures
        final(credits)@.len() == prices.0@.len() == prices.1@.len() == old(credits)@.len(),
        prices.0@[0] == 0 && prices.1@[0] == 0,
        forall|t: int| 0 < t < old(credits)@.len() ==> node.is_priced(
            stage as int, t, #[trigger] old(credits)@[t] as int, prices.0@[t] as int, prices.1@[t] as int),
        forall|t: int| 0 < t < old(credits)@.len()
            ==> #[trigger] final(credits)@[t] == old(credits)@[t] + node.price_early(stage as int, t),
))]
fn price(node: &Node, stage: usize, credits: &mut [i64]) -> (Vec<i32>, Vec<i32>) {
    let (mut gains, mut tolls): (Vec<i32>, Vec<i32>) = (vec![0], vec![0]);
    #[cfg_attr(verus_only, verus_spec(
        invariant
            stage < STAGES,
            node.first@.len() == node.last@.len() == node.prices@.len() == credits@.len() == old(credits)@.len(),
            forall|t: int| 0 < t < credits@.len()
                ==> -MOST_PRICE <= #[trigger] old(credits)@[t] <= MOST_VALUE + STAGES * MOST_PRICE,
            gains@.len() == tolls@.len() == tile,
            gains@[0] == 0 && tolls@[0] == 0,
            forall|t: int| 0 < t < tile ==> node.is_priced(
                stage as int, t, #[trigger] old(credits)@[t] as int, gains@[t] as int, tolls@[t] as int),
            forall|t: int| 0 < t < credits@.len() ==> #[trigger] credits@[t]
                == old(credits)@[t] + if t < tile { node.price_early(stage as int, t) } else { 0 },
    ))]
    for tile in 1..credits.len() {
        let toll = node.toll(stage, tile);
        let (first, last) = (node.first[tile], node.last[tile]);
        let can_capture = first <= stage && stage <= last;
        gains.push(if can_capture {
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

#[cfg_attr(verus_only, verus_verify)]
impl Node {
    /// Allows everything.
    #[cfg_attr(verus_only, verus_spec(node =>
        ensures
            node.prices == prices,
            node.first@.len() == node.last@.len() == prices@.len(),
            forall|tile: int| 0 <= tile < prices@.len() ==> #[trigger] node.first@[tile] == 0,
            forall|tile: int| 0 <= tile < prices@.len() ==> #[trigger] node.last@[tile] == STAGES,
    ))]
    pub(super) fn all(prices: Prices) -> Self {
        let tiles = prices.len();
        Self {
            first: vec![0; tiles],
            last: vec![STAGES; tiles],
            prices,
        }
    }

    /// Takes other prices, unless some are missing. They are advice that nothing proves.
    #[cfg_attr(verus_only, verus_spec(ensures
        final(self).first == old(self).first,
        final(self).last == old(self).last,
        final(self).prices@.len() == old(self).prices@.len(),
    ))]
    pub(super) fn take(&mut self, prices: Prices) {
        if prices.len() == self.prices.len() {
            self.prices = prices;
        }
    }

    /// Returns the price for capturing a tile twice. If some wave has to capture the
    /// tile, the price can be a reward.
    #[cfg_attr(verus_only, verus_spec(price =>
        requires tile < self.last@.len(), tile < self.prices@.len(),
        ensures price == self.price_again(tile as int), -MOST_PRICE <= price <= MOST_PRICE,
    ))]
    pub(super) fn again(&self, tile: usize) -> i64 {
        let least = if self.last[tile] < STAGES {
            -MOST_PRICE
        } else {
            0
        };
        self.prices[tile][AGAIN].clamp(least, MOST_PRICE)
    }

    #[cfg_attr(verus_only, verus_spec(price =>
        requires tile < self.prices@.len(), stage < STAGES,
        ensures price == self.price_early(stage as int, tile as int), 0 <= price <= MOST_PRICE,
    ))]
    pub(super) fn toll(&self, stage: usize, tile: usize) -> i64 {
        if stage == AGAIN {
            0
        } else {
            self.prices[tile][stage].clamp(0, MOST_PRICE)
        }
    }
}

#[cfg_attr(verus_only, verus_verify)]
impl Stage {
    /// Fills the tables, from small trees to large ones.
    #[cfg_attr(verus_only, verus_spec(
        requires
            is_sound(*land),
            old(self).is_priced(*land),
            old(self).is_solved(*land, 1),
        ensures
            final(self).is_like(*old(self)),
            final(self).is_solved(*land, final(self).largest + 1),
    ))]
    fn solve(&mut self, land: &Land) {
        proof! { reveal(is_sound); reveal(Stage::has_wave); }
        let largest = self.largest;
        #[cfg_attr(verus_only, verus_spec(
            invariant
                is_sound(*land),
                largest == self.largest,
                self.is_priced(*land),
                self.is_like(*old(self)),
                self.is_solved(*land, entered as int),
        ))]
        for entered in 1..=largest {
            proof! { reveal(is_sound); }
            let mut level: Vec<Rows> = vec![];
            #[cfg_attr(verus_only, verus_spec(
                invariant
                    1 <= entered <= largest,
                    largest == self.largest,
                    is_sound(*land),
                    self.is_priced(*land),
                    self.is_solved(*land, entered as int),
                    self.has_level(*land, level@, entered as int),
                    land.distances@.len() == land.sides@.len(),
                    forall|tile: int| 0 <= tile < land.sides@.len() ==> #[trigger] land.distances@[tile] <= 0x10_0000,
                    forall|a: int, b: int| 0 <= a <= b < land.sides@.len()
                        ==> #[trigger] land.distances@[a] <= #[trigger] land.distances@[b],
                ensures
                    is_wide(*land, level@, largest + 1 - entered),
                decreases land.sides@.len() - level@.len(),
            ))]
            while level.len() < land.sides.len()
                && land.distances[level.len()] + entered <= largest + 1
            {
                proof! { reveal(is_sound); }
                let rows = self.rows(land, level.len(), entered);
                level.push(rows);
            }
            let mut best = row(NO_TREE);
            let sides = &land.sides[HOME];
            #[cfg_attr(verus_only, verus_spec(
                invariant
                    1 <= entered <= largest <= MOST_ENTERED,
                    is_sound(*land),
                    sides == land.sides@[0],
                    is_within(best@, entered as int),
                    is_wide(*land, level@, largest + 1 - entered),
                    self.has_level(*land, level@, entered as int),
                    forall|k: int| 0 <= k < first
                        ==> is_best(best@, level@, #[trigger] sides@[k], entered as int),
            ))]
            for first in 0..sides.len() {
                proof! { reveal(is_sound); assert(is_side(*land, 0, sides@[first as int])); }
                let side = sides[first];
                let row = level[side.tile].trees[side.back];
                join(&mut best, &row, entered, &self::row(0), 0);
            }
            proof_decl! { let ghost before = *self; }
            self.levels.push(level);
            self.waves.push(best);
            proof! { extend(*land, before, *self, entered as int); }
        }
    }

    /// Finds what the best wave and all `before` it are worth.
    #[cfg_attr(verus_only, verus_spec(best =>
        requires
            target.is_possible(),
            self.has_waves(),
            1 <= left <= target.captures,
            passes <= target.round - target.captures,
            are_bounded(before@, target, left as int),
        ensures
            is_bounded(best, left as int),
            is_worth(*self, target, best, left as int, passes as int, before@),
    ))]
    fn worth(&self, before: &Worths, target: Target, left: usize, passes: usize) -> i64 {
        let captures = target.captures - left;
        let most = target.most_entered(Later { captures, passes });
        if most > self.largest {
            return UNKNOWN;
        }
        let mut best = NEVER;
        #[cfg_attr(verus_only, verus_spec(
            invariant
                target.is_possible(),
                self.has_waves(),
                1 <= left <= target.captures,
                most == most_entered(target.captures as int, target.round as int, target.captures - left, passes as int),
                most <= self.largest,
                are_bounded(before@, target, left as int),
                is_bounded(best, left as int),
                forall|e: int, c: int| 1 <= c <= e < entered
                    ==> is_reached(best, #[trigger] self.waves@[e]@[c], before@[left - c]@[passes + e - c]),
        ))]
        for entered in 1..=most {
            let wave = &self.waves[entered];
            #[cfg_attr(verus_only, verus_spec(
                invariant
                    target.is_possible(),
                    1 <= left <= target.captures,
                    1 <= entered <= most,
                    wave == self.waves@[entered as int],
                    is_within(wave@, entered as int),
                    entered <= MOST_ENTERED,
                    most == most_entered(target.captures as int, target.round as int, target.captures - left, passes as int),
                    are_bounded(before@, target, left as int),
                    is_bounded(best, left as int),
                    forall|e: int, c: int| 1 <= c <= e < entered
                        ==> is_reached(best, #[trigger] self.waves@[e]@[c], before@[left - c]@[passes + e - c]),
                    forall|c: int| 1 <= c < captures
                        ==> is_reached(best, #[trigger] wave@[c], before@[left - c]@[passes + entered - c]),
            ))]
            for captures in 1..=entered {
                let more = before[left - captures][passes + entered - captures];
                let value = wave[captures];
                best = best.max(if more == UNKNOWN {
                    UNKNOWN
                } else {
                    i64::from(value) + more
                });
            }
        }
        best
    }

    /// Finds the best trees with `entered` tiles that start at a tile.
    #[cfg_attr(verus_only, verus_spec(rows =>
        requires
            is_sound(*land),
            self.is_priced(*land),
            self.is_solved(*land, entered as int),
            1 <= entered <= self.largest,
            tile < land.sides@.len(),
            land.distances@[tile as int] + entered <= self.largest + 1,
        ensures
            self.has_rows(*land, rows, tile as int, entered as int),
    ))]
    fn rows(&self, land: &Land, tile: usize, entered: usize) -> Rows {
        let mut rows = Rows {
            trees: [row(NO_TREE); NO_WAY + 1],
            beyond: [[row(NO_TREE); 3]; NO_WAY + 1],
        };
        #[cfg_attr(verus_only, verus_spec(
            invariant
                is_sound(*land),
                self.is_priced(*land),
                self.is_solved(*land, entered as int),
                1 <= entered <= self.largest,
                tile < land.sides@.len(),
                land.distances@[tile as int] + entered <= self.largest + 1,
                forall|b: int| 0 <= b <= NO_WAY ==> is_within(#[trigger] rows.trees[b]@, entered as int),
                forall|b: int| 0 <= b < back && #[trigger] is_place(*land, tile as int, b)
                    ==> self.has_trees(*land, rows.beyond[b], rows.trees[b]@, tile as int, b, entered as int),
        ))]
        for back in 0..=NO_WAY {
            proof! { reveal(is_sound); }
            let is_place =
                back < land.sides[tile].len() || back == NO_WAY && land.distances[tile] == 1;
            if tile != HOME && is_place {
                let (beyond, trees) = self.trees(land, tile, back, entered);
                rows.beyond[back] = beyond;
                rows.trees[back] = trees;
            }
        }
        proof! { reveal(is_sound); }
        rows
    }

    /// Finds the best trees of a tile for one side that leads back, and what they enter
    /// beyond the tile.
    #[cfg_attr(verus_only, verus_spec(found =>
        requires
            is_sound(*land),
            self.is_priced(*land),
            self.is_solved(*land, entered as int),
            1 <= entered <= self.largest,
            is_place(*land, tile as int, back as int),
            land.distances@[tile as int] + entered <= self.largest + 1,
        ensures
            self.has_trees(*land, found.0, found.1@, tile as int, back as int, entered as int),
            is_within(found.1@, entered as int),
    ))]
    fn trees(&self, land: &Land, tile: usize, back: usize, entered: usize) -> ([Row; 3], Row) {
        let sides = &land.sides[tile];
        let less = entered - 1;
        let mut way = ways(sides, back).saturating_sub(1);
        proof! { self.is_covered(*land, tile as int, back as int, way as int, less as int); }
        let mut ways = [row(NO_TREE); 3];
        let mut best = beyond(&self.levels, sides, tile, back, way, less);
        #[cfg_attr(verus_only, verus_spec(
            invariant
                is_sound(*land),
                self.is_priced(*land),
                self.is_solved(*land, entered as int),
                1 <= entered <= self.largest,
                less == entered - 1,
                is_place(*land, tile as int, back as int),
                land.distances@[tile as int] + entered <= self.largest + 1,
                sides == land.sides@[tile as int],
                sides@.len() <= NO_WAY,
                way < ways_of(sides@, back as int) || way == 0,
                best@ == self.beyond_so_far(*land, ways, tile as int, back as int, way as int, less as int),
                is_within(best@, less as int),
                forall|w: int| way <= w < ways_of(sides@, back as int) - 1
                    ==> #[trigger] self.has_ways(*land, ways, tile as int, back as int, w, entered as int),
            decreases way,
        ))]
        while way > 0 {
            way -= 1;
            proof_decl! { let ghost before = ways; }
            best = self.widen(land, tile, back, way, less, &best);
            ways[way] = best;
            proof! {
                assert forall|w: int| way <= w < ways_of(sides@, back as int) - 1
                    implies #[trigger] self.has_ways(*land, ways, tile as int, back as int, w, entered as int) by {
                    assert(w > way ==> self.has_ways(*land, before, tile as int, back as int, w, entered as int));
                }
            }
        }
        (ways, enter(&best, less, self.gains[tile], self.tolls[tile]))
    }

    /// Adds another way to the best that `narrow` has for the ways after it.
    #[cfg_attr(verus_only, verus_spec(best =>
        requires
            is_sound(*land),
            self.is_solved(*land, less + 1),
            less < self.largest <= MOST_ENTERED,
            is_place(*land, tile as int, back as int),
            land.distances@[tile as int] + less <= self.largest,
            way + 1 < ways_of(land.sides@[tile as int]@, back as int),
            is_within(narrow@, less as int),
        ensures
            is_within(best@, less as int),
            has_sums(best@, row_of(0), 0, narrow@, less as int),
            forall|h: int| 1 <= h <= less
                ==> #[trigger] self.has_split(*land, best@, tile as int, back as int, way as int, h, less - h),
    ))]
    #[rustfmt::skip]
    fn widen(&self, land: &Land, tile: usize, back: usize, way: usize, less: usize, narrow: &Row) -> Row {
        let sides = &land.sides[tile];
        proof! { reveal(is_sound); }
        let side = onward(sides, back, way);
        let mut best = row(NO_TREE);
        join(&mut best, &row(0), 0, narrow, less);
        #[cfg_attr(verus_only, verus_spec(
            invariant
                is_sound(*land),
                self.is_solved(*land, less + 1),
                less < self.largest <= MOST_ENTERED,
                is_place(*land, tile as int, back as int),
                land.distances@[tile as int] + less <= self.largest,
                way + 1 < ways_of(land.sides@[tile as int]@, back as int),
                sides == land.sides@[tile as int],
                side == side_of(sides@, back as int, way as int),
                is_within(best@, less as int),
                has_sums(best@, row_of(0), 0, narrow@, less as int),
                forall|h: int| 1 <= h < here
                    ==> #[trigger] self.has_split(*land, best@, tile as int, back as int, way as int, h, less - h),
        ))]
        for here in 1..=less {
            let rest = less - here;
            proof! {
                self.is_covered(*land, tile as int, back as int, way + 1, rest as int);
                self.is_tree_covered(*land, tile as int, back as int, way as int, here as int);
            }
            let others = beyond(&self.levels, sides, tile, back, way + 1, rest);
            proof_decl! { let ghost before = best@; }
            join(&mut best, &tree(&self.levels, side, here), here, &others, rest);
            proof! {
                assert forall|h: int| 1 <= h < here
                    implies #[trigger] self.has_split(*land, best@, tile as int, back as int, way as int, h, less - h) by {
                    assert(self.has_split(*land, before, tile as int, back as int, way as int, h, less - h));
                }
            }
        }
        best
    }
}

/// Adds a tile to trees that enter `less` tiles beyond it.
#[cfg_attr(verus_only, verus_spec(trees =>
    requires
        less < MOST_ENTERED,
        is_within(beyond@, less as int),
        -FORBIDDEN <= gain <= MOST_GAIN,
        0 <= toll <= FORBIDDEN,
    ensures
        is_within(trees@, less + 1),
        is_entered(trees@, beyond@, less as int, gain as int, toll as int),
))]
fn enter(beyond: &Row, less: usize, gain: i32, toll: i32) -> Row {
    let mut trees = row(NO_TREE);
    #[cfg_attr(verus_only, verus_spec(
        invariant
            less < MOST_ENTERED,
            is_within(beyond@, less as int),
            -FORBIDDEN <= gain <= MOST_GAIN,
            0 <= toll <= FORBIDDEN,
            is_within(trees@, less + 1),
            is_entered(trees@, beyond@, captures - 1, gain as int, toll as int),
    ))]
    for captures in 0..=less {
        let value = beyond[captures];
        trees[captures] = trees[captures].max(value - toll);
        trees[captures + 1] = trees[captures + 1].max(value + gain);
    }
    trees
}

/// Returns a row that is empty but for its first value.
#[cfg_attr(verus_only, verus_spec(row => ensures row@ == row_of(first)))]
fn row(first: i32) -> Row {
    let mut row = [NO_TREE; MOST_ENTERED + 1];
    row[0] = first;
    proof! { assert(row@ =~= row_of(first)); }
    row
}

/// Returns how many sides of a tile do not lead back.
#[cfg_attr(verus_only, verus_spec(ways => ensures ways == ways_of(sides@, back as int)))]
fn ways(sides: &[Side], back: usize) -> usize {
    if back < sides.len() {
        sides.len() - 1
    } else {
        sides.len()
    }
}

/// Returns the side of a way that does not lead back.
#[cfg_attr(verus_only, verus_spec(side =>
    requires
        way < ways_of(sides@, back as int),
        sides@.len() <= NO_WAY,
    ensures side == side_of(sides@, back as int, way as int),
))]
fn onward(sides: &[Side], back: usize, way: usize) -> Side {
    if way < back {
        sides[way]
    } else {
        sides[way + 1]
    }
}

/// Returns the best trees with `entered` tiles beyond a side.
#[cfg_attr(verus_only, verus_spec(best =>
    requires
        side.back <= NO_WAY,
        entered > 0 ==> entered < levels@.len() && side.tile < levels@[entered as int]@.len(),
    ensures
        best@ == tree_row(levels@, side, entered as int),
))]
fn tree(levels: &[Vec<Rows>], side: Side, entered: usize) -> Row {
    if entered == 0 {
        row(0)
    } else {
        levels[entered][side.tile].trees[side.back]
    }
}

/// Returns the best `entered` tiles that a tree enters beyond a tile, through the ways
/// from `way` on.
#[cfg_attr(verus_only, verus_spec(best =>
    requires
        entered < MOST_ENTERED,
        sides@.len() <= NO_WAY,
        back <= NO_WAY,
        way <= ways_of(sides@, back as int),
        way + 1 == ways_of(sides@, back as int) ==> {
            let side = side_of(sides@, back as int, way as int);
            &&& side.back <= NO_WAY
            &&& entered > 0 ==> entered < levels@.len() && side.tile < levels@[entered as int]@.len()
        },
        way + 1 < ways_of(sides@, back as int) ==> entered + 1 < levels@.len() && tile < levels@[entered + 1]@.len(),
    ensures
        best@ == beyond_row(levels@, sides@, tile as int, back as int, way as int, entered as int),
))]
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
        row(if entered == 0 { 0 } else { NO_TREE })
    } else if way + 1 == ways {
        tree(levels, onward(sides, back, way), entered)
    } else {
        levels[entered + 1][tile].beyond[back][way]
    }
}

/// Raises `best` to the best sums of both, where the numbers of captures add up.
#[cfg_attr(verus_only, verus_spec(
    requires
        here + rest <= MOST_ENTERED,
        is_within(one@, here as int),
        is_within(other@, rest as int),
        is_within(old(best)@, here + rest),
    ensures
        is_within(final(best)@, here + rest),
        is_above(final(best)@, old(best)@),
        has_sums(final(best)@, one@, here as int, other@, rest as int),
))]
fn join(best: &mut Row, one: &Row, here: usize, other: &Row, rest: usize) {
    #[cfg_attr(verus_only, verus_spec(
        invariant
            here + rest <= MOST_ENTERED,
            is_within(one@, here as int),
            is_within(other@, rest as int),
            is_within(best@, here + rest),
            is_above(best@, old(best)@),
            has_sums(best@, one@, captures - 1, other@, rest as int),
    ))]
    for captures in 0..=here {
        #[cfg_attr(verus_only, verus_spec(
            invariant
                captures <= here,
                here + rest <= MOST_ENTERED,
                is_within(one@, here as int),
                is_within(other@, rest as int),
                is_within(best@, here + rest),
                is_above(best@, old(best)@),
                has_sums(best@, one@, captures - 1, other@, rest as int),
                forall|b: int| 0 <= b < more ==> best[captures + b] >= one[captures as int] + #[trigger] other[b],
        ))]
        for more in 0..=rest {
            let sum = one[captures] + other[more];
            if sum > best[captures + more] {
                best[captures + more] = sum;
            }
        }
    }
}

/// Finds what a wave of a stage and all before it are worth. `next` has the same for the
/// stage before it in the round, unless the waves before it are in the same stage.
#[cfg_attr(verus_only, verus_spec(worths =>
    requires
        target.is_possible(),
        stage.has_waves(),
        next.is_some() ==> are_bounded(next.unwrap()@, target, target.captures + 1),
    ensures
        are_worths(*stage, target, worths@, if next.is_some() { next.unwrap()@ } else { worths@ }),
))]
fn solve_waves(stage: &Stage, next: Option<&Worths>, target: Target) -> Worths {
    let width = target.round - target.captures + 1;
    let mut worths: Worths = vec![vec![0; width]];
    #[cfg_attr(verus_only, verus_spec(
        invariant
            target.is_possible(),
            stage.has_waves(),
            width == target.round - target.captures + 1,
            next.is_some() ==> are_bounded(next.unwrap()@, target, target.captures + 1),
            worths@.len() == left,
            are_bounded(worths@, target, left as int),
            are_worths_below(*stage, target, worths@, left as int, if next.is_some() { next.unwrap()@ } else { worths@ }),
    ))]
    for left in 1..=target.captures {
        let mut row: Vec<i64> = vec![];
        #[cfg_attr(verus_only, verus_spec(
            invariant
                target.is_possible(),
                stage.has_waves(),
                width == target.round - target.captures + 1,
                1 <= left <= target.captures,
                next.is_some() ==> are_bounded(next.unwrap()@, target, target.captures + 1),
                are_bounded(worths@, target, left as int),
                row@.len() == passes,
                forall|p: int| 0 <= p < passes ==> is_bounded(#[trigger] row@[p], left as int),
                forall|p: int| 0 <= p < passes ==> is_worth(
                    *stage, target, #[trigger] row@[p], left as int, p, if next.is_some() { next.unwrap()@ } else { worths@ }),
        ))]
        for passes in 0..width {
            let before = match next {
                Some(next) => next,
                None => &worths,
            };
            row.push(stage.worth(before, target, left, passes));
        }
        proof! {
            more_worths(*stage, target, worths@, row, if next.is_some() { Some(next.unwrap()@) } else { None });
        }
        worths.push(row);
    }
    worths
}

/// The best values of several trees together, by size.
#[derive(Debug, Clone)]
pub(super) struct Trees(Vec<Row>);

impl Trees {
    pub(super) fn none(most: usize) -> Self {
        let mut rows = vec![row(NO_TREE); most + 1];
        rows[0] = row(0);
        Self(rows)
    }

    /// Adds a tree, for up to `most` tiles in total.
    pub(super) fn with(&self, tree: impl Fn(usize) -> Row, most: usize) -> Self {
        let mut all = vec![row(NO_TREE); most + 1];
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
