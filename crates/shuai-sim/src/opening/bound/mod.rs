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
pub(super) const UNKNOWN: i64 = i64::MAX;
/// The value of a tree that cannot be. It is small enough to add two.
#[cfg_attr(verus_only, verus_verify)]
pub(super) const NO_TREE: i32 = -0x2000_0000;
/// The highest value of a tile. It leaves room for prices in an `i32`.
#[cfg_attr(verus_only, verus_verify)]
pub(super) const MOST_VALUE: i64 = 0x4_0000;
#[cfg_attr(verus_only, verus_verify)]
pub(super) const MOST_PRICE: i64 = 0x20_0000;
/// The most tiles that a wave can enter for the tables to cover it.
#[cfg_attr(verus_only, verus_verify)]
pub(super) const MOST_ENTERED: usize = 16;
/// Waves with prices of their own, from the last one. Earlier waves pass for free.
#[cfg_attr(verus_only, verus_verify)]
pub(super) const STAGES: usize = 6;

/// The best values by the number of captures.
pub(super) type Row = [i32; MOST_ENTERED + 1];

/// The best trees of one size at one tile, by the side that leads back.
#[cfg_attr(verus_only, verus_verify)]
#[derive(Debug, Clone, Copy)]
pub(super) struct Rows {
    pub(super) trees: [Row; NO_WAY + 1],
    /// The best of a size less without the tile itself, by the first way on to use.
    pub(super) beyond: [[Row; 3]; NO_WAY + 1],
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
pub(super) struct Stage {
    /// The most tiles that a wave of this stage enters.
    pub(super) largest: usize,
    /// What capturing each tile is worth, and what passing it costs.
    pub(super) gains: Vec<i32>,
    pub(super) tolls: Vec<i32>,
    /// The best trees by size and tile.
    pub(super) levels: Vec<Vec<Rows>>,
    /// The sides of the general, where every wave starts.
    pub(super) starts: Vec<Open>,
}

/// A tile that a wave can enter next, at the end of a list of them.
#[cfg_attr(verus_only, verus_verify)]
#[derive(Debug)]
pub(super) struct Open {
    pub(super) side: Side,
    /// The best trees that start at the tiles of the list up to this one, by size.
    pub(super) trees: Vec<Row>,
}

/// What a wave and all before it are worth, by the captures left for them and the passes
/// after them.
pub(super) type Worths = Vec<Vec<i64>>;

/// How often a plan does something on each tile, by stage.
pub(super) struct Usage {
    pub(super) captures: Vec<Vec<i64>>,
    pub(super) passes: Vec<Vec<i64>>,
}

/// The bound for all plans with some prices.
#[cfg_attr(verus_only, verus_verify)]
#[derive(Debug)]
pub(super) struct Bound<'a> {
    pub(super) land: &'a Land,
    pub(super) target: Target,
    pub(super) stages: Vec<Stage>,
    /// For each stage, what its waves and all before them are worth.
    pub(super) earlier: Vec<Worths>,
    /// What every plan gets back for the prices that it pays.
    pub(super) refund: i64,
}

#[cfg_attr(verus_only, verus_verify)]
impl<'a> Bound<'a> {
    #[cfg_attr(verus_only, verus_spec(bound =>
        requires
            is_sound(*land),
            target.is_possible(),
            prices@.len() == land.sides@.len(),
            are_values(*land, values@),
        ensures
            bound.is_right(*land, target, prices@, values@),
            bound.has_value(),
            bound.is_usable(),
            bound.land == land,
    ))]
    #[expect(clippy::too_many_lines, reason = "most lines are for the proofs")]
    pub(super) fn new(land: &'a Land, target: Target, values: &[i64], prices: &Prices) -> Self {
        proof! { reveal(is_sound); reveal_with_fuel(total, 2); }
        let tiles = land.sides.len();
        let mut refund = 0;
        let mut credits: Vec<i64> = vec![0];
        #[cfg_attr(verus_only, verus_spec(
            invariant
                tiles == land.sides@.len() <= 0x10_0000,
                prices@.len() == land.sides@.len(),
                are_values(*land, values@),
                refund == total(refunds(prices@), tile as nat),
                -tile * 0x20_0000 <= refund <= tile * 0x20_0000,
                are_credits(credits@, prices@, values@, 0, tile as int),
        ))]
        for tile in 1..tiles {
            let again = again(&prices[tile]);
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
                prices@.len() == land.sides@.len(),
                are_values(*land, values@),
                reach <= target.captures,
                stages@.len() == stage,
                stage < STAGES ==> are_credits(credits@, prices@, values@, stage as int, tiles as int),
                forall|i: int| 0 <= i < stage ==> (#[trigger] stages@[i]).is_right(*land, prices@, values@, i),
        ))]
        for stage in 0..STAGES {
            let mut largest = target.largest_wave();
            if stage + 1 < STAGES {
                largest = largest.min((target.round + reach).saturating_sub(2 * target.captures));
            }
            reach = (reach + largest).min(target.captures);
            proof! {
                assert forall|t: int| 0 < t < tiles implies -MOST_PRICE <= #[trigger] credits@[t] <= MOST_VALUE + STAGES * MOST_PRICE by {
                    credits_are_small(prices@, values@, stage as int, t);
                }
            }
            proof_decl! { let ghost before = credits@; }
            let (gains, tolls) = price(prices, stage, &mut credits);
            proof! {
                assert forall|t: int| #![trigger gains@[t]] #![trigger tolls@[t]] 0 < t < tiles
                    implies gains@[t] == credit(prices@, values@, stage as int, t)
                    && tolls@[t] == toll_of(prices@, stage as int, t) && -MOST_PRICE <= gains@[t] <= MOST_GAIN
                    && 0 <= tolls@[t] <= MOST_PRICE by {
                    assert(gains@[t] == before[t]);
                }
            }
            let mut next = Stage {
                largest,
                gains,
                tolls,
                levels: vec![vec![]],
                starts: vec![],
            };
            proof! { assert(next.levels@[0]@.len() == 0); }
            next.solve(land);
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
                forall|i: int| 0 <= i < STAGES ==> (#[trigger] stages@[i]).is_right(*land, prices@, values@, i),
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
        proof! {
            assert forall|i: int| 0 <= i < STAGES implies (#[trigger] earlier@[i])@.len() == target.captures + 1
                && are_bounded(earlier@[i]@, target, target.captures + 1) by {
                assert(stages@[i].is_right(*land, prices@, values@, i));
            }
        }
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

#[cfg_attr(verus_only, verus_verify)]
impl Bound<'_> {
    /// Returns whether the tables cover a wave of up to `entered` tiles.
    #[cfg_attr(verus_only, verus_spec(is_covered =>
        requires self.is_usable(),
        ensures is_covered == (entered <= self.stage_at(wave as int).largest),
    ))]
    pub(super) fn covers(&self, wave: usize, entered: usize) -> bool {
        entered <= self.stage(wave).largest
    }

    /// Returns the most that `wave` and all before it can add.
    #[cfg_attr(verus_only, verus_spec(worth =>
        requires self.is_usable(),
        ensures
            worth == self.worth_before(wave as int, later.captures as int, later.passes as int),
            worth == UNKNOWN || NEVER <= worth <= 0x20_0000_0000,
    ))]
    pub(super) fn earlier(&self, wave: usize, later: Later) -> i64 {
        let stage = if wave < STAGES { wave } else { STAGES - 1 };
        let worths = &self.earlier[stage];
        if later.captures > self.target.captures {
            return NEVER;
        }
        let worths = &worths[self.target.captures - later.captures];
        if later.passes < worths.len() {
            worths[later.passes]
        } else {
            NEVER
        }
    }

    /// Returns what entering one tile adds to a plan.
    #[cfg_attr(verus_only, verus_spec(value =>
        requires self.is_usable(), tile < self.land.sides@.len(),
        ensures
            value == if captures { self.stage_at(wave as int).gains@[tile as int] as int }
                else { -self.stage_at(wave as int).tolls@[tile as int] },
            -MOST_PRICE <= value <= MOST_GAIN,
    ))]
    pub(super) fn enter(&self, wave: usize, tile: usize, captures: bool) -> i64 {
        let stage = self.stage(wave);
        if captures {
            i64::from(stage.gains[tile])
        } else {
            -i64::from(stage.tolls[tile])
        }
    }

    /// Returns the best trees of up to `most` tiles when a wave can also start one beyond
    /// a side, next to those that it could enter `before`.
    #[cfg_attr(verus_only, verus_spec(trees =>
        requires
            self.is_usable(),
            side.back <= NO_WAY,
            most <= self.stage_at(wave as int).largest,
            are_within(before@, most as int),
        ensures
            is_opened(self.stage_at(wave as int).levels@, before@, trees@, side, most as int),
    ))]
    pub(super) fn open(&self, wave: usize, before: &[Row], side: Side, most: usize) -> Vec<Row> {
        self.stage(wave).open(before, side, most)
    }

    /// Returns the most that `entered` more tiles, in the best `trees`, and all earlier
    /// waves can add.
    #[cfg_attr(verus_only, verus_spec(best =>
        requires
            self.is_usable(),
            entered <= MOST_ENTERED,
            are_within(trees@, entered as int),
            later.captures <= 1000,
            later.passes <= 1000,
        ensures
            forall|c: int| 0 <= c <= entered ==> is_reached(best, #[trigger] rows_at(trees@, entered as int)[c],
                self.worth_before(wave + 1, later.captures + c, later.passes + entered - c)),
    ))]
    pub(super) fn finish(&self, wave: usize, trees: &[Row], entered: usize, later: Later) -> i64 {
        let row = best_trees(trees, entered);
        let mut best = NEVER;
        // All waves before the last stages share one.
        let before = if wave < STAGES { wave + 1 } else { wave };
        #[cfg_attr(verus_only, verus_spec(
            invariant
                self.is_usable(),
                before == if wave < STAGES { wave + 1 } else { wave as int },
                entered <= MOST_ENTERED,
                row@ == rows_at(trees@, entered as int),
                is_within(row@, entered as int),
                later.captures <= 1000,
                later.passes <= 1000,
                forall|c: int| 0 <= c < captures ==> is_reached(best, #[trigger] row@[c],
                    self.worth_before(wave + 1, later.captures + c, later.passes + entered - c)),
        ))]
        for captures in 0..=entered {
            let more = self.earlier(before, later.after((entered, captures)));
            let value = i64::from(row[captures]);
            best = best.max(if more == UNKNOWN {
                UNKNOWN
            } else {
                value + more
            });
        }
        best
    }

    #[cfg_attr(verus_only, verus_spec(stage =>
        requires self.is_usable(),
        ensures
            *stage == self.stage_at(wave as int),
            stage.is_priced(*self.land),
            stage.has_sizes(),
    ))]
    fn stage(&self, wave: usize) -> &Stage {
        proof! { self.stage_at(wave as int).sizes_are_within(*self.land); }
        &self.stages[if wave < STAGES { wave } else { STAGES - 1 }]
    }
}

impl Bound<'_> {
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
                    let value = i64::from(best_trees(last_trees(&stage.starts), size.0)[size.1]);
                    (value + self.earlier(wave + 1, later.after(size)), size)
                })
                .max();
            let Some((_, size)) = best else { break };
            let mut left = size;
            for last in (0..stage.starts.len()).rev() {
                let start = stage.starts[last].side;
                let best = best_trees(&stage.starts[last].trees, left.0)[left.1];
                let split = splits(left).find(|&(here, others)| {
                    has_tree(&stage.levels, start, here.0)
                        && tree(&stage.levels, start, here.0)[here.1]
                            + best_trees(last_trees(&stage.starts[..last]), others.0)[others.1]
                            == best
                });
                let Some((here, others)) = split else { break };
                if here.0 > 0 {
                    self.trace(wave.min(STAGES - 1), start, here, &mut usage);
                }
                left = others;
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
}

/// Returns what capturing each tile is worth in a stage, and what passing it costs.
///
/// A capture also gets the prices back that later waves may have to pay on the tile.
/// `credits` starts with the value without them, and grows with every stage.
#[expect(
    clippy::cast_possible_truncation,
    reason = "prices and values are small"
)]
#[cfg_attr(verus_only, verus_spec(priced =>
    requires
        stage < STAGES,
        prices@.len() == old(credits)@.len() > 0,
        forall|t: int| 0 < t < old(credits)@.len()
            ==> -MOST_PRICE <= #[trigger] old(credits)@[t] <= MOST_VALUE + STAGES * MOST_PRICE,
    ensures
        final(credits)@.len() == priced.0@.len() == priced.1@.len() == old(credits)@.len(),
        priced.0@[0] == 0 && priced.1@[0] == 0,
        forall|t: int| 0 < t < old(credits)@.len() ==> #[trigger] priced.0@[t] == old(credits)@[t],
        forall|t: int| 0 < t < old(credits)@.len() ==> #[trigger] priced.1@[t] == toll_of(prices@, stage as int, t),
        forall|t: int| 0 < t < old(credits)@.len()
            ==> #[trigger] final(credits)@[t] == old(credits)@[t] + toll_of(prices@, stage as int, t),
))]
fn price(prices: &Prices, stage: usize, credits: &mut [i64]) -> (Vec<i32>, Vec<i32>) {
    let (mut gains, mut tolls): (Vec<i32>, Vec<i32>) = (vec![0], vec![0]);
    #[cfg_attr(verus_only, verus_spec(
        invariant
            stage < STAGES,
            prices@.len() == credits@.len() == old(credits)@.len(),
            forall|t: int| 0 < t < credits@.len()
                ==> -MOST_PRICE <= #[trigger] old(credits)@[t] <= MOST_VALUE + STAGES * MOST_PRICE,
            gains@.len() == tolls@.len() == tile,
            gains@[0] == 0 && tolls@[0] == 0,
            forall|t: int| 0 < t < tile ==> #[trigger] gains@[t] == old(credits)@[t],
            forall|t: int| 0 < t < tile ==> #[trigger] tolls@[t] == toll_of(prices@, stage as int, t),
            forall|t: int| 0 < t < credits@.len() ==> #[trigger] credits@[t]
                == old(credits)@[t] + if t < tile { toll_of(prices@, stage as int, t) } else { 0 },
    ))]
    for tile in 1..credits.len() {
        let toll = toll(&prices[tile], stage);
        gains.push(credits[tile] as i32);
        tolls.push(toll as i32);
        credits[tile] += toll;
    }
    (gains, tolls)
}

/// Returns the price for capturing a tile twice.
#[cfg_attr(verus_only, verus_spec(price =>
    ensures price == clamped(prices@[AGAIN as int] as int), 0 <= price <= MOST_PRICE,
))]
pub(super) fn again(prices: &[i64; STAGES]) -> i64 {
    prices[AGAIN].clamp(0, MOST_PRICE)
}

/// Returns the price for passing a tile in a stage before any wave captures it.
#[cfg_attr(verus_only, verus_spec(price =>
    requires stage < STAGES,
    ensures
        price == if stage == AGAIN { 0 } else { clamped(prices@[stage as int] as int) },
        0 <= price <= MOST_PRICE,
))]
pub(super) fn toll(prices: &[i64; STAGES], stage: usize) -> i64 {
    if stage == AGAIN {
        0
    } else {
        prices[stage].clamp(0, MOST_PRICE)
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
            final(self).has_waves(),
            final(self).has_starts(*land),
    ))]
    fn solve(&mut self, land: &Land) {
        proof! { reveal(is_sound); reveal(Stage::has_size); }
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
            proof_decl! { let ghost before = *self; }
            self.levels.push(level);
            proof! { extend(*land, before, *self, entered as int); }
        }
        let sides = &land.sides[HOME];
        let mut starts: Vec<Open> = vec![];
        #[cfg_attr(verus_only, verus_spec(
            invariant
                is_sound(*land),
                largest == self.largest,
                self.is_priced(*land),
                self.is_like(*old(self)),
                self.is_solved(*land, largest + 1),
                sides == land.sides@[0],
                starts@.len() == first,
                forall|i: int| 0 <= i < first ==> (#[trigger] starts@[i]).side == sides@[i],
                is_list(self.levels@, starts@, largest as int),
        ))]
        for first in 0..sides.len() {
            proof! { reveal(is_sound); assert(is_side(*land, 0, sides@[first as int])); self.sizes_are_within(*land); }
            let side = sides[first];
            let trees = self.open(last_trees(&starts), side, largest);
            starts.push(Open { side, trees });
        }
        proof_decl! { let ghost before = *self; }
        self.starts = starts;
        proof! { same_sizes(*land, before, *self, largest + 1); }
    }

    /// Returns the best trees of up to `most` tiles that start beyond a side or at the tiles
    /// of `before`.
    #[cfg_attr(verus_only, verus_spec(trees =>
        requires
            self.has_sizes(),
            side.back <= NO_WAY,
            most <= self.largest,
            are_within(before@, most as int),
        ensures
            is_opened(self.levels@, before@, trees@, side, most as int),
            trees@.len() == most + 1,
    ))]
    fn open(&self, before: &[Row], side: Side, most: usize) -> Vec<Row> {
        let mut trees = vec![row(NO_TREE); most + 1];
        #[cfg_attr(verus_only, verus_spec(
            invariant
                self.has_sizes(),
                side.back <= NO_WAY,
                most <= self.largest,
                are_within(before@, most as int),
                are_within(trees@, most as int),
                trees@.len() == most + 1,
                forall|h: int, r: int| 0 <= h < here && 0 <= r && h + r <= most && #[trigger] is_there(self.levels@, side, h)
                    ==> has_sums(trees@[h + r]@, tree_row(self.levels@, side, h), h, #[trigger] rows_at(before@, r), r),
        ))]
        for here in 0..=most {
            if !has_tree(&self.levels, side, here) {
                continue;
            }
            let tree = tree(&self.levels, side, here);
            #[cfg_attr(verus_only, verus_spec(
                invariant
                    here <= most <= self.largest <= MOST_ENTERED,
                    is_there(self.levels@, side, here as int),
                    tree@ == tree_row(self.levels@, side, here as int),
                    is_within(tree@, here as int),
                    are_within(before@, most as int),
                    are_within(trees@, most as int),
                    trees@.len() == most + 1,
                    forall|h: int, r: int| 0 <= h <= here && 0 <= r && h + r <= most && (h < here || r < rest)
                        && #[trigger] is_there(self.levels@, side, h)
                        ==> has_sums(trees@[h + r]@, tree_row(self.levels@, side, h), h, #[trigger] rows_at(before@, r), r),
            ))]
            for rest in 0..=most - here {
                let others = best_trees(before, rest);
                proof_decl! { let ghost old = trees@; }
                join(&mut trees[here + rest], &tree, here, &others, rest);
                proof! {
                    let size = here + rest;
                    assert forall|e: int| 0 <= e <= most implies is_within(#[trigger] trees@[e]@, e) by {
                        assert(is_within(old[e]@, e));
                    }
                    assert forall|h: int, r: int| 0 <= h <= here && 0 <= r && h + r <= most && (h < here || r < rest + 1)
                        && #[trigger] is_there(self.levels@, side, h)
                        implies has_sums(trees@[h + r]@, tree_row(self.levels@, side, h), h, #[trigger] rows_at(before@, r), r) by {
                        if h < here || r < rest {
                            assert(has_sums(old[h + r]@, tree_row(self.levels@, side, h), h, rows_at(before@, r), r));
                            assert(is_above(trees@[h + r]@, old[h + r]@));
                        }
                    }
                }
            }
        }
        trees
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
                    ==> is_reached(best, #[trigger] self.wave(e)[c], before@[left - c]@[passes + e - c] as int),
        ))]
        for entered in 1..=most {
            let wave = best_trees(last_trees(&self.starts), entered);
            #[cfg_attr(verus_only, verus_spec(
                invariant
                    target.is_possible(),
                    1 <= left <= target.captures,
                    1 <= entered <= most,
                    wave@ == self.wave(entered as int),
                    is_within(wave@, entered as int),
                    entered <= MOST_ENTERED,
                    most == most_entered(target.captures as int, target.round as int, target.captures - left, passes as int),
                    are_bounded(before@, target, left as int),
                    is_bounded(best, left as int),
                    forall|e: int, c: int| 1 <= c <= e < entered
                        ==> is_reached(best, #[trigger] self.wave(e)[c], before@[left - c]@[passes + e - c] as int),
                    forall|c: int| 1 <= c < captures
                        ==> is_reached(best, #[trigger] wave@[c], before@[left - c]@[passes + entered - c] as int),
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
        -MOST_PRICE <= gain <= MOST_GAIN,
        0 <= toll <= MOST_PRICE,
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
            -MOST_PRICE <= gain <= MOST_GAIN,
            0 <= toll <= MOST_PRICE,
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

/// Returns the best trees at all tiles of a list, or nothing if it is empty.
#[cfg_attr(verus_only, verus_spec(trees => ensures trees@ == trees_before(open@, open@.len() as int)))]
pub(super) fn last_trees(open: &[Open]) -> &[Row] {
    if open.is_empty() {
        &[]
    } else {
        &open[open.len() - 1].trees
    }
}

/// Returns the best trees with `entered` tiles. Without any, only nothing can be entered.
#[cfg_attr(verus_only, verus_spec(best =>
    requires trees@.len() == 0 || entered < trees@.len(),
    ensures best@ == rows_at(trees@, entered as int),
))]
fn best_trees(trees: &[Row], entered: usize) -> Row {
    if trees.is_empty() {
        row(if entered == 0 { 0 } else { NO_TREE })
    } else {
        trees[entered]
    }
}

/// Returns whether the tables have trees of a size beyond a side.
#[cfg_attr(verus_only, verus_spec(is => ensures is == is_there(levels@, side, entered as int)))]
fn has_tree(levels: &[Vec<Rows>], side: Side, entered: usize) -> bool {
    entered == 0 || entered < levels.len() && side.tile < levels[entered].len()
}

/// Lists the ways to divide a size between a branch and the rest.
fn splits((entered, captures): Size) -> impl Iterator<Item = (Size, Size)> {
    (0..=entered).flat_map(move |here| {
        (captures.saturating_sub(entered - here)..=captures.min(here))
            .map(move |some| ((here, some), (entered - here, captures - some)))
    })
}
