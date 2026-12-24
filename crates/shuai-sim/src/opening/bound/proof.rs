//! Why the tables of the bound miss no plan. Only `just prove` reads this.

use super::super::proof::*;
use super::*;

verus! {

/// More than a tile can add to a tree.
pub(in crate::opening) spec const MOST_GAIN: int = 0x100_0000;

/// What the tables expect of a land.
#[verifier::opaque]
pub(in crate::opening) open spec fn is_sound(land: Land) -> bool {
    let (sides, distances) = (land.sides@, land.distances@);
    &&& 0 < sides.len() == distances.len() <= 0x10_0000
    &&& forall|a: int, b: int| 0 <= a <= b < sides.len() ==> #[trigger] distances[a] <= #[trigger] distances[b]
    &&& distances[0] == 0
    &&& forall|tile: int| 0 < tile < sides.len() ==> #[trigger] distances[tile] >= 1
    &&& forall|tile: int| 0 <= tile < sides.len() ==> #[trigger] distances[tile] <= 0x10_0000
    &&& forall|tile: int| 0 <= tile < sides.len() ==> (#[trigger] sides[tile])@.len() <= NO_WAY
    &&& forall|tile: int, k: int| 0 <= tile < sides.len() && 0 <= k < sides[tile]@.len()
        ==> is_side(land, tile, #[trigger] sides[tile]@[k])
}

pub(in crate::opening) open spec fn is_side(land: Land, from: int, side: Side) -> bool {
    &&& 0 < side.tile < land.sides@.len()
    &&& land.distances@[side.tile as int] <= land.distances@[from] + 1
    &&& if from == HOME {
        side.back == NO_WAY && land.distances@[side.tile as int] == 1
    } else {
        &&& side.back < land.sides@[side.tile as int]@.len()
        &&& land.sides@[side.tile as int]@[side.back as int].tile == from
    }
}

/// Whether a tree can start at a tile with a side that leads back.
pub(in crate::opening) open spec fn is_place(land: Land, tile: int, back: int) -> bool {
    &&& 0 < tile < land.sides@.len()
    &&& 0 <= back < land.sides@[tile]@.len() || back == NO_WAY && land.distances@[tile] == 1
}

pub(in crate::opening) open spec fn ways_of(sides: Seq<Side>, back: int) -> int {
    if back < sides.len() { sides.len() - 1 } else { sides.len() as int }
}

pub(in crate::opening) open spec fn side_of(sides: Seq<Side>, back: int, way: int) -> Side {
    if way < back { sides[way] } else { sides[way + 1] }
}

pub(in crate::opening) open spec fn row_of(first: i32) -> Seq<i32> {
    Seq::new(17, |c: int| if c == 0 { first } else { NO_TREE })
}

pub(in crate::opening) open spec fn is_within(row: Seq<i32>, entered: int) -> bool {
    forall|c: int| 0 <= c <= MOST_ENTERED ==> NO_TREE <= #[trigger] row[c] <= entered * 0x100_0000
}

pub(in crate::opening) open spec fn is_above(best: Seq<i32>, row: Seq<i32>) -> bool {
    forall|c: int| #![trigger best[c]] #![trigger row[c]] 0 <= c <= MOST_ENTERED ==> best[c] >= row[c]
}

pub(in crate::opening) open spec fn has_sums(best: Seq<i32>, one: Seq<i32>, here: int, other: Seq<i32>, rest: int) -> bool {
    forall|a: int, b: int| 0 <= a <= here && 0 <= b <= rest
        ==> best[a + b] >= #[trigger] one[a] + #[trigger] other[b]
}

pub(in crate::opening) open spec fn tree_row(levels: Seq<Vec<Rows>>, side: Side, entered: int) -> Seq<i32> {
    if entered == 0 { row_of(0) } else { levels[entered]@[side.tile as int].trees[side.back as int]@ }
}

pub(in crate::opening) open spec fn beyond_row(
    levels: Seq<Vec<Rows>>, sides: Seq<Side>, tile: int, back: int, way: int, entered: int,
) -> Seq<i32> {
    if way == ways_of(sides, back) {
        row_of(if entered == 0 { 0 } else { NO_TREE })
    } else if way + 1 == ways_of(sides, back) {
        tree_row(levels, side_of(sides, back, way), entered)
    } else {
        levels[entered + 1]@[tile].beyond[back][way]@
    }
}

/// The best trees of a list that starts at an index.
pub(in crate::opening) open spec fn rows_at(trees: Seq<Row>, entered: int) -> Seq<i32> {
    if trees.len() == 0 { row_of(if entered == 0 { 0 } else { NO_TREE }) } else { trees[entered]@ }
}

/// The best trees at the tiles of a list before one.
pub(in crate::opening) open spec fn trees_before(open: Seq<Open>, i: int) -> Seq<Row> {
    if i <= 0 { Seq::empty() } else { open[i - 1].trees@ }
}

pub(in crate::opening) open spec fn is_there(levels: Seq<Vec<Rows>>, side: Side, entered: int) -> bool {
    entered == 0 || entered < levels.len() && side.tile < levels[entered]@.len()
}

/// Whether `trees` of up to `most` tiles are as good as one beyond a side with some of `before`.
pub(in crate::opening) open spec fn is_opened(
    levels: Seq<Vec<Rows>>, before: Seq<Row>, trees: Seq<Row>, side: Side, most: int,
) -> bool {
    &&& are_within(trees, most)
    &&& trees.len() > most
    &&& forall|here: int, rest: int| 0 <= here && 0 <= rest && here + rest <= most && #[trigger] is_there(levels, side, here)
        ==> has_sums(trees[here + rest]@, tree_row(levels, side, here), here, #[trigger] rows_at(before, rest), rest)
}

pub(in crate::opening) open spec fn are_within(trees: Seq<Row>, most: int) -> bool {
    trees.len() == 0 || trees.len() > most && forall|e: int| 0 <= e <= most ==> is_within(#[trigger] trees[e]@, e)
}

/// Whether the tables of a list have the best trees of up to `most` tiles.
pub(in crate::opening) open spec fn is_list(levels: Seq<Vec<Rows>>, open: Seq<Open>, most: int) -> bool {
    forall|i: int| 0 <= i < open.len()
        ==> is_opened(levels, trees_before(open, i), (#[trigger] open[i]).trees@, open[i].side, most)
}

/// Whether `trees` add a tile to what is `beyond` it, up to `most` captures there.
pub(in crate::opening) open spec fn is_entered(trees: Seq<i32>, beyond: Seq<i32>, most: int, gain: int, toll: int) -> bool {
    forall|c: int| 0 <= c <= most
        ==> trees[c] >= #[trigger] beyond[c] - toll && trees[c + 1] >= beyond[c] + gain
}

/// Whether a level has every tile up to a distance.
pub(in crate::opening) open spec fn is_wide(land: Land, level: Seq<Rows>, distance: int) -> bool {
    forall|tile: int| 0 <= tile < land.sides@.len() && #[trigger] land.distances@[tile] <= distance
        ==> tile < level.len()
}

pub(in crate::opening) open spec fn are_small(values: Seq<i64>) -> bool {
    forall|tile: int| 0 <= tile < values.len() ==> 0 <= #[trigger] values[tile] <= MOST_VALUE
}

pub(in crate::opening) open spec fn are_values(land: Land, values: Seq<i64>) -> bool {
    values.len() == land.sides@.len() && are_small(values)
}

pub(in crate::opening) open spec fn clamped(price: int) -> int {
    if price < 0 { 0 } else if price > MOST_PRICE { MOST_PRICE as int } else { price }
}

pub(in crate::opening) open spec fn price_again(prices: Seq<[i64; STAGES]>, tile: int) -> int {
    clamped(prices[tile]@[AGAIN as int] as int)
}

pub(in crate::opening) open spec fn toll_of(prices: Seq<[i64; STAGES]>, stage: int, tile: int) -> int {
    if stage == AGAIN { 0 } else { clamped(prices[tile]@[stage] as int) }
}

/// What capturing a tile in a stage is worth, with the tolls of all later waves.
pub(in crate::opening) open spec fn credit(
    prices: Seq<[i64; STAGES]>, values: Seq<i64>, stage: int, tile: int,
) -> int
    decreases stage,
{
    if stage <= 0 {
        values[tile] - price_again(prices, tile)
    } else {
        credit(prices, values, stage - 1, tile) + toll_of(prices, stage - 1, tile)
    }
}

pub(in crate::opening) proof fn credits_are_small(prices: Seq<[i64; STAGES]>, values: Seq<i64>, stage: int, tile: int)
    requires
        0 <= tile < values.len(),
        are_small(values),
        0 <= stage <= STAGES,
    ensures
        -MOST_PRICE <= credit(prices, values, stage, tile) <= MOST_VALUE + stage * MOST_PRICE,
    decreases stage,
{
    if stage > 0 {
        credits_are_small(prices, values, stage - 1, tile);
    }
}

pub(in crate::opening) open spec fn are_credits(
    credits: Seq<i64>, prices: Seq<[i64; STAGES]>, values: Seq<i64>, stage: int, tiles: int,
) -> bool {
    &&& credits.len() == tiles
    &&& forall|tile: int| 0 < tile < tiles ==> #[trigger] credits[tile] == credit(prices, values, stage, tile)
}

pub(in crate::opening) open spec fn refunds(prices: Seq<[i64; STAGES]>) -> spec_fn(int) -> int {
    |tile: int| if tile == 0 { 0 } else { price_again(prices, tile) }
}

impl Target {
    pub(in crate::opening) open spec fn is_possible(self) -> bool {
        1 <= self.captures && 2 * self.captures < self.round <= 50
    }
}

pub(in crate::opening) open spec fn is_bounded(worth: i64, left: int) -> bool {
    worth == UNKNOWN || NEVER <= worth <= left * 0x1000_0000
}

/// Whether a table has everything for up to `end` captures.
pub(in crate::opening) open spec fn are_bounded(worths: Seq<Vec<i64>>, target: Target, end: int) -> bool {
    let width = target.round - target.captures + 1;
    &&& worths.len() >= end
    &&& forall|left: int| 0 <= left < end ==> (#[trigger] worths[left])@.len() == width
    &&& forall|left: int, passes: int| 0 <= left < end && 0 <= passes < width
        ==> is_bounded(#[trigger] worths[left]@[passes], left)
}

pub(in crate::opening) open spec fn is_reached(best: i64, wave: i32, before: int) -> bool {
    best == UNKNOWN || before != UNKNOWN && best >= wave + before
}

/// Whether nothing beats what a table says for a wave and all before it.
pub(in crate::opening) open spec fn is_worth(
    stage: Stage, target: Target, worth: i64, left: int, passes: int, before: Seq<Vec<i64>>,
) -> bool {
    let most = most_entered(target.captures as int, target.round as int, target.captures - left, passes);
    worth == UNKNOWN || most <= stage.largest && forall|e: int, c: int| 1 <= c <= e <= most
        ==> is_reached(worth, #[trigger] stage.wave(e)[c], before[left - c]@[passes + e - c] as int)
}

pub(in crate::opening) open spec fn are_worths(stage: Stage, target: Target, worths: Seq<Vec<i64>>, before: Seq<Vec<i64>>) -> bool {
    &&& worths.len() == target.captures + 1
    &&& are_bounded(worths, target, target.captures + 1)
    &&& are_worths_below(stage, target, worths, target.captures + 1, before)
}

pub(in crate::opening) open spec fn are_worths_below(
    stage: Stage, target: Target, worths: Seq<Vec<i64>>, end: int, before: Seq<Vec<i64>>,
) -> bool {
    let width = target.round - target.captures + 1;
    &&& forall|p: int| 0 <= p < width ==> #[trigger] worths[0]@[p] == 0
    &&& forall|left: int, p: int| 1 <= left < end && 0 <= p < width
        ==> is_worth(stage, target, #[trigger] worths[left]@[p], left, p, before)
}

/// The table for the waves before those of a stage, which the last stage has itself.
pub(in crate::opening) open spec fn next_worths(earlier: Seq<Worths>, stage: int) -> Seq<Vec<i64>> {
    earlier[if stage + 1 < earlier.len() { stage + 1 } else { stage }]@
}

/// More rows leave what earlier ones say as it was.
pub(in crate::opening) proof fn more_worths(stage: Stage, target: Target, old: Seq<Vec<i64>>, row: Vec<i64>, next: Option<Seq<Vec<i64>>>)
    requires
        target.is_possible(),
        1 <= old.len() <= target.captures,
        are_bounded(old, target, old.len() as int),
        row@.len() == target.round - target.captures + 1,
        forall|p: int| 0 <= p < row@.len() ==> is_bounded(#[trigger] row@[p], old.len() as int),
        forall|p: int| 0 <= p < row@.len() ==> is_worth(
            stage, target, #[trigger] row@[p], old.len() as int, p, if next.is_some() { next.unwrap() } else { old }),
        are_worths_below(stage, target, old, old.len() as int, if next.is_some() { next.unwrap() } else { old }),
    ensures
        are_bounded(old.push(row), target, old.len() as int + 1),
        are_worths_below(stage, target, old.push(row), old.len() as int + 1, if next.is_some() { next.unwrap() } else { old.push(row) }),
{
    let new = old.push(row);
    assert forall|left: int, p: int| 1 <= left <= old.len() && 0 <= p < row@.len() implies is_worth(
        stage, target, #[trigger] new[left]@[p], left, p, if next.is_some() { next.unwrap() } else { new }) by {
        let worth = if left < old.len() { old[left]@[p] } else { row@[p] };
        assert(is_worth(stage, target, worth, left, p, if next.is_some() { next.unwrap() } else { old }));
    }
}

impl Bound<'_> {
    pub(in crate::opening) open spec fn has_value(self) -> bool {
        &&& self.earlier@.len() > 0
        &&& self.earlier@[0]@.len() > self.target.captures
        &&& self.earlier@[0]@[self.target.captures as int]@.len() > 0
        &&& -0x1000_0000_0000 <= self.refund <= 0x1000_0000_0000
        &&& is_bounded(self.earlier@[0]@[self.target.captures as int]@[0], self.target.captures as int)
        &&& self.target.is_possible()
    }

    /// Whether the tables have what the search looks up.
    pub(in crate::opening) open spec fn is_usable(self) -> bool {
        &&& is_sound(*self.land)
        &&& self.target.is_possible()
        &&& -0x1000_0000_0000 <= self.refund <= 0x1000_0000_0000
        &&& self.stages@.len() == self.earlier@.len() == STAGES
        &&& forall|i: int| 0 <= i < STAGES ==> (#[trigger] self.stages@[i]).is_priced(*self.land)
            && self.stages@[i].is_solved(*self.land, self.stages@[i].largest + 1)
        &&& forall|i: int| 0 <= i < STAGES ==> (#[trigger] self.earlier@[i])@.len() == self.target.captures + 1
            && are_bounded(self.earlier@[i]@, self.target, self.target.captures + 1)
    }

    pub(in crate::opening) open spec fn stage_at(self, wave: int) -> Stage {
        self.stages@[if wave < STAGES { wave } else { STAGES - 1 }]
    }

    /// What the tables say about a wave and all before it.
    pub(in crate::opening) open spec fn worth_before(self, wave: int, captures: int, passes: int) -> int {
        let worths = self.earlier@[if wave < STAGES { wave } else { STAGES - 1 }]@;
        if captures > self.target.captures || passes > self.target.round - self.target.captures {
            NEVER as int
        } else {
            worths[self.target.captures - captures]@[passes] as int
        }
    }

    pub(in crate::opening) open spec fn worth(self) -> int {
        let worth = self.earlier@[0]@[self.target.captures as int]@[0];
        if worth == UNKNOWN { UNKNOWN as int } else { self.refund + worth }
    }

    pub(in crate::opening) open spec fn is_right(self, land: Land, target: Target, prices: Seq<[i64; STAGES]>, values: Seq<i64>) -> bool {
        &&& self.target == target
        &&& self.stages@.len() == self.earlier@.len() == STAGES
        &&& self.refund == total(refunds(prices), land.sides@.len() as nat)
        &&& forall|i: int| 0 <= i < STAGES ==> (#[trigger] self.stages@[i]).is_right(land, prices, values, i)
        &&& forall|i: int| 0 <= i < STAGES
            ==> are_worths(#[trigger] self.stages@[i], target, self.earlier@[i]@, next_worths(self.earlier@, i))
    }
}

impl Stage {
    pub(in crate::opening) open spec fn is_right(self, land: Land, prices: Seq<[i64; STAGES]>, values: Seq<i64>, stage: int) -> bool {
        &&& self.is_priced(land)
        &&& self.is_solved(land, self.largest + 1)
        &&& self.has_waves()
        &&& self.has_starts(land)
        &&& forall|tile: int| 0 < tile < land.sides@.len() ==> #[trigger] self.gains@[tile] == credit(prices, values, stage, tile)
        &&& forall|tile: int| 0 < tile < land.sides@.len() ==> #[trigger] self.tolls@[tile] == toll_of(prices, stage, tile)
    }

    /// The best waves with some number of tiles.
    pub(in crate::opening) open spec fn wave(self, entered: int) -> Seq<i32> {
        rows_at(trees_before(self.starts@, self.starts@.len() as int), entered)
    }

    /// Whether no tree is worth more than its size allows.
    pub(in crate::opening) open spec fn has_sizes(self) -> bool {
        &&& self.largest <= MOST_ENTERED
        &&& forall|e: int, tile: int, back: int| 1 <= e < self.levels@.len() && 0 <= tile < self.levels@[e]@.len() && 0 <= back <= NO_WAY
            ==> is_within(#[trigger] self.levels@[e]@[tile].trees[back]@, e)
    }

    pub(in crate::opening) proof fn sizes_are_within(self, land: Land)
        requires self.is_priced(land), self.is_solved(land, self.largest + 1),
        ensures self.has_sizes(),
    {
        reveal(Stage::has_size);
        assert forall|e: int, tile: int, back: int| 1 <= e < self.levels@.len() && 0 <= tile < self.levels@[e]@.len() && 0 <= back <= NO_WAY
            implies is_within(#[trigger] self.levels@[e]@[tile].trees[back]@, e) by {
            assert(self.has_size(land, e));
            assert(self.has_rows(land, self.levels@[e]@[tile], tile, e));
        }
    }

    pub(in crate::opening) open spec fn has_waves(self) -> bool {
        self.largest <= MOST_ENTERED && are_within(trees_before(self.starts@, self.starts@.len() as int), self.largest as int)
    }

    pub(in crate::opening) open spec fn has_starts(self, land: Land) -> bool {
        &&& self.starts@.len() == land.sides@[0]@.len()
        &&& forall|i: int| 0 <= i < self.starts@.len() ==> (#[trigger] self.starts@[i]).side == land.sides@[0]@[i]
        &&& is_list(self.levels@, self.starts@, self.largest as int)
    }

    pub(in crate::opening) open spec fn is_priced(self, land: Land) -> bool {
        &&& self.largest <= MOST_ENTERED
        &&& self.gains@.len() == self.tolls@.len() == land.sides@.len()
        &&& forall|tile: int| 0 <= tile < land.sides@.len() ==> -MOST_PRICE <= #[trigger] self.gains@[tile] <= MOST_GAIN
        &&& forall|tile: int| 0 <= tile < land.sides@.len() ==> 0 <= #[trigger] self.tolls@[tile] <= MOST_PRICE
    }

    pub(in crate::opening) open spec fn is_like(self, other: Self) -> bool {
        self.gains == other.gains && self.tolls == other.tolls && self.largest == other.largest
    }

    /// Whether the tables are right for waves of fewer than `end` tiles.
    pub(in crate::opening) open spec fn is_solved(self, land: Land, end: int) -> bool {
        &&& self.levels@.len() == end
        &&& forall|e: int| 1 <= e < end ==> #[trigger] self.has_size(land, e)
    }

    #[verifier::opaque]
    pub(in crate::opening) open spec fn has_size(self, land: Land, e: int) -> bool {
        &&& is_wide(land, self.levels@[e]@, self.largest + 1 - e)
        &&& self.has_level(land, self.levels@[e]@, e)
    }

    pub(in crate::opening) open spec fn has_level(self, land: Land, level: Seq<Rows>, e: int) -> bool {
        &&& level.len() <= land.sides@.len()
        &&& forall|tile: int| 0 <= tile < level.len() ==> self.has_rows(land, #[trigger] level[tile], tile, e)
    }

    pub(in crate::opening) open spec fn has_rows(self, land: Land, rows: Rows, tile: int, e: int) -> bool {
        &&& forall|back: int| 0 <= back <= NO_WAY ==> is_within(#[trigger] rows.trees[back]@, e)
        &&& forall|back: int| #[trigger] is_place(land, tile, back)
            ==> self.has_trees(land, rows.beyond[back], rows.trees[back]@, tile, back, e)
    }

    pub(in crate::opening) open spec fn has_trees(self, land: Land, beyond: [Row; 3], trees: Seq<i32>, tile: int, back: int, e: int) -> bool {
        let row = self.beyond_so_far(land, beyond, tile, back, 0, e - 1);
        &&& forall|way: int| 0 <= way < ways_of(land.sides@[tile]@, back) - 1
            ==> #[trigger] self.has_ways(land, beyond, tile, back, way, e)
        &&& is_entered(trees, row, e - 1, self.gains@[tile] as int, self.tolls@[tile] as int)
    }

    pub(in crate::opening) open spec fn has_ways(self, land: Land, beyond: [Row; 3], tile: int, back: int, way: int, e: int) -> bool {
        let best = beyond[way]@;
        &&& is_within(best, e - 1)
        &&& has_sums(best, row_of(0), 0, self.beyond_so_far(land, beyond, tile, back, way + 1, e - 1), e - 1)
        &&& forall|here: int| 1 <= here <= e - 1
            ==> #[trigger] self.has_split(land, best, tile, back, way, here, e - 1 - here)
    }

    pub(in crate::opening) open spec fn has_split(
        self, land: Land, best: Seq<i32>, tile: int, back: int, way: int, here: int, rest: int,
    ) -> bool {
        let sides = land.sides@[tile]@;
        let others = beyond_row(self.levels@, sides, tile, back, way + 1, rest);
        has_sums(best, tree_row(self.levels@, side_of(sides, back, way), here), here, others, rest)
    }

    /// What [`beyond_row`] will be once `beyond` is in the tables.
    pub(in crate::opening) open spec fn beyond_so_far(
        self, land: Land, beyond: [Row; 3], tile: int, back: int, way: int, less: int,
    ) -> Seq<i32> {
        if way + 1 < ways_of(land.sides@[tile]@, back) {
            beyond[way]@
        } else {
            beyond_row(self.levels@, land.sides@[tile]@, tile, back, way, less)
        }
    }

    /// The tables have what the ways from `way` on need for `rest` tiles.
    pub(in crate::opening) proof fn is_covered(self, land: Land, tile: int, back: int, way: int, rest: int)
        requires
            is_sound(land),
            is_place(land, tile, back),
            0 <= way <= ways_of(land.sides@[tile]@, back),
            0 <= rest < self.levels@.len(),
            self.is_solved(land, self.levels@.len() as int),
            land.distances@[tile] + rest <= self.largest,
            way + 1 < ways_of(land.sides@[tile]@, back) ==> rest + 1 < self.levels@.len(),
        ensures
            is_within(beyond_row(self.levels@, land.sides@[tile]@, tile, back, way, rest), rest),
            way + 1 == ways_of(land.sides@[tile]@, back) ==> self.has_tree(side_of(land.sides@[tile]@, back, way), rest),
            way + 1 < ways_of(land.sides@[tile]@, back) ==> tile < self.levels@[rest + 1]@.len(),
            land.sides@[tile]@.len() <= NO_WAY,
    {
        reveal(is_sound);
        reveal(Stage::has_size);
        let ways = ways_of(land.sides@[tile]@, back);
        if way + 1 == ways {
            self.is_tree_covered(land, tile, back, way, rest);
        } else if way < ways {
            assert(self.has_size(land, rest + 1));
            let rows = self.levels@[rest + 1]@[tile];
            assert(self.has_rows(land, rows, tile, rest + 1));
            assert(self.has_ways(land, rows.beyond[back], tile, back, way, rest + 1));
        }
    }

    pub(in crate::opening) open spec fn has_tree(self, side: Side, entered: int) -> bool {
        &&& side.back <= NO_WAY
        &&& entered > 0 ==> entered < self.levels@.len() && side.tile < self.levels@[entered]@.len()
    }

    pub(in crate::opening) proof fn is_tree_covered(self, land: Land, tile: int, back: int, way: int, here: int)
        requires
            is_sound(land),
            is_place(land, tile, back),
            0 <= way < ways_of(land.sides@[tile]@, back),
            0 <= here < self.levels@.len(),
            self.is_solved(land, self.levels@.len() as int),
            land.distances@[tile] + here <= self.largest,
        ensures
            self.has_tree(side_of(land.sides@[tile]@, back, way), here),
            is_within(tree_row(self.levels@, side_of(land.sides@[tile]@, back, way), here), here),
    {
        reveal(is_sound);
        reveal(Stage::has_size);
        let side = side_of(land.sides@[tile]@, back, way);
        assert(is_side(land, tile, side));
        if here > 0 {
            assert(self.has_size(land, here));
            assert(self.has_rows(land, self.levels@[here]@[side.tile as int], side.tile as int, here));
        }
    }
}

/// The other parts of a stage do not matter to its tables.
pub(in crate::opening) proof fn same_sizes(land: Land, old: Stage, new: Stage, end: int)
    requires
        new.is_like(old),
        new.levels == old.levels,
        old.is_solved(land, end),
    ensures
        new.is_solved(land, end),
{
    assert forall|e: int| 1 <= e < end implies #[trigger] new.has_size(land, e) by {
        assert(old.has_size(land, e));
        same_size(land, old, new, e);
    }
}

pub(in crate::opening) proof fn same_size(land: Land, old: Stage, new: Stage, e: int)
    requires
        new.is_like(old),
        old.has_size(land, e),
        new.levels@.len() > e,
        old.levels@.len() > e,
        forall|i: int| 0 <= i <= e ==> new.levels@[i] == old.levels@[i],
        1 <= e,
    ensures
        new.has_size(land, e),
{
    reveal(Stage::has_size);
    let level = new.levels@[e]@;
    assert forall|tile: int| 0 <= tile < level.len() implies new.has_rows(land, #[trigger] level[tile], tile, e) by {
        let rows = level[tile];
        assert(old.has_rows(land, rows, tile, e));
        assert forall|back: int| #[trigger] is_place(land, tile, back)
            implies new.has_trees(land, rows.beyond[back], rows.trees[back]@, tile, back, e) by {
            let beyond = rows.beyond[back];
            assert(old.has_trees(land, beyond, rows.trees[back]@, tile, back, e));
            assert(new.beyond_so_far(land, beyond, tile, back, 0, e - 1) == old.beyond_so_far(land, beyond, tile, back, 0, e - 1));
            assert forall|way: int| 0 <= way < ways_of(land.sides@[tile]@, back) - 1
                implies #[trigger] new.has_ways(land, beyond, tile, back, way, e) by {
                assert(old.has_ways(land, beyond, tile, back, way, e));
                assert forall|here: int| 1 <= here <= e - 1
                    implies #[trigger] new.has_split(land, beyond[way]@, tile, back, way, here, e - 1 - here) by {
                    assert(old.has_split(land, beyond[way]@, tile, back, way, here, e - 1 - here));
                }
            }
        }
    }
}

/// Another level leaves those below it as they were.
pub(in crate::opening) proof fn extend(land: Land, old: Stage, new: Stage, e: int)
    requires
        1 <= e,
        new.is_like(old),
        old.is_solved(land, e),
        new.levels@.len() == e + 1,
        new.levels@ == old.levels@.push(new.levels@[e]),
        is_wide(land, new.levels@[e]@, new.largest + 1 - e),
        old.has_level(land, new.levels@[e]@, e),
    ensures
        new.is_solved(land, e + 1),
{
    reveal(Stage::has_size);
    assert forall|i: int| 1 <= i <= e implies #[trigger] new.has_size(land, i) by {
        assert(i < e ==> old.has_size(land, i));
        let level = new.levels@[i]@;
        assert forall|tile: int| 0 <= tile < level.len() implies new.has_rows(land, #[trigger] level[tile], tile, i) by {
            let rows = level[tile];
            assert(old.has_rows(land, rows, tile, i));
            assert forall|back: int| #[trigger] is_place(land, tile, back)
                implies new.has_trees(land, rows.beyond[back], rows.trees[back]@, tile, back, i) by {
                let beyond = rows.beyond[back];
                assert(old.has_trees(land, beyond, rows.trees[back]@, tile, back, i));
                assert(new.beyond_so_far(land, beyond, tile, back, 0, i - 1) == old.beyond_so_far(land, beyond, tile, back, 0, i - 1));
                assert forall|way: int| 0 <= way < ways_of(land.sides@[tile]@, back) - 1
                    implies #[trigger] new.has_ways(land, beyond, tile, back, way, i) by {
                    assert(old.has_ways(land, beyond, tile, back, way, i));
                    assert forall|here: int| 1 <= here <= i - 1
                        implies #[trigger] new.has_split(land, beyond[way]@, tile, back, way, here, i - 1 - here) by {
                        assert(old.has_split(land, beyond[way]@, tile, back, way, here, i - 1 - here));
                    }
                }
            }
        }
    }
}

} // verus!
