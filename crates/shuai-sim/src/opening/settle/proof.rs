//! Why the search looks at every play. Only `just prove` reads this.
//!
//! A partial plan stands for all plays that end like it. [`Plans::is_ending`] tells which
//! plays those are while the waves are complete, and [`Plans::is_growing`] while one of
//! them still enters tiles. Every such play goes on in one of the ways that the search
//! tries: [`Plans::a_wave_comes_before`] for the next wave and [`Plans::one_way_fits`]
//! for the next tile. So if the search rules out every way, no play is left.

use super::super::bound::{
    Bound, MOST_ENTERED, MOST_PRICE, Open, Rows, STAGES, Stage, plays::*, proof::*,
};
use super::super::divide::proof::*;
use super::super::land::{Land, NO_WAY, Side};
use super::super::proof::{Map, *};
use super::{Growing, Plans, Sum};
use vstd::prelude::*;

verus! {

/// The prices and the values that a bound comes from.
pub(super) type Made = (Seq<[i64; STAGES]>, Seq<i64>);

pub(in crate::opening) open spec fn is_made_from(bound: Bound<'_>, made: Made) -> bool {
    &&& bound.is_right(*bound.land, bound.target, made.0, made.1)
    &&& are_values(*bound.land, made.1)
}

/// The tiles that a wave has entered so far.
pub(super) open spec fn in_tree(tree: Seq<(usize, bool)>) -> spec_fn(int) -> bool {
    |x: int| exists|i: int| 0 <= i < tree.len() && (#[trigger] tree[i]).0 == x
}

pub(super) open spec fn captures_of(s: State, wave: int) -> spec_fn(int) -> bool {
    |x: int| (s.captor)(x) == wave
}

/// The wave that the last complete one is, or the end of the round.
pub(super) open spec fn last_of(play: Play, names: Seq<int>) -> int {
    if names.len() == 0 { play.len() as int + 1 } else { names.last() }
}

impl Plans<'_> {
    pub(super) open spec fn made(self) -> Made {
        choose|made: Made| is_made_from(*self.bound, made)
    }

    pub(super) open spec fn stage(self) -> Stage {
        self.bound.stage_at(self.waves@.len() as int)
    }

    pub(super) open spec fn is_ready(self) -> bool {
        &&& is_sound(*self.land)
        &&& self.target.is_possible()
        &&& self.bound.is_usable()
        &&& *self.bound.land == *self.land
        &&& self.bound.target == self.target
        &&& is_made_from(*self.bound, self.made())
        &&& self.captured@.len() == self.land.sides@.len()
        &&& forall|i: int| 0 <= i < self.waves@.len() ==> are_tiles(*self.land, (#[trigger] self.waves@[i])@)
    }

    /// Whether the search has put everything back.
    pub(super) open spec fn is_like(self, old: Self) -> bool {
        &&& self.land == old.land
        &&& self.target == old.target
        &&& self.bound == old.bound
        &&& self.captured@ == old.captured@
        &&& self.waves@ == old.waves@
        &&& self.steps <= old.steps
    }

    pub(super) proof fn likes_have_the_same_plays(self, old: Self)
        requires
            self.is_like(old),
        ensures
            forall|play: Play, names: Seq<int>, sum: Sum|
                #[trigger] old.is_ending(play, names, sum) == self.is_ending(play, names, sum),
            forall|play: Play, names: Seq<int>, w: int, tree: Seq<(usize, bool)>, tried: Seq<bool>, sum: Sum|
                #[trigger] old.is_growing(play, names, w, tree, tried, sum) == self.is_growing(play, names, w, tree, tried, sum),
            forall|play: Play, names: Seq<int>, w: int, tree: Seq<(usize, bool)>, tried: Seq<bool>, sum: Sum, tile: int, captures: bool|
                #[trigger] old.enters_next(play, names, w, tree, tried, sum, tile, captures)
                    == self.enters_next(play, names, w, tree, tried, sum, tile, captures),
    {
    }

    pub(super) open spec fn is_fine(self, sum: Sum) -> bool {
        let entered = sum.later.captures + sum.later.passes;
        &&& sum.later.captures + sum.left <= self.target.captures
        &&& sum.later.passes + sum.left <= self.target.round - self.target.captures
        &&& -0x1000_0000_0000 - entered * 0x200_0000 <= sum.priced <= 0x1000_0000_0000 + entered * 0x200_0000
    }

    pub(super) open spec fn most_next(self, sum: Sum) -> int {
        most_entered(self.target.captures as int, self.target.round as int, sum.later.captures as int, sum.later.passes as int)
    }

    /// What the waves of a play up to one are worth to the bound.
    pub(super) open spec fn worth_of(self, play: Play, wave: int) -> int {
        let (map, s, round) = (map_of(*self.land), state(play, play.len()), play.len());
        total(worth_until(self.made().0, self.made().1, s, wave, stage_of(map, s, wave, round)), map.tiles)
    }

    pub(super) open spec fn is_allowed(self, play: Play, names: Seq<int>) -> bool {
        &&& is_goal(*self.land, self.target, play)
        &&& is_real(play)
        &&& are_last(*self.land, play, self.waves@, names)
    }

    /// Whether a play ends with the complete waves.
    pub(super) open spec fn is_ending(self, play: Play, names: Seq<int>, sum: Sum) -> bool {
        let (map, s, round) = (map_of(*self.land), state(play, play.len()), play.len());
        let before = last_of(play, names) - 1;
        &&& self.is_allowed(play, names)
        &&& forall|x: int| 0 < x < map.tiles ==> (#[trigger] self.captured@[x] <==> (s.captor)(x) > before)
        &&& sum.later.captures == self.target.captures - captures(map, s, before)
        &&& sum.later.passes == passes(map, s, before, round)
        &&& sum.priced + self.worth_of(play, before) >= 0
    }

    /// Whether a play ends with the complete waves, and `w` before them starts like the
    /// growing one.
    pub(super) open spec fn is_growing(
        self, play: Play, names: Seq<int>, w: int, tree: Seq<(usize, bool)>, tried: Seq<bool>, sum: Sum,
    ) -> bool {
        let (map, s, round) = (map_of(*self.land), state(play, play.len()), play.len());
        let mine = captures_of(s, w);
        let new = still_enters(s, w, in_tree(tree));
        let more = total(only(new, count(mine)), map.tiles);
        &&& self.is_allowed(play, names)
        &&& is_next_wave(map, play, names, w)
        &&& is_part(s, w, tree)
        &&& flags(tree) + more == catch(map, s, w)
        &&& tree.len() + sum.left == size(map, s.entered, w)
        &&& total(only(new, one()), map.tiles) == sum.left
        &&& forall|x: int| 0 <= x < map.tiles && #[trigger] tried[x] && (s.entered)(x, w) ==> in_tree(tree)(x)
        &&& forall|x: int| 0 < x < map.tiles ==> (#[trigger] self.captured@[x]
            <==> (s.captor)(x) >= last_of(play, names) || in_tree(tree)(x) && (s.captor)(x) == w)
        &&& sum.later.captures + more == self.target.captures - captures(map, s, w - 1)
        &&& sum.later.passes + sum.left - more == passes(map, s, w - 1, round)
        &&& sum.priced + total(only(new, self.stage().adds(mine)), map.tiles) + self.worth_of(play, w - 1) >= 0
    }

    /// Whether a play has a wave of some size before the complete ones.
    pub(super) open spec fn is_starting(self, play: Play, names: Seq<int>, w: int, sum: Sum, entered: usize) -> bool {
        let s = state(play, play.len());
        &&& self.is_ending(play, names, sum)
        &&& is_next_wave(map_of(*self.land), play, names, w)
        &&& size(map_of(*self.land), s.entered, w) == entered
    }

    /// Whether the growing wave of a play enters a tile next.
    pub(super) open spec fn enters_next(
        self, play: Play, names: Seq<int>, w: int, tree: Seq<(usize, bool)>, tried: Seq<bool>, sum: Sum, tile: int, captures: bool,
    ) -> bool {
        let s = state(play, play.len());
        &&& self.is_growing(play, names, w, tree, tried.update(tile, false), sum)
        &&& (s.entered)(tile, w)
        &&& !in_tree(tree)(tile)
        &&& captures <==> (s.captor)(tile) == w
    }

    /// Whether a tile needs no other place on the list of `open` ones.
    pub(super) open spec fn is_known(self, wave: Growing, open: Seq<Open>, tile: int) -> bool {
        knows(wave.tried@, self.captured@, open, tile)
    }

    /// Whether the list has every tile that the wave can go to.
    pub(super) open spec fn is_open(self, wave: Growing, open: Seq<Open>, sum: Sum) -> bool {
        self.has_open(wave.tree@, wave.tried@, self.captured@, open, sum.left as int)
    }

    /// The same after the wave enters a tile.
    pub(super) open spec fn is_entered(self, wave: Growing, open: Seq<Open>, sum: Sum, tile: int, captures: bool) -> bool {
        self.has_open(wave.tree@.push((tile as usize, captures)), wave.tried@, self.captured@.update(tile, captures), open, sum.left - 1)
    }

    pub(super) open spec fn has_open(
        self, tree: Seq<(usize, bool)>, tried: Seq<bool>, captured: Seq<bool>, open: Seq<Open>, left: int,
    ) -> bool {
        let land = *self.land;
        &&& tried.len() == land.sides@.len()
        &&& are_tiles(land, tree)
        &&& forall|i: int| 0 <= i < tree.len() ==> tried[(#[trigger] tree[i]).0 as int]
        &&& tree.len() + left <= self.stage().largest
        &&& is_list(self.stage().levels@, open, left)
        &&& forall|i: int| 0 <= i < open.len() ==> is_root(land, tree, (#[trigger] open[i]).side)
        &&& has_all_sides(land, tree, tried, captured, open)
    }

    pub(super) proof fn known_stays(self, wave: Growing, old: Seq<Open>, new: Seq<Open>, tile: int)
        requires
            self.is_known(wave, old, tile),
            new.len() == old.len() + 1,
            new.take(old.len() as int) =~= old,
        ensures
            self.is_known(wave, new, tile),
    {
        if exists|i: int| 0 <= i < old.len() && (#[trigger] old[i]).side.tile == tile {
            let i = choose|i: int| 0 <= i < old.len() && (#[trigger] old[i]).side.tile == tile;
            assert(new.take(old.len() as int)[i] == new[i]);
        }
    }

    // The next tile.

    pub(super) proof fn a_start_is_open(self, wave: Growing, open: Seq<Open>, sum: Sum)
        requires
            self.is_ready(),
            wave.tree@.len() == 0,
            wave.tried@.len() == self.land.sides@.len(),
            sum.left <= self.stage().largest,
            is_list(self.stage().levels@, open, sum.left as int),
            forall|i: int| 0 <= i < open.len() ==> is_side(*self.land, 0, (#[trigger] open[i]).side),
            forall|k: int| 0 <= k < self.land.sides@[0]@.len()
                ==> self.is_known(wave, open, (#[trigger] self.land.sides@[0]@[k]).tile as int),
        ensures
            self.is_open(wave, open, sum),
    {
        reveal(has_all_sides);
        reveal(is_sound);
        assert forall|i: int| 0 <= i < open.len() implies is_root(*self.land, wave.tree@, (#[trigger] open[i]).side) by {
            assert(is_side(*self.land, 0, open[i].side));
        }
    }

    pub(super) proof fn one_is_tried(self, old: Growing, wave: Growing, before: Seq<Open>, others: Seq<Open>, sum: Sum, tile: int)
        requires
            self.is_ready(),
            self.is_open(old, before, sum),
            before.len() > 0,
            others == before.drop_last(),
            tile == before.last().side.tile,
            wave.tree@ == old.tree@,
            wave.tried@ == old.tried@.update(tile, true),
            sum.left > 0,
        ensures
            self.is_open(wave, others, sum),
            is_list(self.stage().levels@, others, sum.left - 1),
            0 < tile < self.land.sides@.len(),
    {
        let land = *self.land;
        assert(is_root(land, old.tree@, before[before.len() - 1].side));
        assert forall|i: int| 0 <= i < others.len() implies is_root(land, wave.tree@, (#[trigger] others[i]).side) by {
            assert(others[i] == before[i]);
        }
        fewer_are_a_list(self.stage().levels@, before, others, sum.left as int);
        shorter_is_a_list(self.stage().levels@, others, sum.left as int);
        one_side_is_tried(land, wave.tree@, old.tried@, self.captured@, before, others, tile);
    }

    pub(super) proof fn more_is_open(
        self, old: Growing, wave: Growing, before: Seq<Open>, others: Seq<Open>, open: Seq<Open>, sum: Sum, tile: int,
    )
        requires
            self.is_ready(),
            self.is_open(old, before, sum),
            self.is_open(wave, others, sum),
            before.len() > 0,
            tile == before.last().side.tile,
            wave.tree@ == old.tree@,
            wave.tried@[tile],
            sum.left > 0,
            0 < tile < self.land.sides@.len(),
            others.len() <= open.len(),
            open.take(others.len() as int) == others,
            is_list(self.stage().levels@, open, sum.left - 1),
            forall|i: int| others.len() <= i < open.len() ==> is_side(*self.land, tile, (#[trigger] open[i]).side),
            forall|k: int| 0 <= k < self.land.sides@[tile]@.len()
                ==> self.is_known(wave, open, (#[trigger] self.land.sides@[tile]@[k]).tile as int),
        ensures
            self.is_entered(wave, open, sum, tile, true),
            self.is_entered(wave, open, sum, tile, false),
    {
        self.one_more_enters(old, wave, before, others, open, sum, tile, true);
        self.one_more_enters(old, wave, before, others, open, sum, tile, false);
    }

    proof fn one_more_enters(
        self, old: Growing, wave: Growing, before: Seq<Open>, others: Seq<Open>, open: Seq<Open>, sum: Sum, tile: int, captures: bool,
    )
        requires
            self.is_ready(),
            self.is_open(old, before, sum),
            self.is_open(wave, others, sum),
            before.len() > 0,
            tile == before.last().side.tile,
            wave.tree@ == old.tree@,
            wave.tried@[tile],
            sum.left > 0,
            0 < tile < self.land.sides@.len(),
            others.len() <= open.len(),
            open.take(others.len() as int) == others,
            is_list(self.stage().levels@, open, sum.left - 1),
            forall|i: int| others.len() <= i < open.len() ==> is_side(*self.land, tile, (#[trigger] open[i]).side),
            forall|k: int| 0 <= k < self.land.sides@[tile]@.len()
                ==> self.is_known(wave, open, (#[trigger] self.land.sides@[tile]@[k]).tile as int),
        ensures
            self.is_entered(wave, open, sum, tile, captures),
    {
        reveal(has_all_sides);
        reveal(is_sound);
        let land = *self.land;
        let (tree, more) = (wave.tree@, wave.tree@.push((tile as usize, captures)));
        let captured = self.captured@.update(tile, captures);
        in_more(tree, tile as usize, captures);
        assert(is_root(land, tree, before[before.len() - 1].side));
        assert(in_tree(more)(tile));
        assert forall|i: int| 0 <= i < open.len() implies is_root(land, more, (#[trigger] open[i]).side) by {
            if i < others.len() {
                assert(open.take(others.len() as int)[i] == open[i]);
                assert(is_root(land, tree, others[i].side));
            } else {
                assert(is_side(land, tile, open[i].side));
            }
        }
        assert forall|i: int| 0 <= i < more.len() implies wave.tried@[(#[trigger] more[i]).0 as int] by {
            if i < tree.len() {
                assert(more[i] == tree[i]);
            }
        }
        assert forall|x: int, k: int| (x == 0 || in_tree(more)(x)) && 0 <= x < land.sides@.len() && 0 <= k < land.sides@[x]@.len()
            implies knows(wave.tried@, captured, open, (#[trigger] land.sides@[x]@[k]).tile as int) by {
            let y = land.sides@[x]@[k].tile as int;
            if x == tile {
                assert(self.is_known(wave, open, y));
            } else {
                assert(knows(wave.tried@, self.captured@, others, y));
                if exists|i: int| 0 <= i < others.len() && (#[trigger] others[i]).side.tile == y {
                    let i = choose|i: int| 0 <= i < others.len() && (#[trigger] others[i]).side.tile == y;
                    assert(open.take(others.len() as int)[i] == open[i]);
                }
            }
        }
    }

    /// What a wave still enters starts at the open tiles.
    proof fn the_rest_is_open(self, play: Play, names: Seq<int>, w: int, wave: Growing, open: Seq<Open>, sum: Sum)
        requires
            self.is_ready(),
            self.is_open(wave, open, sum),
            self.is_growing(play, names, w, wave.tree@, wave.tried@, sum),
        ensures
            is_open(*self.land, open, in_tree(wave.tree@), still_enters(state(play, play.len()), w, in_tree(wave.tree@))),
    {
        reveal(has_all_sides);
        let (land, s, old) = (*self.land, state(play, play.len()), in_tree(wave.tree@));
        let new = still_enters(s, w, old);
        reveal(is_sound);
        invariants(map_of(land), play, play.len());
        assert forall|i: int| 0 <= i < open.len() implies
            is_place(land, (#[trigger] open[i]).side.tile as int, open[i].side.back as int) && leads_back(land, open[i].side, old) by {
            assert(is_root(land, wave.tree@, open[i].side));
        }
        assert forall|x: int, k: int| (x == 0 || old(x)) && 0 <= x < land.sides@.len() && 0 <= k < land.sides@[x]@.len()
            && new((#[trigger] land.sides@[x]@[k]).tile as int)
            implies exists|i: int| 0 <= i < open.len() && (#[trigger] open[i]).side.tile == land.sides@[x]@[k].tile by {
            let y = land.sides@[x]@[k].tile as int;
            assert(knows(wave.tried@, self.captured@, open, y));
            assert(is_side(land, x, land.sides@[x]@[k]));
            assert((s.captor)(y) <= w);
        }
    }

    pub(super) proof fn something_is_open(self, play: Play, names: Seq<int>, w: int, wave: Growing, open: Seq<Open>, sum: Sum)
        requires
            self.is_ready(),
            self.is_open(wave, open, sum),
            self.is_growing(play, names, w, wave.tree@, wave.tried@, sum),
            sum.left > 0,
        ensures
            open.len() > 0,
    {
        self.the_rest_is_open(play, names, w, wave, open, sum);
        let old = in_tree(wave.tree@);
        let trees = spread(*self.land, play, play.len(), w, open, old);
        let new = still_enters(state(play, play.len()), w, old);
        assert(total(only(new, one()), self.land.sides@.len()) == trees_sum(*self.land, open, trees, one(), open.len() as int));
    }

    /// No play pays more in prices than it gets back.
    pub(super) proof fn the_bound_holds(
        self, play: Play, names: Seq<int>, w: int, wave: Growing, open: Seq<Open>, sum: Sum, more: i64,
    )
        requires
            self.is_ready(),
            self.is_fine(sum),
            self.is_open(wave, open, sum),
            self.is_growing(play, names, w, wave.tree@, wave.tried@, sum),
            forall|c: int| 0 <= c <= sum.left ==> is_reached(
                more, #[trigger] rows_at(trees_before(open, open.len() as int), sum.left as int)[c], self.bound.worth_before(
                    self.waves@.len() as int + 1, sum.later.captures + c, sum.later.passes + sum.left - c)),
        ensures
            more >= -sum.priced,
    {
        let land = *self.land;
        let (map, s, round) = (map_of(land), state(play, play.len()), play.len());
        let (old, mine, stage) = (in_tree(wave.tree@), captures_of(s, w), self.stage());
        let new = still_enters(s, w, old);
        self.the_rest_is_open(play, names, w, wave, open, sum);
        assert forall|i: int| 0 <= i < open.len() implies land.distances@[(#[trigger] open[i]).side.tile as int] <= wave.tree@.len() + 1 by {
            assert(is_root(land, wave.tree@, open[i].side));
        }
        rest_fits(stage, land, play, w, open, old, sum.left as int, wave.tree@.len() as int + 1, mine);
        let c = total(only(new, count(mine)), map.tiles);
        let (prices, values) = self.made();
        climb(*self.bound, land, self.target, prices, values, play, (w - 1) as nat);
        one_wave(map, play, w as nat);
        assert(is_reached(more, rows_at(trees_before(open, open.len() as int), sum.left as int)[c], self.bound.worth_before(
            self.waves@.len() as int + 1, sum.later.captures + c, sum.later.passes + sum.left - c)));
    }

    /// A play that goes on enters the next tile by capturing or passing it, or leaves it out.
    pub(super) proof fn one_way_fits(
        self, play: Play, names: Seq<int>, w: int, old: Growing, wave: Growing, sum: Sum, tile: int,
    )
        requires
            self.is_growing(play, names, w, old.tree@, old.tried@, sum),
            0 < tile < self.land.sides@.len() == old.tried@.len(),
            !old.tried@[tile],
            forall|i: int| 0 <= i < old.tree@.len() ==> old.tried@[(#[trigger] old.tree@[i]).0 as int],
            wave.tree@ == old.tree@,
            wave.tried@ == old.tried@.update(tile, true),
        ensures
            self.enters_next(play, names, w, wave.tree@, wave.tried@, sum, tile, true) || self.enters_next(play, names, w, wave.tree@, wave.tried@, sum, tile, false)
                || self.is_growing(play, names, w, wave.tree@, wave.tried@, sum),
    {
        assert(wave.tried@.update(tile, false) =~= old.tried@);
        let s = state(play, play.len());
        assert(!in_tree(old.tree@)(tile));
        if (s.entered)(tile, w) {
            assert(self.enters_next(play, names, w, wave.tree@, wave.tried@, sum, tile, (s.captor)(tile) == w));
        }
    }

    /// The play then goes on from there.
    pub(super) proof fn a_tile_is_entered(
        self, after: Self, play: Play, names: Seq<int>, w: int, wave: Growing, grown: Growing, sum: Sum, next: Sum, tile: int, captures: bool,
    )
        requires
            self.is_ready(),
            self.enters_next(play, names, w, wave.tree@, wave.tried@, sum, tile, captures),
            0 < tile < self.land.sides@.len(),
            wave.tried@.len() == self.land.sides@.len(),
            wave.tried@[tile],
            after == (Plans { captured: after.captured, ..self }),
            after.captured@ == self.captured@.update(tile, captures),
            grown.tree@ == wave.tree@.push((tile as usize, captures)),
            grown.tried@ == wave.tried@,
            sum.left > 0,
            next.left == sum.left - 1,
            next.later.captures == sum.later.captures + if captures { 1int } else { 0 },
            next.later.passes == sum.later.passes + if captures { 0int } else { 1 },
            next.priced == sum.priced + if captures { self.stage().gains@[tile] as int } else { -self.stage().tolls@[tile] },
        ensures
            after.is_growing(play, names, w, grown.tree@, grown.tried@, next),
    {
        let (map, s) = (map_of(*self.land), state(play, play.len()));
        let (tree, more) = (wave.tree@, grown.tree@);
        let mine = captures_of(s, w);
        in_more(tree, tile as usize, captures);
        let (old, new) = (still_enters(s, w, in_tree(tree)), still_enters(s, w, in_tree(more)));
        let adds = self.stage().adds(mine);
        a_land_is_small(*self.land);
        assert forall|x: int| x != tile implies #[trigger] new(x) == old(x) by {
            assert(in_tree(more)(x) == in_tree(tree)(x));
        }
        assert(old(tile) && !new(tile)) by {
            assert(in_tree(more)(tile));
        }
        change(only(old, one()), only(new, one()), map.tiles, tile);
        change(only(old, count(mine)), only(new, count(mine)), map.tiles, tile);
        change(only(old, adds), only(new, adds), map.tiles, tile);
        assert(more.drop_last() =~= tree);
        assert(after.stage() == self.stage());
        assert(after.made() == self.made());
        invariants(map, play, play.len());
        assert(is_part(s, w, more)) by {
            assert forall|i: int, k: int| 0 <= i < k < more.len() implies (#[trigger] more[i]).0 != (#[trigger] more[k]).0 by {
                assert(more[i] == tree[i]);
                assert(in_tree(tree)(tree[i].0 as int));
            }
        }
        assert forall|x: int| 0 <= x < map.tiles && #[trigger] grown.tried@[x] && (s.entered)(x, w) implies in_tree(more)(x) by {
            if x != tile {
                assert(wave.tried@.update(tile, false)[x]);
            }
        }
        assert forall|x: int| 0 < x < map.tiles implies (#[trigger] after.captured@[x]
            <==> (s.captor)(x) >= last_of(play, names) || in_tree(more)(x) && (s.captor)(x) == w) by {
            if x != tile {
                assert(after.captured@[x] == self.captured@[x]);
            }
        }
    }

    // The next wave.

    pub(super) proof fn an_ending_is_an_end(self, play: Play, names: Seq<int>, sum: Sum)
        requires
            self.is_ending(play, names, sum),
            self.waves@.len() > 0,
        ensures
            is_end(*self.land, play, self.waves@, names, self.target.captures - sum.later.captures,
                sum.later.captures + sum.later.passes),
    {
    }

    /// The end of a round has no waves after it.
    pub(super) proof fn every_play_ends(self, play: Play, start: Sum)
        requires
            self.is_ready(),
            is_goal(*self.land, self.target, play),
            is_real(play),
            self.waves@.len() == 0,
            forall|x: int| 0 <= x < self.captured@.len() ==> !#[trigger] self.captured@[x],
            start.later.captures == 0,
            start.later.passes == 0,
            start.priced == self.bound.refund,
        ensures
            self.is_ending(play, Seq::empty(), start),
    {
        let (map, s, round) = (map_of(*self.land), state(play, play.len()), play.len());
        let w = round as int;
        invariants(map, play, round);
        nothing(later_waves(map, s, w), round + 1);
        nothing(sizes_from(map, kept(map, s), w + 1), round + 1);
        no_play_is_below_zero(*self.land, self.target, self.made().0, self.made().1, play);
        assert forall|x: int| 0 < x < map.tiles implies (#[trigger] self.captured@[x] <==> (s.captor)(x) > w) by {
            assert(is_consistent(s, x, round));
        }
    }

    proof fn the_counts_match(self, play: Play, names: Seq<int>, w: int)
        requires
            is_play(map_of(*self.land), play),
            self.is_allowed(play, names),
            is_next_wave(map_of(*self.land), play, names, w),
        ensures
            ({
                let (map, s, round) = (map_of(*self.land), state(play, play.len()), play.len());
                let before = last_of(play, names) - 1;
                &&& w <= before <= round
                &&& total(later_waves(map, s, before), round + 1) == names.len()
                &&& captures(map, s, w) == captures(map, s, before)
                &&& passes(map, s, w, round) == passes(map, s, before, round)
                &&& forall|u: int| w < u <= before ==> #[trigger] catch(map, s, u) == 0
            }),
    {
        let (map, s, round) = (map_of(*self.land), state(play, play.len()), play.len());
        let before = last_of(play, names) - 1;
        if names.len() == 0 {
            nothing(later_waves(map, s, before), round + 1);
        } else {
            assert(is_wave(*self.land, play, names[names.len() - 1], self.waves@[names.len() - 1]@, names.len() - 1));
            one_wave(map, play, names.last() as nat);
        }
        nothing_between(map, play, w as nat, before as nat);
    }

    pub(super) proof fn a_wave_comes_before(self, play: Play, names: Seq<int>, sum: Sum) -> (found: (int, usize))
        requires
            self.is_ready(),
            self.is_ending(play, names, sum),
            sum.later.captures < self.target.captures,
        ensures
            self.is_starting(play, names, found.0, sum, found.1),
            1 <= found.1 <= self.most_next(sum),
    {
        let (map, s, round) = (map_of(*self.land), state(play, play.len()), play.len());
        let before = last_of(play, names) - 1;
        if names.len() > 0 {
            assert(is_wave(*self.land, play, names[names.len() - 1], self.waves@[names.len() - 1]@, names.len() - 1));
            one_wave(map, play, names.last() as nat);
        } else {
            nothing(later_waves(map, s, before), round + 1);
        }
        let w = last_wave(map, play, before as nat);
        self.the_counts_match(play, names, w);
        one_wave(map, play, w as nat);
        waves_fit(map, play, kept(map, s), w as nat);
        let e = size(map, s.entered, w);
        (w, e as usize)
    }

    pub(super) proof fn a_start_grows(self, play: Play, names: Seq<int>, w: int, wave: Growing, sum: Sum, start: Sum)
        requires
            self.is_ready(),
            self.is_starting(play, names, w, sum, start.left),
            wave.tree@.len() == 0,
            forall|x: int| 0 <= x < wave.tried@.len() ==> !#[trigger] wave.tried@[x],
            wave.tried@.len() == self.land.sides@.len(),
            start.later == sum.later,
            start.priced == sum.priced,
        ensures
            self.is_growing(play, names, w, wave.tree@, wave.tried@, start),
    {
        let land = *self.land;
        let (map, s, round) = (map_of(land), state(play, play.len()), play.len());
        let (mine, stage) = (captures_of(s, w), self.stage());
        let new = still_enters(s, w, in_tree(wave.tree@));
        let before = last_of(play, names) - 1;
        self.the_counts_match(play, names, w);
        one_wave(map, play, w as nat);
        invariants(map, play, round);
        assert(mine =~= |x: int| (s.captor)(x) == w);
        assert(only(new, one()) =~= within(s, w, one()));
        assert(only(new, count(mine)) =~= within(s, w, count(mine)));
        assert(only(new, stage.adds(mine)) =~= within(s, w, stage.adds(mine)));
        let (prices, values) = self.made();
        let i = stage_of(map, s, w, round);
        assert(self.bound.stages@[i].is_right(land, prices, values, i));
        one_wave_is_worth(stage, land, prices, values, play, w as nat);
        let (all, some) = (worth_until(prices, values, s, before, i), worth_until(prices, values, s, w, i));
        assert forall|x: int| #![trigger all(x)] #![trigger some(x)] 0 <= x < map.tiles implies all(x) == some(x) by {
            if w < (s.captor)(x) <= before {
                a_capture_counts(map, s, x);
            }
        }
        same(all, some, map.tiles);
    }

    /// Without tiles left, a wave has what it captures.
    pub(super) proof fn nothing_is_left(self, play: Play, names: Seq<int>, w: int, wave: Growing, sum: Sum)
        requires
            self.is_growing(play, names, w, wave.tree@, wave.tried@, sum),
            sum.left == 0,
        ensures
            flags(wave.tree@) == catch(map_of(*self.land), state(play, play.len()), w),
            flags(wave.tree@) > 0,
            forall|x: int| 0 <= x < self.land.sides@.len() && #[trigger] (state(play, play.len()).entered)(x, w) ==> in_tree(wave.tree@)(x),
    {
        let (map, s) = (map_of(*self.land), state(play, play.len()));
        let new = still_enters(s, w, in_tree(wave.tree@));
        let zero = |x: int| 0int;
        nothing(zero, map.tiles);
        assert forall|x: int| 0 <= x < map.tiles && #[trigger] (s.entered)(x, w) implies in_tree(wave.tree@)(x) by {
            if new(x) {
                let here = |y: int| if y == x { 1int } else { 0 };
                change(zero, here, map.tiles, x);
                smaller(here, only(new, one()), map.tiles);
            }
        }
        nothing(only(new, count(captures_of(s, w))), map.tiles);
    }

    pub(super) proof fn a_wave_is_complete(self, after: Self, play: Play, names: Seq<int>, w: int, wave: Growing, sum: Sum)
        requires
            self.is_ready(),
            self.is_growing(play, names, w, wave.tree@, wave.tried@, sum),
            sum.left == 0,
            after == (Plans { waves: after.waves, ..self }),
            after.waves@.len() == self.waves@.len() + 1,
            after.waves@.take(self.waves@.len() as int) == self.waves@,
            after.waves@[self.waves@.len() as int]@ == wave.tree@,
        ensures
            after.is_ending(play, names.push(w), sum),
    {
        let (map, s, round) = (map_of(*self.land), state(play, play.len()), play.len());
        let more = names.push(w);
        self.nothing_is_left(play, names, w, wave, sum);
        self.the_counts_match(play, names, w);
        invariants(map, play, round);
        assert forall|i: int| 0 <= i < more.len() implies is_wave(*self.land, play, #[trigger] more[i], after.waves@[i]@, i) by {
            if i < names.len() {
                assert(more[i] == names[i]);
                assert(after.waves@.take(self.waves@.len() as int)[i] == after.waves@[i]);
            } else {
                assert forall|x: int| #[trigger] (s.entered)(x, w) implies
                    exists|i: int| 0 <= i < wave.tree@.len() && (#[trigger] wave.tree@[i]).0 == x by {
                    assert(in_tree(wave.tree@)(x));
                }
            }
        }
        assert(after.made() == self.made());
        let new = still_enters(s, w, in_tree(wave.tree@));
        nothing(only(new, self.stage().adds(captures_of(s, w))), map.tiles);
        nothing(only(new, count(captures_of(s, w))), map.tiles);
        assert forall|x: int| 0 < x < map.tiles implies (#[trigger] after.captured@[x] <==> (s.captor)(x) > w - 1) by {
            let captor = (s.captor)(x);
            assert(is_consistent(s, x, round));
            assert(self.captured@[x] <==> captor >= last_of(play, names) || in_tree(wave.tree@)(x) && captor == w);
            if captor > 0 {
                a_capture_counts(map, s, x);
            }
            if captor == w {
                assert((s.entered)(x, w));
            }
        }
    }

    // Reaching the tiles.

    /// What the search for connected tiles knows after looking at the sides of some.
    pub(super) open spec fn is_reach(self, is_reached: Seq<bool>, reached: Seq<usize>, next: int) -> bool {
        let land = *self.land;
        &&& is_reached.len() == land.sides@.len()
        &&& 0 <= next <= reached.len()
        &&& is_reached[0]
        &&& reached.len() == total(marks(is_reached), is_reached.len())
        &&& forall|i: int| 0 <= i < reached.len() ==> (#[trigger] reached[i]) < land.sides@.len()
        &&& forall|x: int| 0 <= x < land.sides@.len() && #[trigger] is_reached[x] ==> exists|i: int| 0 <= i < reached.len() && #[trigger] reached[i] == x
        &&& forall|i: int, k: int| 0 <= i < next && 0 <= k < land.sides@[reached[i] as int]@.len()
            ==> self.leads_on(is_reached, reached[i] as int, k)
    }

    pub(super) open spec fn leads_on(self, is_reached: Seq<bool>, from: int, k: int) -> bool {
        let to = self.land.sides@[from]@[k].tile as int;
        is_reached[to] || self.captured@[to]
    }

    pub(super) proof fn one_more_is_reached(
        self, old: Seq<bool>, new: Seq<bool>, reached: Seq<usize>, more: Seq<usize>, next: int, tile: usize,
    )
        requires
            self.is_reach(old, reached, next),
            tile < old.len(),
            !old[tile as int],
            new == old.update(tile as int, true),
            more == reached.push(tile),
        ensures
            self.is_reach(new, more, next),
    {
        change(marks(old), marks(new), old.len(), tile as int);
        assert forall|x: int| 0 <= x < new.len() && #[trigger] new[x]
            implies exists|i: int| 0 <= i < more.len() && #[trigger] more[i] == x by {
            if x == tile {
                assert(more[reached.len() as int] == x);
            } else {
                assert(old[x]);
                let i = choose|i: int| 0 <= i < reached.len() && #[trigger] reached[i] == x;
                assert(more[i] == x);
            }
        }
        assert forall|i: int, k: int| 0 <= i < next && 0 <= k < self.land.sides@[more[i] as int]@.len()
            implies self.leads_on(new, more[i] as int, k) by {
            assert(more[i] == reached[i]);
            assert(self.leads_on(old, reached[i] as int, k));
        }
    }

    pub(super) proof fn captures_are_reached(self, play: Play, names: Seq<int>, sum: Sum, is_reached: Seq<bool>, reached: Seq<usize>)
        requires
            self.is_ready(),
            self.is_ending(play, names, sum),
            self.is_reach(is_reached, reached, reached.len() as int),
        ensures
            reached.len() > self.target.captures - sum.later.captures,
    {
        let (map, s, round) = (map_of(*self.land), state(play, play.len()), play.len());
        let before = last_of(play, names) - 1;
        invariants(map, play, round);
        assert forall|x: int| 0 < x < map.tiles && 0 < #[trigger] (s.captor)(x) <= before implies is_reached[x] by {
            self.a_capture_is_reached(play, names, sum, is_reached, reached, round, x);
        }
        let less = |x: int| if x == 0 { 0 } else { marks(is_reached)(x) };
        smaller(captured(s, before), less, map.tiles);
        change(marks(is_reached), less, map.tiles, 0);
    }

    proof fn a_capture_is_reached(
        self, play: Play, names: Seq<int>, sum: Sum, is_reached: Seq<bool>, reached: Seq<usize>, turn: nat, x: int,
    )
        requires
            self.is_ready(),
            self.is_ending(play, names, sum),
            self.is_reach(is_reached, reached, reached.len() as int),
            turn <= play.len(),
            0 < x < self.land.sides@.len(),
            0 < (state(play, turn).captor)(x) <= last_of(play, names) - 1,
        ensures
            is_reached[x],
        decreases turn,
    {
        let map = map_of(*self.land);
        if turn > 0 {
            let before = (turn - 1) as nat;
            a_turn_is_legal(map, play, before);
            let s = state(play, before);
            if (s.captor)(x) != 0 {
                self.a_capture_is_reached(play, names, sum, is_reached, reached, before, x);
            } else {
                let m = play[before as int].unwrap();
                assert(m.end == x);
                if m.start != 0 {
                    assert(is_consistent(s, m.start, before));
                    self.a_capture_is_reached(play, names, sum, is_reached, reached, before, m.start);
                }
                let k = choose|k: int| leads(*self.land, m.start, k, x);
                let i = choose|i: int| 0 <= i < reached.len() && #[trigger] reached[i] == m.start;
                assert(self.leads_on(is_reached, reached[i] as int, k));
                what_stays(map, play, turn);
            }
        }
    }
}

/// Whether a wave is the last one that captures something before some others.
pub(super) open spec fn is_next_wave(map: Map, play: Play, names: Seq<int>, w: int) -> bool {
    let s = state(play, play.len());
    &&& 0 < w < last_of(play, names)
    &&& catch(map, s, w) > 0
    &&& total(later_waves(map, s, w), play.len() + 1) == names.len()
}

/// Whether a wave enters the tiles of a tree, among others.
pub(super) open spec fn is_part(s: State, wave: int, tree: Seq<(usize, bool)>) -> bool {
    &&& forall|i: int| 0 <= i < tree.len() ==> (s.entered)((#[trigger] tree[i]).0 as int, wave)
        && (tree[i].1 <==> (s.captor)(tree[i].0 as int) == wave)
    &&& forall|i: int, k: int| 0 <= i < k < tree.len() ==> (#[trigger] tree[i]).0 != (#[trigger] tree[k]).0
}

proof fn a_land_is_small(land: Land)
    requires is_sound(land),
    ensures land.sides@.len() <= 0x10_0000,
{
    reveal(is_sound);
}

/// Whether every side of the general and of a tree's tiles is known.
#[verifier::opaque]
pub(super) open spec fn has_all_sides(
    land: Land, tree: Seq<(usize, bool)>, tried: Seq<bool>, captured: Seq<bool>, open: Seq<Open>,
) -> bool {
    forall|x: int, k: int| (x == 0 || in_tree(tree)(x)) && 0 <= x < land.sides@.len() && 0 <= k < land.sides@[x]@.len()
        ==> knows(tried, captured, open, (#[trigger] land.sides@[x]@[k]).tile as int)
}

pub(super) proof fn a_side(land: Land, x: int, k: int)
    requires
        is_sound(land),
        0 <= x < land.sides@.len(),
        0 <= k < land.sides@[x]@.len(),
    ensures
        is_side(land, x, land.sides@[x]@[k]),
        land.sides@[x]@[k].back <= NO_WAY,
{
    reveal(is_sound);
    assert(land.sides@[land.sides@[x]@[k].tile as int]@.len() <= NO_WAY);
}

pub(super) open spec fn knows(tried: Seq<bool>, captured: Seq<bool>, open: Seq<Open>, tile: int) -> bool {
    tried[tile] || captured[tile] || exists|i: int| 0 <= i < open.len() && (#[trigger] open[i]).side.tile == tile
}

proof fn one_side_is_tried(
    land: Land, tree: Seq<(usize, bool)>, tried: Seq<bool>, captured: Seq<bool>, before: Seq<Open>, others: Seq<Open>, tile: int,
)
    requires
        is_sound(land),
        tried.len() == land.sides@.len(),
        0 <= tile < tried.len(),
        before.len() > 0,
        others == before.drop_last(),
        tile == before.last().side.tile,
        has_all_sides(land, tree, tried, captured, before),
    ensures
        has_all_sides(land, tree, tried.update(tile, true), captured, others),
{
    reveal(has_all_sides);
    let now = tried.update(tile, true);
    assert forall|x: int, k: int| (x == 0 || in_tree(tree)(x)) && 0 <= x < land.sides@.len() && 0 <= k < land.sides@[x]@.len()
        implies knows(now, captured, others, (#[trigger] land.sides@[x]@[k]).tile as int) by {
        let y = land.sides@[x]@[k].tile as int;
        a_side(land, x, k);
        assert(knows(tried, captured, before, y));
        assert(now[y] == (tried[y] || y == tile));
        if !now[y] && !captured[y] {
            let i = choose|i: int| 0 <= i < before.len() && (#[trigger] before[i]).side.tile == y;
            assert(others[i] == before[i]);
        }
    }
}

/// Whether a tree can go on beyond a side.
pub(super) open spec fn is_root(land: Land, tree: Seq<(usize, bool)>, side: Side) -> bool {
    &&& is_place(land, side.tile as int, side.back as int)
    &&& side.back <= NO_WAY
    &&& leads_back(land, side, in_tree(tree))
    &&& land.distances@[side.tile as int] <= tree.len() + 1
}

proof fn in_more(tree: Seq<(usize, bool)>, tile: usize, captures: bool)
    ensures
        forall|x: int| #[trigger] in_tree(tree.push((tile, captures)))(x) <==> in_tree(tree)(x) || x == tile,
{
    let more = tree.push((tile, captures));
    assert forall|x: int| #[trigger] in_tree(more)(x) <==> in_tree(tree)(x) || x == tile by {
        if in_tree(tree)(x) {
            let i = choose|i: int| 0 <= i < tree.len() && (#[trigger] tree[i]).0 == x;
            assert(more[i] == tree[i]);
        }
        if x == tile {
            assert(more[tree.len() as int].0 == x);
        }
        if in_tree(more)(x) && x != tile {
            let i = choose|i: int| 0 <= i < more.len() && (#[trigger] more[i]).0 == x;
            assert(more[i] == tree[i]);
        }
    }
}

proof fn fewer_are_a_list(levels: Seq<Vec<Rows>>, all: Seq<Open>, some: Seq<Open>, most: int)
    requires
        is_list(levels, all, most),
        all.len() > 0,
        some == all.drop_last(),
    ensures
        is_list(levels, some, most),
{
    assert forall|i: int| 0 <= i < some.len() implies is_opened(
        levels, trees_before(some, i), (#[trigger] some[i]).trees@, some[i].side, most) by {
        assert(some[i] == all[i]);
        assert(trees_before(some, i) == trees_before(all, i));
    }
}

proof fn shorter_is_a_list(levels: Seq<Vec<Rows>>, open: Seq<Open>, most: int)
    requires
        is_list(levels, open, most),
        most > 0,
    ensures
        is_list(levels, open, most - 1),
{
    assert forall|i: int| 0 <= i < open.len() implies is_opened(
        levels, trees_before(open, i), (#[trigger] open[i]).trees@, open[i].side, most - 1) by {
        assert(is_opened(levels, trees_before(open, i), open[i].trees@, open[i].side, most));
    }
}

pub(super) proof fn one_more_is_open(levels: Seq<Vec<Rows>>, old: Seq<Open>, new: Seq<Open>, most: int)
    requires
        is_list(levels, old, most),
        new.len() == old.len() + 1,
        new.drop_last() =~= old,
        is_opened(levels, trees_before(old, old.len() as int), new.last().trees@, new.last().side, most),
    ensures
        is_list(levels, new, most),
{
    assert forall|i: int| 0 <= i < new.len() implies is_opened(
        levels, trees_before(new, i), (#[trigger] new[i]).trees@, new[i].side, most) by {
        if i > 0 {
            assert(new.drop_last()[i - 1] == new[i - 1]);
        }
        if i < old.len() {
            assert(new.drop_last()[i] == new[i]);
            assert(trees_before(new, i) == trees_before(old, i));
        }
    }
}

/// Finds the last wave up to a turn that captures something.
proof fn last_wave(map: Map, play: Play, before: nat) -> (w: int)
    requires
        is_play(map, play),
        before <= play.len(),
        captures(map, state(play, play.len()), before as int) > 0,
    ensures
        0 < w <= before,
        catch(map, state(play, play.len()), w) > 0,
        total(later_waves(map, state(play, play.len()), w), play.len() + 1)
            == total(later_waves(map, state(play, play.len()), before as int), play.len() + 1),
    decreases before,
{
    let s = state(play, play.len());
    if before == 0 {
        nothing(captured(s, 0), map.tiles);
        0
    } else {
        one_wave(map, play, before);
        if catch(map, s, before as int) > 0 { before as int } else { last_wave(map, play, (before - 1) as nat) }
    }
}

pub(super) open spec fn marks(is_marked: Seq<bool>) -> spec_fn(int) -> int {
    |x: int| if is_marked[x] { 1int } else { 0 }
}

pub(super) proof fn home_is_reached(is_reached: Seq<bool>)
    requires
        is_reached.len() > 0,
        is_reached =~= Seq::new(is_reached.len(), |x: int| x == 0),
    ensures
        total(marks(is_reached), is_reached.len()) == 1,
{
    let zero = |x: int| 0int;
    nothing(zero, is_reached.len());
    change(zero, marks(is_reached), is_reached.len(), 0);
}

pub(super) proof fn reached_is_less(is_reached: Seq<bool>, reached: Seq<usize>)
    requires reached.len() == total(marks(is_reached), is_reached.len()),
    ensures reached.len() <= is_reached.len(),
{
    all_ones(is_reached.len());
    smaller(marks(is_reached), |x: int| 1int, is_reached.len());
}

proof fn all_ones(n: nat)
    ensures total(|x: int| 1int, n) == n,
    decreases n,
{
    if n > 0 {
        all_ones((n - 1) as nat);
    }
}

} // verus!
