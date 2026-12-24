//! Settles whether a round allows a number of captures, by going through all plans.
//!
//! It builds plans from the last wave to the first and enters one tile at a time. For
//! each tile it tries three things: this wave captures it, passes it or leaves it out. It
//! gives up on a partial plan when no play can start with other waves and end like it:
//!
//! - The bound of the plan is below 0. No play pays more in prices than it gets back.
//! - The general cannot reach enough tiles for the captures that are left.
//! - An army would have to divide in a way that the real rules do not allow.

#![expect(clippy::needless_range_loop, reason = "the proofs talk about indices")]

#[cfg(verus_only)]
pub(super) mod proof;

#[cfg(verus_only)]
use {
    super::bound::{plays::*, proof::*},
    super::divide::proof::{are_tiles, flags, is_end},
    super::proof::{Play, captures, change, is_play, is_real, nothing, state},
    proof::*,
    vstd::prelude::*,
};

use super::OpeningMove;
use super::bound::{Bound, Open, last_trees};
use super::divide::{can_divide, catch};
use super::land::{HOME, Land};
use super::moves::{self, Tree};
use super::wave::{Later, Target};

/// How many moves to try for a plan before it counts as unplayable.
const MOST_TRIES: usize = 1_000_000;

/// What there is to know about a number of captures.
#[cfg_attr(verus_only, verus_verify)]
pub(super) struct Answer {
    /// The moves of a plan, if it found one.
    pub(super) moves: Option<Vec<OpeningMove>>,
    /// Whether it is proved that no play captures as many tiles.
    pub(super) is_impossible: bool,
}

/// Looks for a plan until there is one, all are ruled out or no `steps` are left.
#[cfg_attr(verus_only, verus_spec(answer =>
    requires
        is_sound(*land),
        target.is_possible(),
        bound.is_usable(),
        *bound.land == *land,
        bound.target == target,
        exists|made: Made| #[trigger] is_made_from(*bound, made),
    ensures
        answer.is_impossible ==> forall|play: Play| #[trigger] is_play(map_of(*land), play) && is_real(play)
            && play.len() == target.round
            ==> captures(map_of(*land), state(play, play.len()), play.len() as int) != target.captures,
))]
pub(super) fn settle(land: &Land, target: Target, bound: &Bound, steps: &mut usize) -> Answer {
    let mut plans = Plans {
        land,
        target,
        bound,
        steps: *steps,
        captured: vec![false; land.sides.len()],
        waves: vec![],
        moves: None,
    };
    let start = Sum {
        later: Later {
            captures: 0,
            passes: 0,
        },
        priced: bound.refund,
        left: 0,
    };
    proof_decl! { let ghost before = plans; }
    let is_impossible = plans.precede(start);
    proof! {
        if is_impossible {
            assert forall|play: Play| #[trigger] is_play(map_of(*land), play) && is_real(play) && play.len() == target.round
                implies captures(map_of(*land), state(play, play.len()), play.len() as int) != target.captures by {
                if captures(map_of(*land), state(play, play.len()), play.len() as int) == target.captures {
                    before.every_play_ends(play, start);
                    assert(before.is_ending(play, Seq::empty(), start));
                }
            }
        }
    }
    *steps = plans.steps;
    Answer {
        moves: plans.moves,
        is_impossible,
    }
}

/// All plans with the same last waves.
#[cfg_attr(verus_only, verus_verify)]
struct Plans<'a> {
    land: &'a Land,
    target: Target,
    bound: &'a Bound<'a>,
    /// How many more tiles it may look at.
    steps: usize,
    /// Which tiles the waves capture.
    captured: Vec<bool>,
    /// The waves, from the last one. They are complete.
    waves: Vec<Tree>,
    moves: Option<Vec<OpeningMove>>,
}

/// The wave before the complete ones.
#[cfg_attr(verus_only, verus_verify)]
struct Growing {
    tree: Tree,
    /// The tiles that it enters or leaves out.
    tried: Vec<bool>,
}

/// What the waves add up to, with the growing one.
#[derive(Clone, Copy)]
#[cfg_attr(verus_only, verus_verify)]
struct Sum {
    later: Later,
    /// What the waves are worth, with prices.
    priced: i64,
    /// How many tiles the growing wave still enters.
    left: usize,
}

#[cfg_attr(verus_only, verus_verify)]
impl Plans<'_> {
    /// Puts every possible wave before the others. Returns whether no play ends like this.
    #[cfg_attr(verus_only, verus_spec(is_impossible =>
        requires
            old(self).is_ready(),
            old(self).is_fine(sum),
            sum.left == 0,
        ensures
            final(self).is_like(*old(self)),
            is_impossible ==> forall|play: Play, names: Seq<int>| !#[trigger] old(self).is_ending(play, names, sum),
        decreases old(self).steps, 0int,
    ))]
    fn precede(&mut self, sum: Sum) -> bool {
        if self.steps == 0 || self.moves.is_some() {
            return false;
        }
        self.steps -= 1;
        let left = self.target.captures - sum.later.captures;
        let entered = sum.later.captures + sum.later.passes;
        if !self.can_reach(left) {
            proof! {
                assert forall|play: Play, names: Seq<int>| !#[trigger] old(self).is_ending(play, names, sum) by {
                    if old(self).is_ending(play, names, sum) {
                        assert(self.is_ending(play, names, sum));
                    }
                }
            }
            return true;
        }
        if !can_divide(self.land, self.target.round, &self.waves, left, entered) {
            proof! {
                assert forall|play: Play, names: Seq<int>| !#[trigger] old(self).is_ending(play, names, sum) by {
                    if old(self).is_ending(play, names, sum) {
                        old(self).an_ending_is_an_end(play, names, sum);
                        assert(is_end(*self.land, play, self.waves@, names, left as int, entered as int));
                    }
                }
            }
            return true;
        }
        if left == 0 {
            self.moves = replay(self.land, self.target.round, &self.waves);
            return false;
        }
        let most = self.target.most_entered(sum.later);
        if !self.bound.covers(self.waves.len(), most) {
            return false;
        }
        let mut is_impossible = true;
        #[cfg_attr(verus_only, verus_spec(
            invariant
                self.is_ready(),
                self.is_like(*old(self)),
                self.steps < old(self).steps,
                self.is_fine(sum),
                sum.left == 0,
                most == self.most_next(sum),
                most <= self.stage().largest,
                is_impossible ==> forall|play: Play, names: Seq<int>, w: int, e: usize| 1 <= e < entered
                    ==> !#[trigger] self.is_starting(play, names, w, sum, e),
        ))]
        for entered in 1..=most {
            let mut wave = Growing {
                tree: vec![],
                tried: vec![false; self.land.sides.len()],
            };
            let mut open = vec![];
            proof_decl! { let ghost whole = sum; }
            let sum = Sum {
                later: sum.later,
                priced: sum.priced,
                left: entered,
            };
            proof! { reveal(is_sound); }
            self.open(&wave, &mut open, HOME, entered);
            proof_decl! { let ghost before = *self; let ghost start = wave; }
            proof! { before.a_start_is_open(wave, open@, sum); }
            if !self.grow(&mut wave, &mut open, sum) {
                is_impossible = false;
            }
            proof! {
                assert forall|play: Play, names: Seq<int>, w: int, e: usize| is_impossible && 1 <= e <= entered
                    implies !#[trigger] self.is_starting(play, names, w, whole, e) by {
                    if e == entered && before.is_starting(play, names, w, whole, e) {
                        before.a_start_grows(play, names, w, start, whole, sum);
                    }
                    assert(!before.is_starting(play, names, w, whole, e));
                }
            }
        }
        proof! {
            if is_impossible {
                assert forall|play: Play, names: Seq<int>| !#[trigger] old(self).is_ending(play, names, sum) by {
                    if old(self).is_ending(play, names, sum) {
                        assert(self.is_ending(play, names, sum));
                        let (w, e) = self.a_wave_comes_before(play, names, sum);
                        assert(self.is_starting(play, names, w, sum, e));
                    }
                }
            }
        }
        is_impossible
    }

    /// Lets a wave enter the `open` tiles in every way.
    #[cfg_attr(verus_only, verus_spec(is_impossible =>
        requires
            old(self).is_ready(),
            old(self).is_fine(sum),
            old(self).is_open(*old(wave), old(open)@, sum),
        ensures
            final(self).is_like(*old(self)),
            final(wave).tree@ == old(wave).tree@,
            final(wave).tried@ == old(wave).tried@,
            final(open)@ == old(open)@,
            is_impossible ==> forall|play: Play, names: Seq<int>, w: int|
                !#[trigger] old(self).is_growing(play, names, w, old(wave).tree@, old(wave).tried@, sum),
        decreases old(self).steps, 0int,
    ))]
    fn grow(&mut self, wave: &mut Growing, open: &mut Vec<Open>, sum: Sum) -> bool {
        if self.steps == 0 || self.moves.is_some() {
            return false;
        }
        self.steps -= 1;
        proof! { self.likes_have_the_same_plays(*old(self)); }
        if sum.left == 0 {
            return self.complete(wave, sum);
        }
        let more = (self.bound).finish(self.waves.len(), last_trees(open), sum.left, sum.later);
        if more < -sum.priced {
            proof! {
                assert forall|play: Play, names: Seq<int>, w: int|
                    !#[trigger] old(self).is_growing(play, names, w, old(wave).tree@, old(wave).tried@, sum) by {
                    if old(self).is_growing(play, names, w, old(wave).tree@, old(wave).tried@, sum) {
                        old(self).the_bound_holds(play, names, w, *wave, open@, sum, more);
                    }
                }
            }
            return true;
        }
        self.branch(wave, open, sum)
    }

    /// Captures the last open tile, passes it or leaves it out.
    #[cfg_attr(verus_only, verus_spec(is_impossible =>
        requires
            old(self).is_ready(),
            old(self).is_fine(sum),
            old(self).is_open(*old(wave), old(open)@, sum),
            sum.left > 0,
        ensures
            final(self).is_like(*old(self)),
            final(wave).tree@ == old(wave).tree@,
            final(wave).tried@ == old(wave).tried@,
            final(open)@ == old(open)@,
            is_impossible ==> forall|play: Play, names: Seq<int>, w: int|
                !#[trigger] old(self).is_growing(play, names, w, old(wave).tree@, old(wave).tried@, sum),
        decreases old(self).steps, 2int,
    ))]
    fn branch(&mut self, wave: &mut Growing, open: &mut Vec<Open>, sum: Sum) -> bool {
        let Some(top) = open.pop() else {
            proof! {
                assert forall|play: Play, names: Seq<int>, w: int|
                    !#[trigger] old(self).is_growing(play, names, w, old(wave).tree@, old(wave).tried@, sum) by {
                    if old(self).is_growing(play, names, w, old(wave).tree@, old(wave).tried@, sum) {
                        old(self).something_is_open(play, names, w, *wave, open@, sum);
                    }
                }
            }
            return true;
        };
        let tile = top.side.tile;
        if wave.tried[tile] {
            open.push(top);
            return false;
        }
        proof_decl! { let ghost others = open@; }
        wave.tried[tile] = true;
        proof! { old(self).one_is_tried(*old(wave), *wave, old(open)@, others, sum, tile as int); }
        let height = open.len();
        self.open(wave, open, tile, sum.left - 1);
        proof! { old(self).more_is_open(*old(wave), *wave, old(open)@, others, open@, sum, tile as int); }
        let is_no_capture = self.enter(wave, open, tile, true, sum);
        proof! { self.likes_have_the_same_plays(*old(self)); }
        let is_no_pass = self.enter(wave, open, tile, false, sum);
        open.truncate(height);
        proof! {
            assert(open@ =~= others);
            self.likes_have_the_same_plays(*old(self));
        }
        proof_decl! { let ghost skipped = *wave; }
        let is_needed = self.grow(wave, open, sum);
        wave.tried[tile] = false;
        open.push(top);
        proof! {
            assert(wave.tried@ =~= old(wave).tried@);
            assert(open@ =~= old(open)@);
            assert forall|play: Play, names: Seq<int>, w: int| is_no_capture && is_no_pass && is_needed
                implies !#[trigger] old(self).is_growing(play, names, w, old(wave).tree@, old(wave).tried@, sum) by {
                if old(self).is_growing(play, names, w, old(wave).tree@, old(wave).tried@, sum) {
                    old(self).one_way_fits(play, names, w, *old(wave), skipped, sum, tile as int);
                }
            }
        }
        is_no_capture && is_no_pass && is_needed
    }

    /// Enters a tile.
    #[cfg_attr(verus_only, verus_spec(is_impossible =>
        requires
            old(self).is_ready(),
            old(self).is_fine(sum),
            sum.left > 0,
            0 < tile < old(self).land.sides@.len(),
            old(wave).tried@.len() == old(self).land.sides@.len(),
            old(self).is_entered(*old(wave), old(open)@, sum, tile as int, captures),
        ensures
            final(self).is_like(*old(self)),
            final(wave).tree@ == old(wave).tree@,
            final(wave).tried@ == old(wave).tried@,
            final(open)@ == old(open)@,
            is_impossible ==> forall|play: Play, names: Seq<int>, w: int|
                !#[trigger] old(self).enters_next(play, names, w, old(wave).tree@, old(wave).tried@, sum, tile as int, captures),
        decreases old(self).steps, 1int,
    ))]
    fn enter(
        &mut self,
        wave: &mut Growing,
        open: &mut Vec<Open>,
        tile: usize,
        captures: bool,
        sum: Sum,
    ) -> bool {
        let size = if captures { (1, 1) } else { (1, 0) };
        let next = Sum {
            later: sum.later.after(size),
            priced: sum.priced + self.bound.enter(self.waves.len(), tile, captures),
            left: sum.left - 1,
        };
        let before = self.captured[tile];
        self.captured[tile] = captures;
        wave.tree.push((tile, captures));
        proof_decl! { let ghost middle = *self; let ghost grown = *wave; }
        let is_impossible = self.grow(wave, open, next);
        wave.tree.pop();
        self.captured[tile] = before;
        proof! {
            assert(wave.tree@ =~= old(wave).tree@);
            assert(self.captured@ =~= old(self).captured@);
            assert forall|play: Play, names: Seq<int>, w: int| is_impossible
                implies !#[trigger] old(self).enters_next(play, names, w, old(wave).tree@, old(wave).tried@, sum, tile as int, captures) by {
                if old(self).enters_next(play, names, w, old(wave).tree@, old(wave).tried@, sum, tile as int, captures) {
                    old(self).a_tile_is_entered(middle, play, names, w, *old(wave), grown, sum, next, tile as int, captures);
                    assert(middle.is_growing(play, names, w, grown.tree@, grown.tried@, next));
                }
            }
        }
        is_impossible
    }

    /// Lets the growing wave enter the sides of a tile, for up to `most` more tiles.
    #[cfg_attr(verus_only, verus_spec(
        requires
            self.is_ready(),
            tile < self.land.sides@.len(),
            wave.tried@.len() == self.land.sides@.len(),
            most <= self.stage().largest,
            is_list(self.stage().levels@, old(open)@, most as int),
        ensures
            old(open)@.len() <= final(open)@.len(),
            final(open)@.take(old(open)@.len() as int) == old(open)@,
            is_list(self.stage().levels@, final(open)@, most as int),
            forall|i: int| old(open)@.len() <= i < final(open)@.len()
                ==> is_side(*self.land, tile as int, (#[trigger] final(open)@[i]).side),
            forall|k: int| 0 <= k < self.land.sides@[tile as int]@.len()
                ==> self.is_known(*wave, final(open)@, (#[trigger] self.land.sides@[tile as int]@[k]).tile as int),
    ))]
    fn open(&self, wave: &Growing, open: &mut Vec<Open>, tile: usize, most: usize) {
        let sides = &self.land.sides[tile];
        #[cfg_attr(verus_only, verus_spec(
            invariant
                self.is_ready(),
                tile < self.land.sides@.len(),
                sides@ == self.land.sides@[tile as int]@,
                wave.tried@.len() == self.land.sides@.len(),
                most <= self.stage().largest,
                old(open)@.len() <= open@.len(),
                open@.take(old(open)@.len() as int) == old(open)@,
                is_list(self.stage().levels@, open@, most as int),
                forall|i: int| old(open)@.len() <= i < open@.len()
                    ==> is_side(*self.land, tile as int, (#[trigger] open@[i]).side),
                forall|k: int| 0 <= k < index ==> self.is_known(*wave, open@, (#[trigger] sides@[k]).tile as int),
        ))]
        for index in 0..sides.len() {
            let side = sides[index];
            proof! { a_side(*self.land, tile as int, index as int); }
            if wave.tried[side.tile] || self.captured[side.tile] || is_in(open, side.tile) {
                continue;
            }
            let trees = (self.bound).open(self.waves.len(), last_trees(open), side, most);
            proof_decl! { let ghost before = open@; }
            open.push(Open { side, trees });
            proof! { one_more_is_open(self.stage().levels@, before, open@, most as int); }
            proof! {
                assert(open@.take(old(open)@.len() as int) =~= before.take(old(open)@.len() as int));
                assert forall|k: int| 0 <= k <= index implies self.is_known(*wave, open@, (#[trigger] sides@[k]).tile as int) by {
                    if k < index {
                        assert(self.is_known(*wave, before, sides@[k].tile as int));
                        self.known_stays(*wave, before, open@, sides@[k].tile as int);
                    } else {
                        assert(open@[open@.len() - 1].side.tile == side.tile);
                    }
                }
            }
        }
    }

    /// Goes on with the waves before a complete one.
    #[cfg_attr(verus_only, verus_spec(is_impossible =>
        requires
            old(self).is_ready(),
            old(self).is_fine(sum),
            sum.left == 0,
            are_tiles(*old(self).land, wave.tree@),
        ensures
            final(self).is_like(*old(self)),
            is_impossible ==> forall|play: Play, names: Seq<int>, w: int|
                !#[trigger] old(self).is_growing(play, names, w, wave.tree@, wave.tried@, sum),
        decreases old(self).steps, 1int,
    ))]
    fn complete(&mut self, wave: &Growing, sum: Sum) -> bool {
        if catch(&wave.tree) == 0 {
            proof! {
                assert forall|play: Play, names: Seq<int>, w: int| !#[trigger] old(self).is_growing(play, names, w, wave.tree@, wave.tried@, sum) by {
                    if old(self).is_growing(play, names, w, wave.tree@, wave.tried@, sum) {
                        old(self).nothing_is_left(play, names, w, *wave, sum);
                    }
                }
            }
            return true;
        }
        self.waves.push(copy(&wave.tree));
        proof_decl! { let ghost middle = *self; }
        let is_impossible = self.precede(sum);
        self.waves.pop();
        proof! {
            assert(self.waves@ =~= old(self).waves@);
            assert forall|play: Play, names: Seq<int>, w: int| is_impossible
                implies !#[trigger] old(self).is_growing(play, names, w, wave.tree@, wave.tried@, sum) by {
                if old(self).is_growing(play, names, w, wave.tree@, wave.tried@, sum) {
                    old(self).a_wave_is_complete(middle, play, names, w, *wave, sum);
                    assert(middle.is_ending(play, names.push(w), sum));
                }
            }
        }
        is_impossible
    }

    /// Returns whether `left` tiles connect to the general without those that later waves
    /// capture. Every tile is entered from one that was captured before it.
    #[cfg_attr(verus_only, verus_spec(can_reach =>
        requires self.is_ready(),
        ensures
            !can_reach ==> forall|play: Play, names: Seq<int>, sum: Sum| left == self.target.captures - sum.later.captures
                ==> !#[trigger] self.is_ending(play, names, sum),
    ))]
    fn can_reach(&self, left: usize) -> bool {
        proof! { reveal(is_sound); }
        let mut is_reached = vec![false; self.land.sides.len()];
        is_reached[HOME] = true;
        let mut reached = vec![HOME];
        let mut next = 0;
        proof! { home_is_reached(is_reached@); }
        #[cfg_attr(verus_only, verus_spec(
            invariant
                self.is_ready(),
                self.is_reach(is_reached@, reached@, next as int),
            decreases self.land.sides@.len() - next,
        ))]
        while next < reached.len() {
            if reached.len() > left {
                return true;
            }
            proof! { reached_is_less(is_reached@, reached@); }
            let from = reached[next];
            let sides = &self.land.sides[from];
            #[cfg_attr(verus_only, verus_spec(
                invariant
                    self.is_ready(),
                    next < reached@.len(),
                    from == reached@[next as int],
                    from < self.land.sides@.len(),
                    sides@ == self.land.sides@[from as int]@,
                    self.is_reach(is_reached@, reached@, next as int),
                    forall|k: int| 0 <= k < index
                        ==> is_reached@[(#[trigger] sides@[k]).tile as int] || self.captured@[sides@[k].tile as int],
            ))]
            for index in 0..sides.len() {
                let tile = sides[index].tile;
                proof! { a_side(*self.land, from as int, index as int); }
                if !is_reached[tile] && !self.captured[tile] {
                    proof_decl! { let ghost before = (is_reached@, reached@); }
                    is_reached[tile] = true;
                    reached.push(tile);
                    proof! { self.one_more_is_reached(before.0, is_reached@, before.1, reached@, next as int, tile); }
                }
            }
            next += 1;
        }
        proof! {
            if reached.len() <= left {
                assert forall|play: Play, names: Seq<int>, sum: Sum| left == self.target.captures - sum.later.captures
                    implies !#[trigger] self.is_ending(play, names, sum) by {
                    if self.is_ending(play, names, sum) {
                        self.captures_are_reached(play, names, sum, is_reached@, reached@);
                    }
                }
            }
        }
        reached.len() > left
    }
}

#[cfg_attr(verus_only, verus_spec(copy =>
    ensures copy@ == tree@,
))]
fn copy(tree: &Tree) -> Tree {
    let mut copy = Vec::with_capacity(tree.len());
    #[cfg_attr(verus_only, verus_spec(
        invariant copy@ == tree@.take(index as int),
    ))]
    for index in 0..tree.len() {
        copy.push(tree[index]);
        proof! { assert(copy@ =~= tree@.take(index + 1)); }
    }
    proof! { assert(copy@ =~= tree@); }
    copy
}

#[cfg_attr(verus_only, verus_spec(is_in =>
    ensures is_in == exists|i: int| 0 <= i < open@.len() && (#[trigger] open@[i]).side.tile == tile,
))]
fn is_in(open: &[Open], tile: usize) -> bool {
    #[cfg_attr(verus_only, verus_spec(
        invariant forall|i: int| 0 <= i < index ==> (#[trigger] open@[i]).side.tile != tile,
    ))]
    for index in 0..open.len() {
        if open[index].side.tile == tile {
            return true;
        }
    }
    false
}

#[cfg_attr(verus_only, verus_verify(external_body))]
fn replay(land: &Land, round: usize, waves: &[Tree]) -> Option<Vec<OpeningMove>> {
    let waves: Vec<Tree> = waves.iter().rev().cloned().collect();
    let mut tries = MOST_TRIES;
    moves::play(land, round, &waves, &mut tries)
}
