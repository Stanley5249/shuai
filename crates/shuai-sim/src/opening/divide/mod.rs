//! Tells whether waves can divide their armies as a plan needs.
//!
//! A real move takes all armies but one, or half of them. When a plan needs every turn
//! from the departure of one wave on, that leaves little choice: each move enters a new
//! tile of its wave, and no army comes back. Then a small search tells whether such moves
//! exist.

#![expect(clippy::needless_range_loop, reason = "the proofs talk about indices")]

#[cfg(verus_only)]
pub(super) mod proof;

use std::collections::HashSet;

#[cfg(verus_only)]
use {
    super::bound::{plays::leads, proof::is_sound},
    super::proof::Play,
    proof::*,
    vstd::prelude::*,
    vstd::std_specs::{cmp::PartialEqSpec, hash::*},
};

use super::land::Land;
use super::moves::{Tree, moved};

#[cfg(verus_only)]
verus! { broadcast use group_hash_axioms; }

/// Returns whether the last `waves` of a round may work, from the last one. They enter
/// `entered` tiles, and the waves before them capture `before`.
///
/// It only checks plans without a turn to spare. Then the armies outside the general that
/// no capture needs so far form a pool, and each wave can pick up some of them.
#[cfg_attr(verus_only, verus_spec(is_possible =>
    requires
        is_sound(*land),
        round <= 50,
        before <= 1000,
        entered <= 1000,
        forall|i: int| 0 <= i < waves@.len() ==> are_tiles(*land, (#[trigger] waves@[i])@),
    ensures
        waves@.len() == 0 ==> is_possible,
        !is_possible ==> forall|play: Play, names: Seq<int>| play.len() == round
            ==> !#[trigger] is_end(*land, play, waves@, names, before as int, entered as int),
))]
pub(super) fn can_divide(
    land: &Land,
    round: usize,
    waves: &[Tree],
    before: usize,
    entered: usize,
) -> bool {
    if waves.is_empty() {
        return true;
    }
    let mut index = waves.len();
    let first = catch(&waves[index - 1]);
    if round < entered || round - entered != 2 * (before + first) {
        return true;
    }
    // Which sizes of the pool are possible before a wave.
    let mut pools = vec![before > 0; first + 1];
    pools[0] = true;
    // The captures before that wave, and what it and those after it enter.
    let mut until = before;
    let mut left = entered;
    proof! {
        assert forall|play: Play, names: Seq<int>| play.len() == round
            && #[trigger] is_end(*land, play, waves@, names, before as int, entered as int)
            implies is_at(*land, play, names, waves@.len() as int, pools@, until as int, left as int) by {
            the_first_wave(*land, play, waves@, names, before as int, entered as int, pools@);
        }
    }
    #[cfg_attr(verus_only, verus_spec(
        invariant
            is_sound(*land),
            round <= 50,
            until <= 1000 + round,
            left <= 1000,
            0 <= index <= waves@.len(),
            0 < waves@.len(),
            round == 2 * (before + flags(waves@[waves@.len() - 1]@)) + entered,
            forall|i: int| 0 <= i < waves@.len() ==> are_tiles(*land, (#[trigger] waves@[i])@),
            forall|play: Play, names: Seq<int>| play.len() == round
                && #[trigger] is_end(*land, play, waves@, names, before as int, entered as int)
                ==> is_at(*land, play, names, index as int, pools@, until as int, left as int),
        decreases index,
    ))]
    while index > 0 {
        index -= 1;
        let wave = &waves[index];
        let captures = catch(wave);
        until += captures;
        let is_late = round < left || (round - left) / 2 < until;
        if is_late || left < wave.len() {
            proof! {
                assert forall|play: Play, names: Seq<int>| play.len() == round
                    implies !#[trigger] is_end(*land, play, waves@, names, before as int, entered as int) by {
                    if is_end(*land, play, waves@, names, before as int, entered as int) {
                        one_step(*land, play, waves@, names, before as int, entered as int, index as int, pools@, until - captures, left as int);
                    }
                }
            }
            return false;
        }
        let most = (round - left) / 2 - until;
        let mut division = Division {
            land,
            wave,
            failed: HashSet::new(),
        };
        let mut next = vec![false; most + 1];
        let mut is_possible = false;
        #[cfg_attr(verus_only, verus_spec(
            invariant
                is_sound(*land),
                division.land == land,
                division.wave == wave,
                division.is_right(),
                are_tiles(*land, wave@),
                wave@.len() <= left <= 1000,
                captures <= wave@.len(),
                most <= 50,
                next@.len() == most + 1,
                forall|s: int| 0 <= s < spare && #[trigger] is_pool(*land, wave@, pools@, captures as int, s)
                    ==> next@[s] && is_possible,
        ))]
        for spare in 0..=most {
            if division.has_pool(&pools, captures + spare) {
                next[spare] = true;
                is_possible = true;
            }
        }
        proof! {
            assert forall|play: Play, names: Seq<int>| play.len() == round
                && #[trigger] is_end(*land, play, waves@, names, before as int, entered as int)
                implies is_possible && is_at(*land, play, names, index as int, next@, until as int, left - wave@.len()) by {
                one_step(*land, play, waves@, names, before as int, entered as int, index as int, pools@, until - captures, left as int);
            }
        }
        if !is_possible {
            return false;
        }
        pools = next;
        left -= wave.len();
    }
    true
}

/// Counts the captures of a wave.
#[cfg_attr(verus_only, verus_spec(captures =>
    ensures captures == flags(wave@), captures <= wave@.len(),
))]
pub(super) fn catch(wave: &Tree) -> usize {
    let mut captures = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant captures == flags(wave@.take(index as int)), captures <= index <= wave@.len(),
    ))]
    for index in 0..wave.len() {
        proof! { assert(wave@.take(index + 1).drop_last() =~= wave@.take(index as int)); }
        if wave[index].1 {
            captures += 1;
        }
    }
    proof! { assert(wave@.take(wave@.len() as int) =~= wave@); }
    captures
}

/// One wave that enters a new tile with every move.
#[cfg_attr(verus_only, verus_verify)]
struct Division<'a> {
    land: &'a Land,
    wave: &'a Tree,
    /// What does not work out: the armies on each tile, those in the pool and the number
    /// of tiles left.
    failed: HashSet<Vec<usize>>,
}

#[cfg_attr(verus_only, verus_verify)]
impl Division<'_> {
    /// Returns whether one of the `pools` makes up `armies` together with the wave.
    #[cfg_attr(verus_only, verus_spec(has_pool =>
        requires
            old(self).is_right(),
            armies <= 2000,
        ensures
            final(self).is_right(),
            final(self).land == old(self).land,
            final(self).wave == old(self).wave,
            has_pool == is_made_up(*old(self).land, old(self).wave@, pools@, armies as int),
    ))]
    fn has_pool(&mut self, pools: &[bool], armies: usize) -> bool {
        #[cfg_attr(verus_only, verus_spec(
            invariant
                self.is_right(),
                armies <= 2000,
                self.land == old(self).land,
                self.wave == old(self).wave,
                forall|p: int| 0 <= p < pool ==> !#[trigger] is_start(*self.land, self.wave@, pools@, armies as int, p),
        ))]
        for pool in 0..pools.len() {
            if pool < armies && pools[pool] && self.can_leave(armies - pool, pool) {
                proof! { assert(is_start(*self.land, self.wave@, pools@, armies as int, pool as int)); }
                return true;
            }
        }
        false
    }

    /// Returns whether the wave can leave the general with `moved` armies.
    #[cfg_attr(verus_only, verus_spec(can_leave =>
        requires
            old(self).is_right(),
            moved + pool <= 2000,
        ensures
            final(self).is_right(),
            final(self).land == old(self).land,
            final(self).wave == old(self).wave,
            can_leave == can_start(*old(self).land, old(self).wave@, moved as int, pool as int),
    ))]
    fn can_leave(&mut self, moved: usize, pool: usize) -> bool {
        proof! { reveal(is_sound); }
        let mut armies = vec![0; self.wave.len()];
        proof! { assert(armies@ =~= nothing_yet(self.wave@)); }
        #[cfg_attr(verus_only, verus_spec(
            invariant
                self.is_right(),
                moved + pool <= 2000,
                self.land == old(self).land,
                self.wave == old(self).wave,
                self.land.distances@.len() == self.land.sides@.len(),
                armies@ == nothing_yet(self.wave@),
                forall|to: int| 0 <= to < first ==> !#[trigger] can_start_at(*self.land, self.wave@, to, moved as int, pool as int),
        ))]
        for first in 0..self.wave.len() {
            if self.land.distances[self.wave[first].0] == 1
                && self.enter(&mut armies, first, moved, pool, self.wave.len())
            {
                proof! { assert(can_start_at(*self.land, self.wave@, first as int, moved as int, pool as int)); }
                return true;
            }
        }
        false
    }

    /// Enters a tile with `moved` armies, when `left` tiles are left.
    #[cfg_attr(verus_only, verus_spec(can =>
        requires
            old(self).is_right(),
            is_small(old(armies)@, old(self).wave@, pool as int, left as int),
            to < old(armies)@.len(),
            old(armies)@[to as int] == 0,
            0 < left,
            moved + pool + left <= 4000,
        ensures
            final(self).is_right(),
            final(self).land == old(self).land,
            final(self).wave == old(self).wave,
            final(armies)@ == old(armies)@,
            can == can_enter(*old(self).land, old(self).wave@, old(armies)@, to as int, moved as int, pool as int, left as int),
        decreases left, 0int,
    ))]
    fn enter(
        &mut self,
        armies: &mut Vec<usize>,
        to: usize,
        moved: usize,
        pool: usize,
        left: usize,
    ) -> bool {
        // An earlier wave left at least one army on a tile that this one passes.
        let (least, most) = if self.wave[to].1 {
            (0, 0)
        } else {
            (1, 1 + pool)
        };
        proof_decl! { let ghost before = armies@; }
        #[cfg_attr(verus_only, verus_spec(
            invariant
                self.is_right(),
                self.land == old(self).land,
                self.wave == old(self).wave,
                before == old(armies)@,
                armies@ == before,
                is_small(before, self.wave@, pool as int, left as int),
                to < before.len(),
                before[to as int] == 0,
                0 < left,
                moved + pool + left <= 4000,
                least == if self.wave@[to as int].1 { 0int } else { 1 },
                most == if self.wave@[to as int].1 { 0int } else { 1 + pool },
                forall|t: int| least <= t < there && #[trigger] can_take(self.wave@[to as int].1, t, pool as int)
                    ==> !can_go_on(*self.land, self.wave@, before.update(to as int, (moved + t) as usize), pool - spare(t), left - 1),
            decreases most + 1 - there,
        ))]
        for there in least..=most {
            armies[to] = moved + there;
            let is_possible = self.can_go_on(armies, pool - there.saturating_sub(1), left - 1);
            armies[to] = 0;
            proof! { assert(armies@ =~= before); }
            if is_possible {
                proof! { assert(can_take(self.wave@[to as int].1, there as int, pool as int)); }
                return true;
            }
        }
        false
    }

    /// Returns whether the wave can enter its other `left` tiles.
    #[cfg_attr(verus_only, verus_spec(can =>
        requires
            old(self).is_right(),
            is_small(old(armies)@, old(self).wave@, pool as int, left as int),
        ensures
            final(self).is_right(),
            final(self).land == old(self).land,
            final(self).wave == old(self).wave,
            final(armies)@ == old(armies)@,
            can == can_go_on(*old(self).land, old(self).wave@, old(armies)@, pool as int, left as int),
        decreases left, 2int,
    ))]
    fn can_go_on(&mut self, armies: &mut Vec<usize>, pool: usize, left: usize) -> bool {
        if left == 0 {
            return true;
        }
        let mut key = armies.clone();
        key.push(pool);
        key.push(left);
        if self.failed.contains(&key) {
            proof! {
                let same = choose|same: Vec<usize>| #[trigger] self.failed@.contains(same) && key.eq_spec(&same);
                assert(same@ =~= key@);
                assert(key@.take(key@.len() - 2) =~= armies@);
            }
            return false;
        }
        proof_decl! { let ghost before = armies@; }
        proof! { assert(key@.take(key@.len() - 2) =~= before); }
        #[cfg_attr(verus_only, verus_spec(
            invariant
                self.is_right(),
                self.land == old(self).land,
                self.wave == old(self).wave,
                before == old(armies)@,
                armies@ == before,
                is_small(before, self.wave@, pool as int, left as int),
                0 < left,
                forall|f: int, half: bool| 0 <= f < from
                    ==> !#[trigger] leaves_well(*self.land, self.wave@, before, f, half, pool as int, left as int),
        ))]
        for from in 0..armies.len() {
            if self.leave(armies, from, false, pool, left)
                || self.leave(armies, from, true, pool, left)
            {
                return true;
            }
        }
        proof! {
            assert forall|from: int, to: int, half: bool| #[trigger] is_way(*self.land, self.wave@, before, from, to, half)
                implies !can_enter(*self.land, self.wave@, after_leaving(before, from, half), to, amount(before[from] as int, half), pool as int, left as int) by {
                assert(!leaves_well(*self.land, self.wave@, before, from, half, pool as int, left as int));
            }
        }
        self.failed.insert(key);
        false
    }

    /// Moves armies out of a tile in every way.
    #[cfg_attr(verus_only, verus_spec(can =>
        requires
            old(self).is_right(),
            is_small(old(armies)@, old(self).wave@, pool as int, left as int),
            from < old(armies)@.len(),
            0 < left,
        ensures
            final(self).is_right(),
            final(self).land == old(self).land,
            final(self).wave == old(self).wave,
            final(armies)@ == old(armies)@,
            can == leaves_well(*old(self).land, old(self).wave@, old(armies)@, from as int, half, pool as int, left as int),
        decreases left, 1int,
    ))]
    fn leave(
        &mut self,
        armies: &mut Vec<usize>,
        from: usize,
        half: bool,
        pool: usize,
        left: usize,
    ) -> bool {
        let had = armies[from];
        let moved = moved(had, half);
        if moved == 0 {
            return false;
        }
        proof_decl! { let ghost before = armies@; }
        #[cfg_attr(verus_only, verus_spec(
            invariant
                self.is_right(),
                self.land == old(self).land,
                self.wave == old(self).wave,
                before == old(armies)@,
                armies@ == before,
                is_small(before, self.wave@, pool as int, left as int),
                from < before.len(),
                0 < left,
                had == before[from as int],
                moved == amount(had as int, half),
                0 < moved < had,
                forall|t: int| 0 <= t < to && #[trigger] is_way(*self.land, self.wave@, before, from as int, t, half)
                    ==> !can_enter(*self.land, self.wave@, after_leaving(before, from as int, half), t, moved as int, pool as int, left as int),
        ))]
        for to in 0..armies.len() {
            if armies[to] > 0 || !self.is_near(from, to) {
                continue;
            }
            armies[from] = had - moved;
            proof! { assert(armies@ =~= after_leaving(before, from as int, half)); }
            let is_possible = self.enter(armies, to, moved, pool, left);
            armies[from] = had;
            proof! {
                assert(armies@ =~= before);
                assert(is_way(*self.land, self.wave@, before, from as int, to as int, half));
            }
            if is_possible {
                return true;
            }
        }
        false
    }

    #[cfg_attr(verus_only, verus_spec(is_near =>
        requires self.is_right(), from < self.wave@.len(), to < self.wave@.len(),
        ensures is_near == exists|k: int| leads(*self.land, self.wave@[from as int].0 as int, k, self.wave@[to as int].0 as int),
    ))]
    fn is_near(&self, from: usize, to: usize) -> bool {
        proof! { reveal(is_sound); }
        let end = self.wave[to].0;
        let sides = &self.land.sides[self.wave[from].0];
        #[cfg_attr(verus_only, verus_spec(
            invariant
                sides@ == self.land.sides@[self.wave@[from as int].0 as int]@,
                self.wave@[to as int].0 == end,
                forall|k: int| 0 <= k < side ==> (#[trigger] sides@[k]).tile != end,
        ))]
        for side in 0..sides.len() {
            if sides[side].tile == end {
                proof! { assert(leads(*self.land, self.wave@[from as int].0 as int, side as int, end as int)); }
                return true;
            }
        }
        false
    }
}
