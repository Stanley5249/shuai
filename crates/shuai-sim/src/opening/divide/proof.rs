//! Why a plan without a turn to spare is a small game for each wave. Only `just prove`
//! reads this.
//!
//! If the captures and the entered tiles of the last waves fill the round, then every turn
//! enters a new tile ([`every_turn_enters`]). So no army waits, joins another one or walks
//! back, and the general sends all it has except one army. [`goes_on`] shows that the
//! moves of one wave are then a game that [`can_go_on`] describes.

use super::super::bound::{plays::*, proof::*};
use super::super::land::Land;
use super::super::moves::Tree;
use super::super::proof::{Map, *};
use super::Division;
use vstd::{prelude::*, std_specs::hash::*};

verus! {

/// Whether the waves from `first` on leave no turn to spare.
pub(in crate::opening) open spec fn is_full(map: Map, play: Play, first: nat) -> bool {
    let s = state(play, play.len());
    &&& is_play(map, play)
    &&& 0 < first <= play.len()
    &&& 2 * captures(map, s, first as int) + sizes(map, kept(map, s), first as int, play.len() + 1) == play.len()
}

proof fn kept_is_less(map: Map, s: State, first: int, end: nat)
    ensures
        sizes(map, kept(map, s), first, end) <= sizes(map, s.entered, first, end),
        forall|w: int| 0 <= w < end
            ==> #[trigger] sizes_from(map, kept(map, s), first)(w) <= sizes_from(map, s.entered, first)(w),
{
    let (some, all) = (sizes_from(map, kept(map, s), first), sizes_from(map, s.entered, first));
    assert forall|w: int| #![trigger some(w)] #![trigger all(w)] 0 <= w < end implies some(w) <= all(w) by {
        smaller(tiles_of(kept(map, s), w), tiles_of(s.entered, w), map.tiles);
    }
    smaller(some, all, end);
}

proof fn later_turns_enter_little(map: Map, play: Play, turn: nat, first: nat)
    requires
        is_play(map, play),
        0 < first,
        turn <= play.len(),
    ensures
        sizes(map, state(play, play.len()).entered, first as int, play.len() + 1)
            <= sizes(map, state(play, turn).entered, first as int, play.len() + 1) + play.len() - turn,
    decreases play.len() - turn,
{
    if turn < play.len() {
        a_turn_is_legal(map, play, turn);
        one_entry(map, state(play, turn), play[turn as int], turn, first, play.len() + 1);
        later_turns_enter_little(map, play, turn + 1, first);
    }
}

/// Every turn from the departure of the first wave on enters a new tile.
proof fn every_turn_enters(map: Map, play: Play, first: nat, turn: nat)
    requires
        is_full(map, play, first),
        first <= turn + 1 <= play.len(),
    ensures
        is_entry(state(play, turn), play[turn as int], turn, first as int),
{
    let round = play.len();
    captures_take_time(map, play, round, first);
    kept_is_less(map, state(play, round), first as int, round + 1);
    entries_take_time(map, play, turn, first, round + 1);
    a_turn_is_legal(map, play, turn);
    one_entry(map, state(play, turn), play[turn as int], turn, first, round + 1);
    later_turns_enter_little(map, play, turn + 1, first);
}

/// Every wave from the first one on captures something.
proof fn every_wave_captures(map: Map, play: Play, first: nat, wave: int, x: int)
    requires
        is_full(map, play, first),
        first <= wave <= play.len(),
        (state(play, play.len()).entered)(x, wave),
    ensures
        catch(map, state(play, play.len()), wave) > 0,
{
    let round = play.len();
    let s = state(play, round);
    invariants(map, play, round);
    captures_take_time(map, play, round, first);
    entries_take_time(map, play, round, first, round + 1);
    kept_is_less(map, s, first as int, round + 1);
    if catch(map, s, wave) <= 0 {
        let (some, all) = (sizes_from(map, kept(map, s), first as int), sizes_from(map, s.entered, first as int));
        let most = |w: int| if w == wave { 0 } else { all(w) };
        let zero = |x: int| 0int;
        nothing(tiles_of(kept(map, s), wave), map.tiles);
        smaller(some, most, round + 1);
        change(all, most, round + 1, wave);
        nothing(zero, map.tiles);
        let here = |y: int| if y == x { 1int } else { 0 };
        change(zero, here, map.tiles, x);
        smaller(here, tiles_of(s.entered, wave), map.tiles);
    }
}

/// What waves entered and captured stays so.
pub(in crate::opening) proof fn what_stays(map: Map, play: Play, turn: nat)
    requires
        is_play(map, play),
        turn <= play.len(),
    ensures
        forall|x: int, w: int| #[trigger] (state(play, turn).entered)(x, w) ==> (state(play, play.len()).entered)(x, w),
        forall|x: int| 0 <= x < map.tiles && #[trigger] (state(play, turn).captor)(x) != 0
            ==> (state(play, play.len()).captor)(x) == (state(play, turn).captor)(x),
    decreases play.len() - turn,
{
    if turn < play.len() {
        a_turn_is_legal(map, play, turn);
        what_stays(map, play, turn + 1);
        let (s, after) = (state(play, turn), state(play, turn + 1));
        assert forall|x: int, w: int| #[trigger] (s.entered)(x, w) implies (state(play, play.len()).entered)(x, w) by {
            assert((after.entered)(x, w));
        }
        assert forall|x: int| 0 <= x < map.tiles && #[trigger] (s.captor)(x) != 0
            implies (state(play, play.len()).captor)(x) == (s.captor)(x) by {
            assert((after.captor)(x) == (s.captor)(x));
        }
    }
}

/// A wave left the general on the turn that it is named after.
proof fn a_wave_left(map: Map, play: Play, turn: nat, wave: int, x: int)
    requires
        is_play(map, play),
        turn <= play.len(),
        (state(play, turn).entered)(x, wave),
    ensures
        0 < wave <= turn,
        play[wave - 1].is_some(),
        play[wave - 1].unwrap().start == 0,
    decreases turn,
{
    if turn > 0 {
        let before = (turn - 1) as nat;
        a_turn_is_legal(map, play, before);
        let s = state(play, before);
        if (s.entered)(x, wave) {
            a_wave_left(map, play, before, wave, x);
        } else {
            let m = play[before as int].unwrap();
            if m.start != 0 {
                assert(is_consistent(s, m.start, before));
                a_wave_left(map, play, before, wave, m.start);
            }
        }
    }
}

// The pool.

pub(in crate::opening) open spec fn outside(map: Map, s: State) -> int {
    total(|x: int| if x == 0 { 0 } else { (s.armies)(x) as int }, map.tiles)
}

/// The armies outside the general after some turns that no tile so far needs.
pub(in crate::opening) open spec fn pool(map: Map, play: Play, turn: nat) -> int {
    outside(map, state(play, turn)) - captures(map, state(play, play.len()), turn as int)
}

proof fn all_is_brought(map: Map, play: Play, turn: nat)
    requires
        is_play(map, play),
        turn <= play.len(),
    ensures
        outside(map, state(play, turn)) == brought(map, state(play, turn), turn as int),
{
    let s = state(play, turn);
    invariants(map, play, turn);
    let armies = |x: int| if x == 0 { 0 } else { (s.armies)(x) as int };
    assert forall|x: int| #![trigger armies(x)] #![trigger share(s, turn as int)(x)] 0 <= x < map.tiles
        implies armies(x) == share(s, turn as int)(x) by {
        assert(x > 0 ==> is_consistent(s, x, turn));
    }
    same(armies, share(s, turn as int), map.tiles);
}

/// Waves always keep what their captures need.
proof fn enough_is_left(map: Map, play: Play, turn: nat, last: nat)
    requires
        is_play(map, play),
        last <= turn <= play.len(),
    ensures
        brought(map, state(play, turn), last as int) >= captures(map, state(play, play.len()), last as int),
    decreases play.len() - turn,
{
    let s = state(play, turn);
    invariants(map, play, turn);
    if turn < play.len() {
        enough_is_left(map, play, turn + 1, last);
        nothing_more_comes(map, play, turn, last);
        a_turn_is_legal(map, play, turn);
        if let Some(m) = play[turn as int] {
            assert(m.end != 0 ==> is_consistent(s, m.end, turn));
        }
    } else {
        assert forall|x: int| #![trigger captured(s, last as int)(x)] #![trigger share(s, last as int)(x)] 0 <= x < map.tiles
            implies captured(s, last as int)(x) <= share(s, last as int)(x) by {
            assert(x > 0 ==> is_consistent(s, x, turn));
        }
        smaller(captured(s, last as int), share(s, last as int), map.tiles);
    }
}

pub(in crate::opening) proof fn the_pool_is_small(map: Map, play: Play, turn: nat)
    requires
        is_play(map, play),
        turn <= play.len(),
    ensures
        ({
            let s = state(play, play.len());
            &&& 0 <= pool(map, play, turn)
            &&& turn > 0 ==> 2 * pool(map, play, turn)
                <= play.len() - 2 * captures(map, s, turn as int) - sizes(map, kept(map, s), turn as int, play.len() + 1)
            &&& captures(map, s, turn as int) == 0 ==> pool(map, play, turn) == 0
        }),
{
    let round = play.len();
    let (now, s) = (state(play, turn), state(play, round));
    all_is_brought(map, play, turn);
    enough_is_left(map, play, turn, turn);
    if turn > 0 {
        captures_take_time(map, play, turn, turn);
        entries_take_time(map, play, round, turn, round + 1);
        kept_is_less(map, s, turn as int, round + 1);
    }
    if captures(map, s, turn as int) == 0 {
        invariants(map, play, turn);
        what_stays(map, play, turn);
        let zero = |x: int| 0int;
        nothing(zero, map.tiles);
        assert forall|x: int| 0 <= x < map.tiles implies #[trigger] share(now, turn as int)(x) == 0 by {
            if share(now, turn as int)(x) != 0 {
                assert(is_consistent(now, x, turn));
                let here = |y: int| if y == x { 1int } else { 0 };
                change(zero, here, map.tiles, x);
                smaller(here, captured(s, turn as int), map.tiles);
            }
        }
        nothing(share(now, turn as int), map.tiles);
    }
}

/// Only a wave that captures something changes the pool.
pub(in crate::opening) proof fn the_pool_stays(map: Map, play: Play, first: nat, turn: nat)
    requires
        is_full(map, play, first),
        first <= turn < play.len(),
        catch(map, state(play, play.len()), turn as int + 1) == 0,
    ensures
        pool(map, play, turn + 1) == pool(map, play, turn),
{
    every_turn_enters(map, play, first, turn);
    a_turn_is_legal(map, play, turn);
    one_wave(map, play, turn + 1);
    what_stays(map, play, turn + 1);
    let (s, after) = (state(play, turn), state(play, turn + 1));
    let m = play[turn as int].unwrap();
    if m.start == 0 {
        assert((after.entered)(m.end, turn as int + 1));
        every_wave_captures(map, play, first, turn as int + 1, m.end);
    }
    a_move_shifts_armies(map, s, m, turn);
}

proof fn a_move_shifts_armies(map: Map, s: State, m: Move, turn: nat)
    requires
        is_legal(map, s, m),
        m.end != 0,
    ensures
        outside(map, next(s, Some(m), turn)) == outside(map, s) + if m.start == 0 { m.armies as int } else { 0 },
{
    let after = next(s, Some(m), turn);
    let old = |x: int| if x == 0 { 0 } else { (s.armies)(x) as int };
    let new = |x: int| if x == 0 { 0 } else { (after.armies)(x) as int };
    let left = |x: int| if x == m.start { new(x) } else { old(x) };
    change(old, left, map.tiles, m.start);
    change(left, new, map.tiles, m.end);
}

// The game of one wave.

/// The tiles that a wave enters, and whether it captures each.
pub(in crate::opening) open spec fn describes(map: Map, s: State, wave: int, tree: Seq<(usize, bool)>) -> bool {
    &&& tree.len() == size(map, s.entered, wave)
    &&& forall|i: int| 0 <= i < tree.len() ==> (s.entered)((#[trigger] tree[i]).0 as int, wave)
        && (tree[i].1 <==> (s.captor)(tree[i].0 as int) == wave)
    &&& forall|i: int, k: int| 0 <= i < k < tree.len() ==> (#[trigger] tree[i]).0 != (#[trigger] tree[k]).0
    &&& forall|x: int| #[trigger] (s.entered)(x, wave) ==> exists|i: int| 0 <= i < tree.len() && (#[trigger] tree[i]).0 == x
}

/// How many armies move out of a tile.
pub(in crate::opening) open spec fn amount(army: int, half: bool) -> int {
    if half { army / 2 } else if army > 0 { army - 1 } else { 0 }
}

/// Whether a wave with some armies on its tiles can enter the `left` others.
pub(in crate::opening) open spec fn can_go_on(land: Land, tree: Seq<(usize, bool)>, armies: Seq<usize>, pool: int, left: int) -> bool
    decreases left, 1int,
{
    left <= 0 || exists|from: int, to: int, half: bool| #[trigger] is_way(land, tree, armies, from, to, half) && can_enter(
        land, tree, after_leaving(armies, from, half), to, amount(armies[from] as int, half), pool, left)
}

pub(in crate::opening) open spec fn is_way(land: Land, tree: Seq<(usize, bool)>, armies: Seq<usize>, from: int, to: int, half: bool) -> bool {
    &&& 0 <= from < tree.len() && 0 <= to < tree.len()
    &&& armies[to] == 0 && amount(armies[from] as int, half) > 0
    &&& exists|k: int| leads(land, tree[from].0 as int, k, tree[to].0 as int)
}

pub(in crate::opening) open spec fn after_leaving(armies: Seq<usize>, from: int, half: bool) -> Seq<usize> {
    armies.update(from, (armies[from] - amount(armies[from] as int, half)) as usize)
}

/// An army on a passed tile takes over what an earlier wave left there: one army, and
/// some of the pool.
pub(in crate::opening) open spec fn can_enter(
    land: Land, tree: Seq<(usize, bool)>, armies: Seq<usize>, to: int, moved: int, pool: int, left: int,
) -> bool
    decreases left, 0int,
{
    left > 0 && exists|there: int| #[trigger] can_take(tree[to].1, there, pool) && can_go_on(
        land, tree, armies.update(to, (moved + there) as usize), pool - spare(there), left - 1)
}

pub(in crate::opening) open spec fn can_take(captures: bool, there: int, pool: int) -> bool {
    if captures { there == 0 } else { 1 <= there <= 1 + pool }
}

pub(in crate::opening) open spec fn spare(there: int) -> int {
    if there > 0 { there - 1 } else { 0 }
}

/// Whether the armies of a wave are where the game has them. It keeps those that a later
/// wave took over, because they cannot move anymore.
pub(in crate::opening) open spec fn fits(s: State, wave: int, tree: Seq<(usize, bool)>, armies: Seq<usize>) -> bool {
    &&& armies.len() == tree.len()
    &&& forall|i: int| 0 <= i < tree.len() ==> ((#[trigger] armies[i]) > 0 <==> (s.entered)(tree[i].0 as int, wave))
    &&& forall|i: int| 0 <= i < tree.len() && (#[trigger] armies[i]) > 0 && (s.wave)(tree[i].0 as int) == wave
        ==> armies[i] == (s.armies)(tree[i].0 as int)
}

proof fn one_size(map: Map, s: State, m: Move, turn: nat, wave: int)
    requires
        holds(map, s, turn),
        is_legal(map, s, m),
        is_entry(s, Some(m), turn, 1),
    ensures
        size(map, next(s, Some(m), turn).entered, wave)
            == size(map, s.entered, wave) + if mover(s, m, turn) == wave { 1int } else { 0 },
{
    let after = next(s, Some(m), turn);
    if mover(s, m, turn) == wave {
        change(tiles_of(s.entered, wave), tiles_of(after.entered, wave), map.tiles, m.end);
    } else {
        same(tiles_of(s.entered, wave), tiles_of(after.entered, wave), map.tiles);
    }
}

proof fn armies_are_few(map: Map, play: Play, turn: nat, x: int)
    requires
        is_play(map, play),
        turn <= play.len(),
        0 <= x < map.tiles,
    ensures
        (state(play, turn).armies)(x) <= 1 + turn / 2,
{
    let s = state(play, turn);
    invariants(map, play, turn);
    let zero = |y: int| 0int;
    let here = |y: int| if y == x { (s.armies)(y) as int } else { 0 };
    nothing(zero, map.tiles);
    change(zero, here, map.tiles, x);
    smaller(here, owned(s), map.tiles);
}

/// What a wave needs to know about a play without a turn to spare.
pub(in crate::opening) open spec fn is_one_wave(land: Land, play: Play, first: nat, wave: nat, tree: Seq<(usize, bool)>) -> bool {
    &&& is_sound(land)
    &&& is_full(map_of(land), play, first)
    &&& is_real(play)
    &&& play.len() <= 50
    &&& first <= wave <= play.len()
    &&& describes(map_of(land), state(play, play.len()), wave as int, tree)
}

/// The pool that a wave can still pick up from earlier ones.
spec fn is_enough(land: Land, play: Play, wave: nat, turn: nat, pool: int) -> bool {
    pool >= brought(map_of(land), state(play, turn), wave - 1) - captures(map_of(land), state(play, play.len()), wave - 1)
}

/// The moves that a wave makes in a play solve its game.
proof fn goes_on(
    land: Land, play: Play, first: nat, wave: nat, tree: Seq<(usize, bool)>, turn: nat, armies: Seq<usize>, pool: int, left: int,
)
    requires
        is_one_wave(land, play, first, wave, tree),
        wave <= turn <= play.len(),
        fits(state(play, turn), wave as int, tree, armies),
        left == tree.len() - size(map_of(land), state(play, turn).entered, wave as int),
        is_enough(land, play, wave, turn, pool),
    ensures
        can_go_on(land, tree, armies, pool, left),
    decreases play.len() - turn,
{
    if left > 0 {
        let map = map_of(land);
        let (s, after) = (state(play, turn), state(play, turn + 1));
        every_turn_enters(map, play, first, turn);
        a_turn_is_legal(map, play, turn);
        let m = play[turn as int].unwrap();
        one_size(map, s, m, turn, wave as int);
        nothing_more_comes(map, play, turn, (wave - 1) as nat);
        assert(is_consistent(s, m.end, turn));
        assert(m.start != 0 ==> is_consistent(s, m.start, turn));
        if mover(s, m, turn) == wave {
            what_stays(map, play, turn);
            let from = choose|i: int| 0 <= i < tree.len() && (#[trigger] tree[i]).0 == m.start;
            assert((s.entered)(m.start, wave as int));
            assert(armies[from] == (s.armies)(m.start));
            let half = m.armies == (s.armies)(m.start) / 2;
            assert(m.armies == amount(armies[from] as int, half));
            let less = after_leaving(armies, from, half);
            let to = arrives(land, play, first, wave, tree, turn, less, pool, left);
            assert(is_way(land, tree, armies, from, to, half));
        } else {
            assert forall|i: int| 0 <= i < tree.len() implies ((#[trigger] armies[i]) > 0 <==> (after.entered)(tree[i].0 as int, wave as int)) by {}
            goes_on(land, play, first, wave, tree, turn + 1, armies, pool, left);
        }
    }
}

/// Enters the tile that the wave moves to on a turn.
proof fn arrives(
    land: Land, play: Play, first: nat, wave: nat, tree: Seq<(usize, bool)>, turn: nat, armies: Seq<usize>, pool: int, left: int,
) -> (to: int)
    requires
        is_one_wave(land, play, first, wave, tree),
        wave <= turn + 1 <= play.len(),
        is_entry(state(play, turn), play[turn as int], turn, first as int),
        mover(state(play, turn), play[turn as int].unwrap(), turn) == wave,
        armies.len() == tree.len(),
        forall|i: int| 0 <= i < tree.len()
            ==> ((#[trigger] armies[i]) > 0 <==> (state(play, turn).entered)(tree[i].0 as int, wave as int)),
        forall|i: int| 0 <= i < tree.len() && (#[trigger] armies[i]) > 0 && (state(play, turn).wave)(tree[i].0 as int) == wave
            ==> armies[i] == (state(play, turn + 1).armies)(tree[i].0 as int),
        left == tree.len() - size(map_of(land), state(play, turn).entered, wave as int),
        is_enough(land, play, wave, turn, pool),
        wave - 1 <= turn,
    ensures
        0 <= to < tree.len(),
        armies[to] == 0,
        tree[to].0 == play[turn as int].unwrap().end,
        exists|k: int| leads(land, play[turn as int].unwrap().start, k, tree[to].0 as int),
        can_enter(land, tree, armies, to, play[turn as int].unwrap().armies as int, pool, left),
    decreases play.len() - turn, 1int,
{
    let map = map_of(land);
    let (s, after) = (state(play, turn), state(play, turn + 1));
    a_turn_is_legal(map, play, turn);
    let m = play[turn as int].unwrap();
    let w = wave as int;
    one_size(map, s, m, turn, w);
    nothing_more_comes(map, play, turn, (wave - 1) as nat);
    enough_is_left(map, play, turn + 1, (wave - 1) as nat);
    what_stays(map, play, turn);
    what_stays(map, play, turn + 1);
    assert(is_consistent(s, m.end, turn));
    assert((after.entered)(m.end, w));
    let to = choose|i: int| 0 <= i < tree.len() && (#[trigger] tree[i]).0 == m.end;
    let there = (s.armies)(m.end) as int;
    armies_are_few(map, play, turn + 1, m.end);
    assert((after.armies)(m.end) == m.armies + there);
    if there == 0 {
        assert((after.captor)(m.end) == w);
    } else {
        assert((s.captor)(m.end) != w);
        assert(takes_over(s, m, turn, w - 1));
    }
    assert(can_take(tree[to].1, there, pool));
    let more = armies.update(to, (m.armies + there) as usize);
    smaller(tiles_of(after.entered, w), tiles_of(state(play, play.len()).entered, w), map.tiles);
    assert forall|i: int| 0 <= i < tree.len() implies ((#[trigger] more[i]) > 0 <==> (after.entered)(tree[i].0 as int, w)) by {
        if i != to {
            assert(tree[i].0 != tree[to].0);
            assert(more[i] == armies[i]);
        }
    }
    assert forall|i: int| 0 <= i < tree.len() && (#[trigger] more[i]) > 0 && (after.wave)(tree[i].0 as int) == w
        implies more[i] == (after.armies)(tree[i].0 as int) by {
        if i != to {
            assert(tree[i].0 != tree[to].0);
            assert(more[i] == armies[i]);
        }
    }
    goes_on(land, play, first, wave, tree, turn + 1, more, pool - spare(there), left - 1);
    to
}

/// A wave leaves with what its captures and the pool after it need.
pub(in crate::opening) proof fn leaves(land: Land, play: Play, first: nat, wave: nat, tree: Seq<(usize, bool)>) -> (to: int)
    requires
        is_one_wave(land, play, first, wave, tree),
        catch(map_of(land), state(play, play.len()), wave as int) > 0,
    ensures
        ({
            let map = map_of(land);
            let before = pool(map, play, (wave - 1) as nat);
            let moved = catch(map, state(play, play.len()), wave as int) + pool(map, play, wave) - before;
            &&& moved > 0
            &&& 0 <= to < tree.len()
            &&& land.distances@[tree[to].0 as int] == 1
            &&& can_enter(land, tree, Seq::new(tree.len(), |i: int| 0usize), to, moved, before, tree.len() as int)
        }),
{
    let map = map_of(land);
    let turn = (wave - 1) as nat;
    let (s, end) = (state(play, turn), state(play, play.len()));
    let w = wave as int;
    let x = choose|x: int| 0 <= x < map.tiles && #[trigger] (end.captor)(x) == w;
    if !(exists|x: int| 0 <= x < map.tiles && #[trigger] (end.captor)(x) == w) {
        nothing(caught(end, w), map.tiles);
    }
    invariants(map, play, play.len());
    assert(is_consistent(end, x, play.len()));
    a_wave_left(map, play, play.len(), w, x);
    every_turn_enters(map, play, first, turn);
    a_turn_is_legal(map, play, turn);
    let m = play[turn as int].unwrap();
    a_move_shifts_armies(map, s, m, turn);
    one_wave(map, play, wave);
    all_is_brought(map, play, turn);
    nothing(tiles_of(s.entered, w), map.tiles);
    let none = Seq::new(tree.len(), |i: int| 0usize);
    let to = arrives(land, play, first, wave, tree, turn, none, pool(map, play, turn), tree.len() as int);
    reveal(is_sound);
    let k = choose|k: int| leads(land, 0, k, tree[to].0 as int);
    assert(is_side(land, 0, land.sides@[0]@[k]));
    to
}

// The waves one after the other.

/// How many tiles of a wave are captures.
pub(in crate::opening) open spec fn flags(tree: Seq<(usize, bool)>) -> int
    decreases tree.len(),
{
    if tree.len() == 0 { 0 } else { flags(tree.drop_last()) + if tree.last().1 { 1int } else { 0 } }
}

/// Whether a tree has what a play's wave does, with `later` waves after it that capture
/// something.
pub(in crate::opening) open spec fn is_wave(land: Land, play: Play, wave: int, tree: Seq<(usize, bool)>, later: int) -> bool {
    let (map, s, round) = (map_of(land), state(play, play.len()), play.len());
    &&& 0 < wave <= round
    &&& catch(map, s, wave) > 0
    &&& total(later_waves(map, s, wave), round + 1) == later
    &&& describes(map, s, wave, tree)
    &&& flags(tree) == catch(map, s, wave)
}

/// Whether a play ends with some waves, from the last one.
pub(in crate::opening) open spec fn are_last(land: Land, play: Play, waves: Seq<Tree>, names: Seq<int>) -> bool {
    &&& names.len() == waves.len()
    &&& forall|i: int| 0 <= i < names.len() ==> is_wave(land, play, #[trigger] names[i], waves[i]@, i)
}

pub(in crate::opening) open spec fn is_end(land: Land, play: Play, waves: Seq<Tree>, names: Seq<int>, before: int, entered: int) -> bool {
    let (map, s, round) = (map_of(land), state(play, play.len()), play.len());
    &&& is_play(map, play)
    &&& is_real(play)
    &&& are_last(land, play, waves, names)
    &&& captures(map, s, names.last() - 1) == before
    &&& sizes(map, kept(map, s), names.last(), round + 1) == entered
}

/// What the loop over the waves knows when `index` of them are left.
pub(in crate::opening) open spec fn is_at(
    land: Land, play: Play, names: Seq<int>, index: int, pools: Seq<bool>, until: int, left: int,
) -> bool {
    index > 0 ==> {
        let (map, s, round) = (map_of(land), state(play, play.len()), play.len());
        let wave = names[index - 1];
        let pool = pool(map, play, (wave - 1) as nat);
        &&& captures(map, s, wave - 1) == until
        &&& sizes(map, kept(map, s), wave, round + 1) == left
        &&& 0 <= pool < pools.len()
        &&& pools[pool]
    }
}

proof fn later_waves_count_down(map: Map, s: State, end: nat, a: int, b: int)
    requires
        a <= b < end,
        0 <= a,
    ensures
        total(later_waves(map, s, b), end) <= total(later_waves(map, s, a), end),
        a < b && catch(map, s, b) > 0 ==> total(later_waves(map, s, b), end) < total(later_waves(map, s, a), end),
{
    let (few, many) = (later_waves(map, s, b), later_waves(map, s, a));
    smaller(few, many, end);
    if a < b && catch(map, s, b) > 0 {
        let less = |w: int| if w == b { 0 } else { many(w) };
        smaller(few, less, end);
        change(many, less, end, b);
    }
}

/// Between two waves that capture something, nothing changes the counts.
pub(in crate::opening) proof fn nothing_between(map: Map, play: Play, a: nat, b: nat)
    requires
        is_play(map, play),
        a <= b <= play.len(),
        ({
            let (s, end) = (state(play, play.len()), play.len() + 1);
            total(later_waves(map, s, a as int), end) == total(later_waves(map, s, b as int), end)
        }),
    ensures
        ({
            let (s, round) = (state(play, play.len()), play.len());
            &&& captures(map, s, a as int) == captures(map, s, b as int)
            &&& passes(map, s, a as int, round) == passes(map, s, b as int, round)
            &&& sizes(map, kept(map, s), a as int + 1, round + 1) == sizes(map, kept(map, s), b as int + 1, round + 1)
            &&& forall|w: int| a < w <= b ==> #[trigger] catch(map, s, w) == 0
        }),
    decreases b - a,
{
    if a < b {
        let (s, round) = (state(play, play.len()), play.len());
        later_waves_count_down(map, s, round + 1, a as int, b - 1);
        later_waves_count_down(map, s, round + 1, b - 1, b as int);
        one_wave(map, play, b);
        nothing_between(map, play, a, (b - 1) as nat);
    }
}

proof fn the_pool_stays_between(map: Map, play: Play, first: nat, a: nat, b: nat)
    requires
        is_full(map, play, first),
        first <= a <= b <= play.len(),
        forall|w: int| a < w <= b ==> #[trigger] catch(map, state(play, play.len()), w) == 0,
    ensures
        pool(map, play, a) == pool(map, play, b),
    decreases b - a,
{
    if a < b {
        the_pool_stays(map, play, first, (b - 1) as nat);
        the_pool_stays_between(map, play, first, a, (b - 1) as nat);
    }
}

pub(in crate::opening) open spec fn are_tiles(land: Land, tree: Seq<(usize, bool)>) -> bool {
    tree.len() <= 1000 && forall|i: int| 0 <= i < tree.len() ==> (#[trigger] tree[i]).0 < land.sides@.len()
}

proof fn the_plan_is_full(land: Land, play: Play, waves: Seq<Tree>, names: Seq<int>, before: int, entered: int)
    requires
        waves.len() > 0,
        is_end(land, play, waves, names, before, entered),
        play.len() == 2 * (before + flags(waves.last()@)) + entered,
    ensures
        is_full(map_of(land), play, names.last() as nat),
{
    assert(is_wave(land, play, names[names.len() - 1], waves.last()@, waves.len() - 1));
    one_wave(map_of(land), play, names.last() as nat);
}

/// The first of the waves leaves no pool behind, so it can take a part of one at most.
pub(super) proof fn the_first_wave(
    land: Land, play: Play, waves: Seq<Tree>, names: Seq<int>, before: int, entered: int, pools: Seq<bool>,
)
    requires
        is_sound(land),
        waves.len() > 0,
        play.len() <= 50,
        is_end(land, play, waves, names, before, entered),
        play.len() == 2 * (before + flags(waves.last()@)) + entered,
        pools.len() == flags(waves.last()@) + 1,
        pools[0],
        forall|p: int| 0 < p < pools.len() ==> #[trigger] pools[p] == (before > 0),
    ensures
        is_at(land, play, names, waves.len() as int, pools, before, entered),
{
    let map = map_of(land);
    let first = names.last() as nat;
    the_plan_is_full(land, play, waves, names, before, entered);
    assert(is_wave(land, play, names[names.len() - 1], waves.last()@, waves.len() - 1));
    one_wave(map, play, first);
    the_pool_is_small(map, play, first);
    the_pool_is_small(map, play, (first - 1) as nat);
    leaves(land, play, first, first, waves.last()@);
    captures_are_positive(map, state(play, play.len()), first - 1);
}

proof fn captures_are_positive(map: Map, s: State, last: int)
    ensures captures(map, s, last) >= 0,
{
    let zero = |x: int| 0int;
    nothing(zero, map.tiles);
    smaller(zero, captured(s, last), map.tiles);
}

/// The loop finds the pool that each wave leaves.
pub(super) proof fn one_step(
    land: Land, play: Play, waves: Seq<Tree>, names: Seq<int>, before: int, entered: int,
    index: int, pools: Seq<bool>, until: int, left: int,
) -> (after: int)
    requires
        is_sound(land),
        play.len() <= 50,
        is_end(land, play, waves, names, before, entered),
        play.len() == 2 * (before + flags(waves.last()@)) + entered,
        0 <= index < waves.len(),
        is_at(land, play, names, index + 1, pools, until, left),
    ensures
        ({
            let tree = waves[index]@;
            &&& tree.len() <= left
            &&& 0 <= after
            &&& 2 * (until + flags(tree) + after) <= play.len() - left
            &&& is_pool(land, tree, pools, flags(tree), after)
            &&& forall|next: Seq<bool>| next.len() > after && next[after]
                ==> #[trigger] is_at(land, play, names, index, next, until + flags(tree), left - tree.len())
        }),
{
    let map = map_of(land);
    let (s, round) = (state(play, play.len()), play.len());
    let (first, tree) = (names.last() as nat, waves[index]@);
    the_plan_is_full(land, play, waves, names, before, entered);
    let wave = names[index] as nat;
    assert(is_wave(land, play, names[index], tree, index));
    assert(is_wave(land, play, names[names.len() - 1], waves.last()@, waves.len() - 1));
    if names[index] < names.last() {
        later_waves_count_down(map, s, round + 1, names[index], names.last());
    }
    one_wave(map, play, wave);
    passes_are_positive(map, play, wave);
    captures_grow(map, play, wave);
    the_pool_is_small(map, play, wave);
    the_pool_is_small(map, play, (wave - 1) as nat);
    let to = leaves(land, play, first, wave, tree);
    let after = pool(map, play, wave);
    let there = pool(map, play, (wave - 1) as nat);
    assert(can_start_at(land, tree, to, flags(tree) + after - there, there));
    assert(is_start(land, tree, pools, flags(tree) + after, there));
    if index > 0 {
        let next = names[index - 1];
        assert(is_wave(land, play, names[index - 1], waves[index - 1]@, index - 1));
        if next <= wave {
            later_waves_count_down(map, s, round + 1, next, wave as int);
        }
        one_wave(map, play, next as nat);
        nothing_between(map, play, wave, (next - 1) as nat);
        the_pool_stays_between(map, play, first, wave, (next - 1) as nat);
        assert(sizes(map, kept(map, s), next, round + 1) == left - tree.len());
        assert(captures(map, s, next - 1) == until + flags(tree));
    }
    assert(sizes(map, kept(map, s), wave as int, round + 1) == left);
    assert(tree.len() == size(map, kept(map, s), wave as int));
    assert(tree.len() <= left);
    assert(2 * (until + flags(tree) + after) <= round - left);
    after
}

proof fn captures_grow(map: Map, play: Play, wave: nat)
    requires wave <= play.len(),
    ensures captures(map, state(play, play.len()), wave as int) <= captures(map, state(play, play.len()), play.len() as int),
{
    let s = state(play, play.len());
    smaller(captured(s, wave as int), captured(s, play.len() as int), map.tiles);
}

// What the code computes.

pub(super) open spec fn nothing_yet(tree: Seq<(usize, bool)>) -> Seq<usize> {
    Seq::new(tree.len(), |i: int| 0usize)
}

pub(super) open spec fn can_start_at(land: Land, tree: Seq<(usize, bool)>, to: int, moved: int, pool: int) -> bool {
    &&& 0 <= to < tree.len()
    &&& land.distances@[tree[to].0 as int] == 1
    &&& can_enter(land, tree, nothing_yet(tree), to, moved, pool, tree.len() as int)
}

pub(super) open spec fn can_start(land: Land, tree: Seq<(usize, bool)>, moved: int, pool: int) -> bool {
    exists|to: int| #[trigger] can_start_at(land, tree, to, moved, pool)
}

pub(super) open spec fn is_start(land: Land, tree: Seq<(usize, bool)>, pools: Seq<bool>, armies: int, pool: int) -> bool {
    0 <= pool < pools.len() && pool < armies && pools[pool] && can_start(land, tree, armies - pool, pool)
}

pub(super) open spec fn is_made_up(land: Land, tree: Seq<(usize, bool)>, pools: Seq<bool>, armies: int) -> bool {
    exists|pool: int| #[trigger] is_start(land, tree, pools, armies, pool)
}

/// Whether a wave can leave a pool behind that has some armies.
pub(super) open spec fn is_pool(land: Land, tree: Seq<(usize, bool)>, pools: Seq<bool>, captures: int, after: int) -> bool {
    is_made_up(land, tree, pools, captures + after)
}

pub(super) open spec fn leaves_well(
    land: Land, tree: Seq<(usize, bool)>, armies: Seq<usize>, from: int, half: bool, pool: int, left: int,
) -> bool {
    exists|to: int| #[trigger] is_way(land, tree, armies, from, to, half) && can_enter(
        land, tree, after_leaving(armies, from, half), to, amount(armies[from] as int, half), pool, left)
}

/// Whether nothing can get too large for a `usize`.
pub(super) open spec fn is_small(armies: Seq<usize>, tree: Seq<(usize, bool)>, pool: int, left: int) -> bool {
    &&& armies.len() == tree.len()
    &&& pool + left <= 4000
    &&& forall|i: int| 0 <= i < armies.len() ==> #[trigger] armies[i] + pool + left <= 4000
}

impl Division<'_> {
    pub(super) open spec fn is_right(self) -> bool {
        &&& is_sound(*self.land)
        &&& are_tiles(*self.land, self.wave@)
        &&& hash_set_inv(&self.failed)
        &&& forall|key: Vec<usize>| #[trigger] self.failed@.contains(key) ==> is_failure(*self.land, self.wave@, key@)
    }
}

pub(super) open spec fn is_failure(land: Land, tree: Seq<(usize, bool)>, key: Seq<usize>) -> bool {
    let end = key.len() - 2;
    end >= 0 && !can_go_on(land, tree, key.take(end), key[end] as int, key[end + 1] as int)
}

} // verus!
