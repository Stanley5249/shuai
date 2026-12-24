//! Why no play is worth more than the bound. Only `just prove` reads this.
//!
//! [`spread`] turns the tiles that a wave still enters into trees, one move at a time. By
//! [`forest_fits`], the tables are at least as good as any tree. [`climb`] then adds up the
//! waves of a play.

use super::super::proof::{Map, *};
use super::proof::*;
use super::*;

verus! {

/// The map of a land, where every tile also leads back to the general.
pub(in crate::opening) open spec fn map_of(land: Land) -> Map {
    Map { tiles: land.sides@.len(), near: |a: int, b: int| b == 0 || exists|k: int| leads(land, a, k, b) }
}

pub(in crate::opening) open spec fn leads(land: Land, from: int, k: int, to: int) -> bool {
    0 <= k < land.sides@[from]@.len() && land.sides@[from]@[k].tile == to
}

/// Whether a play captures what the target asks for.
pub(in crate::opening) open spec fn is_goal(land: Land, target: Target, play: Play) -> bool {
    &&& is_play(map_of(land), play)
    &&& play.len() == target.round
    &&& captures(map_of(land), state(play, play.len()), target.round as int) == target.captures
}

pub(in crate::opening) open spec fn stage_of(map: Map, s: State, wave: int, round: nat) -> int {
    let later = total(later_waves(map, s, wave), round + 1);
    if later < STAGES - 1 { later } else { STAGES - 1 }
}

/// Marks waves after one that capture something.
pub(in crate::opening) open spec fn later_waves(map: Map, s: State, wave: int) -> spec_fn(int) -> int {
    |w: int| if w > wave && catch(map, s, w) > 0 { 1int } else { 0 }
}

/// How many tiles a wave captures.
pub(in crate::opening) open spec fn catch(map: Map, s: State, wave: int) -> int {
    total(caught(s, wave), map.tiles)
}

pub(in crate::opening) open spec fn caught(s: State, wave: int) -> spec_fn(int) -> int {
    |x: int| if (s.captor)(x) == wave { 1int } else { 0 }
}

// Trees.

/// What a wave enters beyond a tile, by its ways from one on.
pub(in crate::opening) enum Forest {
    Nil,
    Cons { there: bool, sub: Box<Forest>, rest: Box<Forest> },
}

pub(in crate::opening) open spec fn parts(f: Forest) -> (bool, Box<Forest>, Box<Forest>) {
    match f {
        Forest::Nil => (false, Box::new(Forest::Nil), Box::new(Forest::Nil)),
        Forest::Cons { there, sub, rest } => (there, sub, rest),
    }
}

pub(in crate::opening) open spec fn way_on(land: Land, tile: int, back: int, way: int) -> Side {
    side_of(land.sides@[tile]@, back, way)
}

pub(in crate::opening) open spec fn width(land: Land, tile: int, back: int) -> int {
    ways_of(land.sides@[tile]@, back)
}

pub(in crate::opening) open spec fn is_forest(land: Land, f: Forest, tile: int, back: int, way: int) -> bool
    decreases f,
{
    match f {
        Forest::Nil => true,
        Forest::Cons { there, sub, rest } => {
            let next = way_on(land, tile, back, way);
            &&& way < width(land, tile, back)
            &&& there ==> is_forest(land, *sub, next.tile as int, next.back as int, 0)
            &&& is_forest(land, *rest, tile, back, way + 1)
        },
    }
}

pub(in crate::opening) open spec fn enters(land: Land, f: Forest, tile: int, back: int, way: int, x: int) -> bool
    decreases f,
{
    match f {
        Forest::Nil => false,
        Forest::Cons { there, sub, rest } => {
            let next = way_on(land, tile, back, way);
            ||| there && (next.tile == x || enters(land, *sub, next.tile as int, next.back as int, 0, x))
            ||| enters(land, *rest, tile, back, way + 1, x)
        },
    }
}

/// Adds up `g` over the tiles of a forest.
pub(in crate::opening) open spec fn sum(land: Land, f: Forest, tile: int, back: int, way: int, g: spec_fn(int) -> int) -> int
    decreases f,
{
    match f {
        Forest::Nil => 0,
        Forest::Cons { there, sub, rest } => {
            let next = way_on(land, tile, back, way);
            let tree = g(next.tile as int) + sum(land, *sub, next.tile as int, next.back as int, 0, g);
            (if there { tree } else { 0 }) + sum(land, *rest, tile, back, way + 1, g)
        },
    }
}

/// Takes the first way of a forest apart.
pub(in crate::opening) proof fn unfold(land: Land, f: Forest, tile: int, back: int, way: int)
    ensures
        ({
            let (there, sub, rest) = parts(f);
            let next = way_on(land, tile, back, way);
            let (to, into) = (next.tile as int, next.back as int);
            &&& forall|x: int| #[trigger] enters(land, f, tile, back, way, x) == {
                ||| there && (to == x || enters(land, *sub, to, into, 0, x))
                ||| enters(land, *rest, tile, back, way + 1, x)
            }
            &&& forall|g: spec_fn(int) -> int| #[trigger] sum(land, f, tile, back, way, g)
                == (if there { g(to) + sum(land, *sub, to, into, 0, g) } else { 0 })
                + sum(land, *rest, tile, back, way + 1, g)
        }),
{
    let side = way_on(land, tile, back, way);
    assert forall|x: int| #[trigger] enters(land, f, tile, back, way, x) == {
        let (there, sub, rest) = parts(f);
        ||| there && (side.tile == x || enters(land, *sub, side.tile as int, side.back as int, 0, x))
        ||| enters(land, *rest, tile, back, way + 1, x)
    } by {
        reveal_with_fuel(enters, 2);
    }
    assert forall|g: spec_fn(int) -> int| #[trigger] sum(land, f, tile, back, way, g) == {
        let (there, sub, rest) = parts(f);
        (if there { g(side.tile as int) + sum(land, *sub, side.tile as int, side.back as int, 0, g) } else { 0 })
            + sum(land, *rest, tile, back, way + 1, g)
    } by {
        reveal_with_fuel(sum, 2);
    }
}

/// Enters the tile beyond one of the ways.
pub(in crate::opening) proof fn put(land: Land, f: Forest, tile: int, back: int, way: int, k: int) -> (new: Forest)
    requires
        is_forest(land, f, tile, back, way),
        0 <= way <= k < width(land, tile, back),
        !enters(land, f, tile, back, way, way_on(land, tile, back, k).tile as int),
    ensures
        is_with(land, new, f, tile, back, way, way_on(land, tile, back, k).tile as int),
    decreases k - way,
{
    let (there, sub, rest) = parts(f);
    reveal_with_fuel(is_forest, 2);
    unfold(land, f, tile, back, way);
    let new = if way == k {
        Forest::Cons { there: true, sub: Box::new(Forest::Nil), rest }
    } else {
        let more = put(land, *rest, tile, back, way + 1, k);
        Forest::Cons { there, sub, rest: Box::new(more) }
    };
    unfold(land, new, tile, back, way);
    new
}

/// Whether a forest is another one with one more tile.
pub(in crate::opening) open spec fn is_with(land: Land, new: Forest, old: Forest, tile: int, back: int, way: int, y: int) -> bool {
    &&& is_forest(land, new, tile, back, way)
    &&& forall|x: int| #[trigger] enters(land, new, tile, back, way, x) == (enters(land, old, tile, back, way, x) || x == y)
    &&& forall|g: spec_fn(int) -> int| #[trigger] sum(land, new, tile, back, way, g)
        == sum(land, old, tile, back, way, g) + g(y)
}

/// Enters a side of a tile that the forest has.
pub(in crate::opening) proof fn insert(land: Land, f: Forest, tile: int, back: int, way: int, from: int, k: int) -> (new: Forest)
    requires
        is_sound(land),
        is_place(land, tile, back),
        0 <= way,
        is_forest(land, f, tile, back, way),
        enters(land, f, tile, back, way, from),
        0 <= k < land.sides@[from]@.len(),
        land.sides@[from]@[k].tile != tile,
        !enters(land, f, tile, back, way, land.sides@[from]@[k].tile as int),
    ensures
        is_with(land, new, f, tile, back, way, land.sides@[from]@[k].tile as int),
    decreases f,
{
    let (there, sub, rest) = parts(f);
    let side = way_on(land, tile, back, way);
    is_side_place(land, tile, back, way);
    let (to, into) = (side.tile as int, side.back as int);
    unfold(land, f, tile, back, way);
    let new = if there && to == from {
        let more = put(land, *sub, to, into, 0, if k < into { k } else { k - 1 });
        Forest::Cons { there, sub: Box::new(more), rest }
    } else if there && enters(land, *sub, to, into, 0, from) {
        let more = insert(land, *sub, to, into, 0, from, k);
        Forest::Cons { there, sub: Box::new(more), rest }
    } else {
        let more = insert(land, *rest, tile, back, way + 1, from, k);
        Forest::Cons { there, sub, rest: Box::new(more) }
    };
    unfold(land, new, tile, back, way);
    new
}

pub(in crate::opening) proof fn is_side_place(land: Land, tile: int, back: int, way: int)
    requires
        is_sound(land),
        is_place(land, tile, back),
        0 <= way < width(land, tile, back),
    ensures
        ({
            let side = way_on(land, tile, back, way);
            &&& is_place(land, side.tile as int, side.back as int)
            &&& side.back < land.sides@[side.tile as int]@.len()
            &&& land.sides@[side.tile as int]@[side.back as int].tile == tile
            &&& land.distances@[side.tile as int] <= land.distances@[tile] + 1
        }),
{
    reveal(is_sound);
    assert(is_side(land, tile, way_on(land, tile, back, way)));
}

// The tables are as good as any tree.

pub(in crate::opening) open spec fn one() -> spec_fn(int) -> int {
    |x: int| 1
}

pub(in crate::opening) open spec fn count(cap: spec_fn(int) -> bool) -> spec_fn(int) -> int {
    |x: int| if cap(x) { 1int } else { 0 }
}

impl Stage {
    /// What entering a tile adds, if the wave captures the tiles of `cap`.
    pub(in crate::opening) open spec fn adds(self, cap: spec_fn(int) -> bool) -> spec_fn(int) -> int {
        |x: int| if cap(x) { self.gains@[x] as int } else { -self.tolls@[x] }
    }

    pub(in crate::opening) open spec fn is_full(self, land: Land) -> bool {
        &&& is_sound(land)
        &&& self.is_solved(land, self.largest + 1)
    }
}

pub(in crate::opening) proof fn ways_add(stage: Stage, land: Land, tile: int, back: int, way: int, here: int, rest: int, a: int, b: int)
    requires
        stage.is_full(land),
        is_place(land, tile, back),
        0 <= way < width(land, tile, back) - 1,
        0 <= a <= here,
        0 <= b <= rest,
        land.distances@[tile] + here + rest <= stage.largest,
    ensures
        ({
            let (levels, sides) = (stage.levels@, land.sides@[tile]@);
            beyond_row(levels, sides, tile, back, way, here + rest)[a + b]
                >= tree_row(levels, way_on(land, tile, back, way), here)[a]
                + beyond_row(levels, sides, tile, back, way + 1, rest)[b]
        }),
{
    reveal(is_sound);
    reveal(Stage::has_size);
    let e = here + rest + 1;
    assert(stage.has_size(land, e));
    let rows = stage.levels@[e]@[tile];
    assert(stage.has_rows(land, rows, tile, e));
    assert(stage.has_ways(land, rows.beyond[back], tile, back, way, e));
    if here > 0 {
        assert(stage.has_split(land, rows.beyond[back][way]@, tile, back, way, here, e - 1 - here));
    }
}

pub(in crate::opening) proof fn forest_fits(stage: Stage, land: Land, f: Forest, tile: int, back: int, way: int, cap: spec_fn(int) -> bool)
    requires
        stage.is_full(land),
        is_place(land, tile, back),
        0 <= way <= width(land, tile, back),
        is_forest(land, f, tile, back, way),
        land.distances@[tile] + sum(land, f, tile, back, way, one()) <= stage.largest,
    ensures
        ({
            let entered = sum(land, f, tile, back, way, one());
            let captures = sum(land, f, tile, back, way, count(cap));
            &&& 0 <= captures <= entered
            &&& beyond_row(stage.levels@, land.sides@[tile]@, tile, back, way, entered)[captures]
                >= sum(land, f, tile, back, way, stage.adds(cap))
        }),
    decreases f, width(land, tile, back) - way,
{
    if way == width(land, tile, back) {
        assert(f == Forest::Nil);
    } else {
        let side = way_on(land, tile, back, way);
        is_side_place(land, tile, back, way);
        sizes_are_positive(land, f, tile, back, way);
        unfold(land, f, tile, back, way);
        let (there, sub, rest) = parts(f);
        let rest = *rest;
        sizes_are_positive(land, rest, tile, back, way + 1);
        let (mut here, mut some) = (0, 0);
        if there {
            tree_fits(stage, land, *sub, side, cap);
            here = 1 + sum(land, *sub, side.tile as int, side.back as int, 0, one());
            some = count(cap)(side.tile as int) + sum(land, *sub, side.tile as int, side.back as int, 0, count(cap));
        }
        forest_fits(stage, land, rest, tile, back, way + 1, cap);
        if way + 1 < width(land, tile, back) {
            let others = sum(land, rest, tile, back, way + 1, one());
            ways_add(stage, land, tile, back, way, here, others, some, sum(land, rest, tile, back, way + 1, count(cap)));
        } else {
            assert(is_forest(land, rest, tile, back, way + 1));
            assert(rest == Forest::Nil);
        }
    }
}

pub(in crate::opening) proof fn sizes_are_positive(land: Land, f: Forest, tile: int, back: int, way: int)
    ensures
        sum(land, f, tile, back, way, one()) >= 0,
    decreases f,
{
    if let Forest::Cons { there, sub, rest } = f {
        let side = way_on(land, tile, back, way);
        sizes_are_positive(land, *sub, side.tile as int, side.back as int, 0);
        sizes_are_positive(land, *rest, tile, back, way + 1);
    }
}

pub(in crate::opening) proof fn tree_fits(stage: Stage, land: Land, f: Forest, side: Side, cap: spec_fn(int) -> bool)
    requires
        stage.is_full(land),
        is_place(land, side.tile as int, side.back as int),
        is_forest(land, f, side.tile as int, side.back as int, 0),
        land.distances@[side.tile as int] + sum(land, f, side.tile as int, side.back as int, 0, one()) <= stage.largest,
    ensures
        ({
            let (tile, back) = (side.tile as int, side.back as int);
            let entered = 1 + sum(land, f, tile, back, 0, one());
            let captures = count(cap)(tile) + sum(land, f, tile, back, 0, count(cap));
            &&& 0 <= captures <= entered
            &&& tree_row(stage.levels@, side, entered)[captures]
                >= stage.adds(cap)(tile) + sum(land, f, tile, back, 0, stage.adds(cap))
        }),
    decreases f, NO_WAY + 1,
{
    let (tile, back) = (side.tile as int, side.back as int);
    sizes_are_positive(land, f, tile, back, 0);
    reveal(is_sound);
    forest_fits(stage, land, f, tile, back, 0, cap);
    reveal(Stage::has_size);
    let e = 1 + sum(land, f, tile, back, 0, one());
    assert(stage.has_size(land, e));
    let rows = stage.levels@[e]@[tile];
    assert(stage.has_rows(land, rows, tile, e));
    assert(stage.has_trees(land, rows.beyond[back], rows.trees[back]@, tile, back, e));
}

// A wave spreads over trees.

pub(in crate::opening) open spec fn within(s: State, wave: int, g: spec_fn(int) -> int) -> spec_fn(int) -> int {
    only(|x: int| (s.entered)(x, wave), g)
}

pub(in crate::opening) open spec fn only(new: spec_fn(int) -> bool, g: spec_fn(int) -> int) -> spec_fn(int) -> int {
    |x: int| if new(x) { g(x) } else { 0 }
}

/// The trees that a wave has beyond some tiles, if it enters them.
pub(in crate::opening) type Trees = Seq<Option<Forest>>;

pub(in crate::opening) open spec fn tree_has(land: Land, side: Side, tree: Option<Forest>, x: int) -> bool {
    tree.is_some() && (side.tile == x || enters(land, tree.unwrap(), side.tile as int, side.back as int, 0, x))
}

pub(in crate::opening) open spec fn tree_sum(land: Land, side: Side, tree: Option<Forest>, g: spec_fn(int) -> int) -> int {
    match tree {
        None => 0,
        Some(f) => g(side.tile as int) + sum(land, f, side.tile as int, side.back as int, 0, g),
    }
}

pub(in crate::opening) open spec fn trees_sum(land: Land, open: Seq<Open>, trees: Trees, g: spec_fn(int) -> int, n: int) -> int
    decreases n,
{
    if n <= 0 { 0 } else { trees_sum(land, open, trees, g, n - 1) + tree_sum(land, open[n - 1].side, trees[n - 1], g) }
}

pub(in crate::opening) open spec fn is_tree(land: Land, side: Side, tree: Option<Forest>) -> bool {
    tree.is_some() ==> is_forest(land, tree.unwrap(), side.tile as int, side.back as int, 0)
}

/// Whether trees have some tiles and no others.
pub(in crate::opening) open spec fn are_trees(land: Land, open: Seq<Open>, trees: Trees, new: spec_fn(int) -> bool) -> bool {
    &&& trees.len() == open.len()
    &&& forall|i: int| 0 <= i < open.len() ==> is_tree(land, (#[trigger] open[i]).side, trees[i])
    &&& forall|x: int| #[trigger] new(x) ==> exists|i: int| 0 <= i < open.len() && tree_has(land, (#[trigger] open[i]).side, trees[i], x)
    &&& forall|x: int, i: int| 0 <= i < open.len() && #[trigger] tree_has(land, open[i].side, trees[i], x) ==> new(x)
    &&& forall|g: spec_fn(int) -> int| #[trigger] total(only(new, g), land.sides@.len())
        == trees_sum(land, open, trees, g, open.len() as int)
}

/// Whether a wave can only leave the tiles that it is on for `open` ones.
pub(in crate::opening) open spec fn is_open(land: Land, open: Seq<Open>, old: spec_fn(int) -> bool, new: spec_fn(int) -> bool) -> bool {
    &&& forall|i: int| 0 <= i < open.len()
        ==> is_place(land, (#[trigger] open[i]).side.tile as int, open[i].side.back as int)
            && leads_back(land, open[i].side, old)
    &&& forall|x: int, k: int| (x == 0 || old(x)) && 0 <= x < land.sides@.len() && 0 <= k < land.sides@[x]@.len()
            && new((#[trigger] land.sides@[x]@[k]).tile as int)
        ==> exists|i: int| 0 <= i < open.len() && (#[trigger] open[i]).side.tile == land.sides@[x]@[k].tile
}

/// Whether a side leads back to an `old` tile or the general.
pub(in crate::opening) open spec fn leads_back(land: Land, side: Side, old: spec_fn(int) -> bool) -> bool {
    let sides = land.sides@[side.tile as int]@;
    side.back < sides.len() ==> old(sides[side.back as int].tile as int)
}

pub(in crate::opening) open spec fn still_enters(s: State, wave: int, old: spec_fn(int) -> bool) -> spec_fn(int) -> bool {
    |x: int| (s.entered)(x, wave) && !old(x)
}

/// Finds the trees that a wave enters beyond its `old` tiles.
pub(in crate::opening) proof fn spread(land: Land, play: Play, turn: nat, wave: int, open: Seq<Open>, old: spec_fn(int) -> bool) -> (trees: Trees)
    requires
        is_sound(land),
        is_play(map_of(land), play),
        turn <= play.len(),
        is_open(land, open, old, still_enters(state(play, turn), wave, old)),
    ensures
        are_trees(land, open, trees, still_enters(state(play, turn), wave, old)),
    decreases turn,
{
    let map = map_of(land);
    let s = state(play, turn);
    let new = still_enters(s, wave, old);
    if turn == 0 {
        let trees = Seq::new(open.len(), |i: int| None::<Forest>);
        assert forall|g: spec_fn(int) -> int| #[trigger] total(only(new, g), map.tiles)
            == trees_sum(land, open, trees, g, open.len() as int) by {
            nothing(only(new, g), map.tiles);
            no_trees(land, open, trees, g, open.len() as int);
        }
        return trees;
    }
    let before = (turn - 1) as nat;
    let past = state(play, before);
    invariants(map, play, before);
    let was = still_enters(past, wave, old);
    assert forall|x: int| was(x) implies #[trigger] new(x) by {}
    let trees = spread(land, play, before, wave, open, old);
    if forall|x: int| #[trigger] new(x) == was(x) {
        assert forall|g: spec_fn(int) -> int| #[trigger] total(only(new, g), map.tiles) == total(only(was, g), map.tiles) by {
            same(only(new, g), only(was, g), map.tiles);
        }
        return trees;
    }
    let m = play[before as int].unwrap();
    assert(is_legal(map, past, m));
    let (from, to) = (m.start, m.end);
    let k = choose|k: int| leads(land, from, k, to);
    assert(new(to) && !was(to));
    let (i, tree) = if from == 0 || old(from) {
        let i = choose|i: int| 0 <= i < open.len() && (#[trigger] open[i]).side.tile == land.sides@[from]@[k].tile;
        assert(!tree_has(land, open[i].side, trees[i], to));
        assert(trees[i].is_none());
        let side = open[i].side;
        assert(is_more(land, side, Some(Forest::Nil), None, to));
        (i, Forest::Nil)
    } else {
        assert(is_consistent(past, from, before));
        assert(was(from));
        let i = choose|i: int| 0 <= i < open.len() && tree_has(land, (#[trigger] open[i]).side, trees[i], from);
        assert(!tree_has(land, open[i].side, trees[i], to));
        (i, extend_tree(land, open[i].side, trees[i].unwrap(), from, k))
    };
    let more = trees.update(i, Some(tree));
    assert forall|g: spec_fn(int) -> int| #[trigger] total(only(new, g), map.tiles)
        == trees_sum(land, open, more, g, open.len() as int) by {
        assert(total(only(was, g), map.tiles) == trees_sum(land, open, trees, g, open.len() as int));
        change(only(was, g), only(new, g), map.tiles, to);
        one_tree(land, open, trees, more, g, i, open.len() as int);
    }
    assert forall|x: int| #[trigger] new(x) implies
        exists|i: int| 0 <= i < open.len() && tree_has(land, (#[trigger] open[i]).side, more[i], x) by {
        if x == to {
            assert(tree_has(land, open[i].side, more[i], x));
        } else {
            assert(was(x));
            let j = choose|j: int| 0 <= j < open.len() && tree_has(land, (#[trigger] open[j]).side, trees[j], x);
            assert(tree_has(land, open[j].side, more[j], x));
        }
    }
    more
}

/// Whether a tree is another one with one more tile.
pub(in crate::opening) open spec fn is_more(land: Land, side: Side, new: Option<Forest>, old: Option<Forest>, y: int) -> bool {
    &&& is_tree(land, side, new)
    &&& forall|x: int| #[trigger] tree_has(land, side, new, x) == (tree_has(land, side, old, x) || x == y)
    &&& forall|g: spec_fn(int) -> int| #[trigger] tree_sum(land, side, new, g) == tree_sum(land, side, old, g) + g(y)
}

pub(in crate::opening) proof fn extend_tree(land: Land, side: Side, f: Forest, from: int, k: int) -> (new: Forest)
    requires
        is_sound(land),
        is_place(land, side.tile as int, side.back as int),
        0 < from < land.sides@.len(),
        0 <= k < land.sides@[from]@.len(),
        is_tree(land, side, Some(f)),
        tree_has(land, side, Some(f), from),
        !tree_has(land, side, Some(f), land.sides@[from]@[k].tile as int),
        from == side.tile ==> k != side.back,
    ensures
        is_more(land, side, Some(new), Some(f), land.sides@[from]@[k].tile as int),
{
    let (tile, back) = (side.tile as int, side.back as int);
    let y = land.sides@[from]@[k].tile as int;
    if from == tile {
        let way = if k < back { k } else { k - 1 };
        assert(way_on(land, tile, back, way) == land.sides@[from]@[k]);
        put(land, f, tile, back, 0, way)
    } else {
        insert(land, f, tile, back, 0, from, k)
    }
}

pub(in crate::opening) proof fn no_trees(land: Land, open: Seq<Open>, trees: Trees, g: spec_fn(int) -> int, n: int)
    requires
        0 <= n <= open.len() == trees.len(),
        forall|i: int| 0 <= i < n ==> (#[trigger] trees[i]).is_none(),
    ensures
        trees_sum(land, open, trees, g, n) == 0,
    decreases n,
{
    if n > 0 {
        no_trees(land, open, trees, g, n - 1);
    }
}

pub(in crate::opening) proof fn one_tree(land: Land, open: Seq<Open>, old: Trees, new: Trees, g: spec_fn(int) -> int, i: int, n: int)
    requires
        0 <= n <= open.len() == old.len(),
        0 <= i < open.len(),
        new == old.update(i, new[i]),
    ensures
        trees_sum(land, open, new, g, n) == trees_sum(land, open, old, g, n)
            + if i < n { tree_sum(land, open[i].side, new[i], g) - tree_sum(land, open[i].side, old[i], g) } else { 0 },
    decreases n,
{
    if n > 0 {
        one_tree(land, open, old, new, g, i, n - 1);
    }
}

/// The tables of a list are as good as any trees.
pub(in crate::opening) proof fn trees_fit(stage: Stage, land: Land, open: Seq<Open>, trees: Trees, most: int, longest: int, cap: spec_fn(int) -> bool, n: int)
    requires
        stage.is_full(land),
        is_list(stage.levels@, open, most),
        0 <= n <= open.len() == trees.len(),
        forall|i: int| 0 <= i < open.len() ==> is_tree(land, (#[trigger] open[i]).side, trees[i]),
        forall|i: int| 0 <= i < open.len()
            ==> is_place(land, (#[trigger] open[i]).side.tile as int, open[i].side.back as int)
            && land.distances@[open[i].side.tile as int] <= longest,
        trees_sum(land, open, trees, one(), n) <= most,
        longest + trees_sum(land, open, trees, one(), n) <= stage.largest + 1,
    ensures
        ({
            let entered = trees_sum(land, open, trees, one(), n);
            let captures = trees_sum(land, open, trees, count(cap), n);
            &&& 0 <= captures <= entered
            &&& rows_at(trees_before(open, n), entered)[captures] >= trees_sum(land, open, trees, stage.adds(cap), n)
        }),
    decreases n,
{
    if n > 0 {
        let (side, tree) = (open[n - 1].side, trees[n - 1]);
        let (mut here, mut some) = (0, 0);
        if let Some(f) = tree {
            sizes_are_positive(land, f, side.tile as int, side.back as int, 0);
            here = tree_sum(land, side, tree, one());
            some = tree_sum(land, side, tree, count(cap));
        }
        let rest = trees_sum(land, open, trees, one(), n - 1);
        trees_are_positive(land, open, trees, n - 1);
        trees_fit(stage, land, open, trees, most, longest, cap, n - 1);
        if let Some(f) = tree {
            tree_fits(stage, land, f, side, cap);
            reveal(is_sound);
            reveal(Stage::has_size);
            assert(stage.has_size(land, here));
        }
        assert(is_there(stage.levels@, side, here));
        assert(is_opened(stage.levels@, trees_before(open, n - 1), open[n - 1].trees@, side, most));
        let (one, others) = (tree_row(stage.levels@, side, here), rows_at(trees_before(open, n - 1), rest));
        assert(has_sums(open[n - 1].trees@[here + rest]@, one, here, others, rest));
        let more = trees_sum(land, open, trees, count(cap), n - 1);
        assert(one[some] >= tree_sum(land, side, tree, stage.adds(cap)));
        assert(open[n - 1].trees@[here + rest]@[some + more] >= one[some] + others[more]);
    }
}

pub(in crate::opening) proof fn trees_are_positive(land: Land, open: Seq<Open>, trees: Trees, n: int)
    ensures trees_sum(land, open, trees, one(), n) >= 0,
    decreases n,
{
    if n > 0 {
        trees_are_positive(land, open, trees, n - 1);
        if let Some(f) = trees[n - 1] {
            sizes_are_positive(land, f, open[n - 1].side.tile as int, open[n - 1].side.back as int, 0);
        }
    }
}

/// The tables of a list are as good as what a wave still enters.
pub(in crate::opening) proof fn rest_fits(
    stage: Stage, land: Land, play: Play, wave: int, open: Seq<Open>, old: spec_fn(int) -> bool,
    most: int, longest: int, cap: spec_fn(int) -> bool,
)
    requires
        stage.is_full(land),
        is_play(map_of(land), play),
        is_list(stage.levels@, open, most),
        is_open(land, open, old, still_enters(state(play, play.len()), wave, old)),
        forall|i: int| 0 <= i < open.len() ==> land.distances@[(#[trigger] open[i]).side.tile as int] <= longest,
        ({
            let entered = total(only(still_enters(state(play, play.len()), wave, old), one()), land.sides@.len());
            entered <= most && longest + entered <= stage.largest + 1
        }),
    ensures
        ({
            let (new, tiles) = (still_enters(state(play, play.len()), wave, old), land.sides@.len());
            let (entered, captures) = (total(only(new, one()), tiles), total(only(new, count(cap)), tiles));
            &&& 0 <= captures <= entered
            &&& rows_at(trees_before(open, open.len() as int), entered)[captures] >= total(only(new, stage.adds(cap)), tiles)
        }),
{
    let trees = spread(land, play, play.len(), wave, open, old);
    trees_fit(stage, land, open, trees, most, longest, cap, open.len() as int);
}

// The waves of a play add up.

/// Leaves out waves that capture nothing.
pub(in crate::opening) open spec fn kept(map: Map, s: State) -> spec_fn(int, int) -> bool {
    |x: int, w: int| (s.entered)(x, w) && catch(map, s, w) > 0
}

/// How many tiles the waves after one pass.
pub(in crate::opening) open spec fn passes(map: Map, s: State, wave: int, round: nat) -> int {
    sizes(map, kept(map, s), wave + 1, round + 1) - (captures(map, s, round as int) - captures(map, s, wave))
}

pub(in crate::opening) proof fn one_wave(map: Map, play: Play, wave: nat)
    requires
        is_play(map, play),
        0 < wave <= play.len(),
    ensures
        ({
            let (s, round) = (state(play, play.len()), play.len());
            let (e, c) = (size(map, kept(map, s), wave as int), catch(map, s, wave as int));
            &&& 0 <= c <= e
            &&& c == 0 ==> e == 0
            &&& c > 0 ==> e == total(within(s, wave as int, one()), map.tiles)
            &&& c > 0 ==> e == size(map, s.entered, wave as int)
            &&& c > 0 ==> c == total(within(s, wave as int, count(|x: int| (s.captor)(x) == wave)), map.tiles)
            &&& captures(map, s, wave as int) == captures(map, s, wave - 1) + c
            &&& passes(map, s, wave - 1, round) == passes(map, s, wave as int, round) + e - c
            &&& total(later_waves(map, s, wave - 1), round + 1)
                == total(later_waves(map, s, wave as int), round + 1) + if c > 0 { 1int } else { 0 }
        }),
{
    let (s, end, w) = (state(play, play.len()), play.len() + 1, wave as int);
    let kept = kept(map, s);
    invariants(map, play, play.len());
    let zero = |x: int| 0int;
    nothing(zero, map.tiles);
    smaller(zero, caught(s, w), map.tiles);
    smaller(zero, tiles_of(kept, w), map.tiles);
    if catch(map, s, w) > 0 {
        smaller(caught(s, w), tiles_of(kept, w), map.tiles);
        same(tiles_of(kept, w), within(s, w, one()), map.tiles);
        same(tiles_of(kept, w), tiles_of(s.entered, w), map.tiles);
        same(caught(s, w), within(s, w, count(|x: int| (s.captor)(x) == w)), map.tiles);
    } else {
        nothing(tiles_of(kept, w), map.tiles);
    }
    added(captured(s, w - 1), caught(s, w), captured(s, w), map.tiles);
    change(sizes_from(map, kept, w + 1), sizes_from(map, kept, w), end, w);
    change(later_waves(map, s, w), later_waves(map, s, w - 1), end, w);
}

pub(in crate::opening) proof fn passes_are_positive(map: Map, play: Play, wave: nat)
    requires
        is_play(map, play),
        wave <= play.len(),
    ensures
        0 <= passes(map, state(play, play.len()), wave as int, play.len()),
    decreases play.len() - wave,
{
    let s = state(play, play.len());
    if wave == play.len() {
        nothing(sizes_from(map, kept(map, s), wave as int + 1), play.len() + 1);
    } else {
        passes_are_positive(map, play, wave + 1);
        one_wave(map, play, wave + 1);
    }
}

/// What the tiles that waves up to one capture are worth in a stage.
pub(in crate::opening) open spec fn worth_until(
    prices: Seq<[i64; STAGES]>, values: Seq<i64>, s: State, wave: int, stage: int,
) -> spec_fn(int) -> int {
    |x: int| if 0 < (s.captor)(x) <= wave { credit(prices, values, stage, x) } else { 0 }
}

/// What a wave adds makes up for the tolls that it pays.
pub(in crate::opening) proof fn one_wave_is_worth(
    stage: Stage, land: Land, prices: Seq<[i64; STAGES]>, values: Seq<i64>, play: Play, wave: nat,
)
    requires
        is_play(map_of(land), play),
        0 < wave <= play.len(),
        catch(map_of(land), state(play, play.len()), wave as int) > 0,
        stage.is_right(land, prices, values, stage_of(map_of(land), state(play, play.len()), wave as int, play.len())),
    ensures
        ({
            let (map, s, round, w) = (map_of(land), state(play, play.len()), play.len(), wave as int);
            let (i, j) = (stage_of(map, s, w, round), stage_of(map, s, w - 1, round));
            total(worth_until(prices, values, s, w, i), map.tiles)
                <= total(worth_until(prices, values, s, w - 1, j), map.tiles)
                + total(within(s, w, stage.adds(|x: int| (s.captor)(x) == w)), map.tiles)
        }),
{
    let (map, s, round, w) = (map_of(land), state(play, play.len()), play.len(), wave as int);
    let (i, j) = (stage_of(map, s, w, round), stage_of(map, s, w - 1, round));
    let cap = |x: int| (s.captor)(x) == w;
    invariants(map, play, round);
    one_wave(map, play, wave);
    let (old, new) = (worth_until(prices, values, s, w - 1, j), worth_until(prices, values, s, w, i));
    let adds = within(s, w, stage.adds(cap));
    let both = |x: int| old(x) + adds(x);
    added(old, adds, both, map.tiles);
    let zero = |x: int| 0int;
    nothing(zero, round + 1);
    smaller(zero, later_waves(map, s, w), round + 1);
    smaller(new, both, map.tiles);
}

/// The table is at least as good as the waves of a play up to one.
pub(in crate::opening) proof fn climb(
    bound: Bound<'_>, land: Land, target: Target, prices: Seq<[i64; STAGES]>, values: Seq<i64>, play: Play, wave: nat,
)
    requires
        is_sound(land),
        target.is_possible(),
        bound.is_right(land, target, prices, values),
        is_goal(land, target, play),
        wave <= play.len(),
    ensures
        ({
            let (map, s, round) = (map_of(land), state(play, play.len()), play.len());
            let stage = stage_of(map, s, wave as int, round);
            let (left, passes) = (captures(map, s, wave as int), passes(map, s, wave as int, round));
            let worth = bound.earlier@[stage]@[left]@[passes];
            &&& 0 <= stage < STAGES
            &&& 0 <= left <= target.captures
            &&& 0 <= passes <= round - target.captures
            &&& worth == UNKNOWN || worth >= total(worth_until(prices, values, s, wave as int, stage), map.tiles)
        }),
    decreases wave,
{
    let (map, s, round, w) = (map_of(land), state(play, play.len()), play.len(), wave as int);
    let i = stage_of(map, s, w, round);
    invariants(map, play, round);
    passes_are_positive(map, play, wave);
    let zero = |x: int| 0int;
    nothing(zero, round + 1);
    smaller(zero, later_waves(map, s, w), round + 1);
    nothing(zero, map.tiles);
    smaller(zero, captured(s, w), map.tiles);
    smaller(captured(s, w), captured(s, round as int), map.tiles);
    let stage = bound.stages@[i];
    assert(stage.is_right(land, prices, values, i));
    if wave == 0 {
        nothing(captured(s, 0), map.tiles);
        nothing(worth_until(prices, values, s, 0, i), map.tiles);
        entries_take_time(map, play, round, 1, round + 1);
        let (some, all) = (sizes_from(map, kept(map, s), 1), sizes_from(map, s.entered, 1));
        assert forall|w: int| #![trigger all(w)] 0 <= w < round + 1 implies some(w) <= all(w) by {
            smaller(tiles_of(kept(map, s), w), tiles_of(s.entered, w), map.tiles);
        }
        smaller(some, all, round + 1);
        return;
    }
    climb(bound, land, target, prices, values, play, (wave - 1) as nat);
    one_wave(map, play, wave);
    let (e, c) = (size(map, kept(map, s), w), catch(map, s, w));
    if c == 0 {
        assert forall|x: int| 0 <= x < map.tiles implies #[trigger] (s.captor)(x) != w by {
            if (s.captor)(x) == w {
                a_capture_counts(map, s, x);
            }
        }
        same(worth_until(prices, values, s, w, i), worth_until(prices, values, s, w - 1, i), map.tiles);
        return;
    }
    waves_fit(map, play, kept(map, s), wave);
    let (left, more) = (captures(map, s, w), passes(map, s, w, round));
    let worth = bound.earlier@[i]@[left]@[more];
    let before = next_worths(bound.earlier@, i);
    assert(is_worth(stage, target, worth, left, more, before));
    if worth == UNKNOWN {
        return;
    }
    assert(is_reached(worth, stage.wave(e)[c], before[left - c]@[more + e - c] as int));
    let cap = |x: int| (s.captor)(x) == w;
    let none = |x: int| false;
    let new = still_enters(s, w, none);
    assert(only(new, one()) =~= within(s, w, one()));
    assert(only(new, count(cap)) =~= within(s, w, count(cap)));
    assert(only(new, stage.adds(cap)) =~= within(s, w, stage.adds(cap)));
    starts_are_open(stage, land, new);
    rest_fits(stage, land, play, w, stage.starts@, none, stage.largest as int, 1, cap);
    one_wave_is_worth(stage, land, prices, values, play, wave);
}

/// The general's sides are all that a new wave can enter.
pub(in crate::opening) proof fn starts_are_open(stage: Stage, land: Land, new: spec_fn(int) -> bool)
    requires
        is_sound(land),
        stage.has_starts(land),
    ensures
        is_open(land, stage.starts@, |x: int| false, new),
        forall|i: int| 0 <= i < stage.starts@.len() ==> land.distances@[(#[trigger] stage.starts@[i]).side.tile as int] <= 1,
{
    reveal(is_sound);
    let open = stage.starts@;
    assert forall|i: int| 0 <= i < open.len() implies
        is_place(land, (#[trigger] open[i]).side.tile as int, open[i].side.back as int)
        && land.distances@[open[i].side.tile as int] <= 1 && open[i].side.back == NO_WAY by {
        assert(is_side(land, 0, land.sides@[0]@[i]));
    }
    assert forall|k: int| 0 <= k < land.sides@[0]@.len() && new((#[trigger] land.sides@[0]@[k]).tile as int)
        implies exists|i: int| 0 <= i < open.len() && (#[trigger] open[i]).side.tile == land.sides@[0]@[k].tile by {
        assert(open[k].side == land.sides@[0]@[k]);
    }
}

pub(in crate::opening) proof fn a_capture_counts(map: Map, s: State, x: int)
    requires 0 <= x < map.tiles,
    ensures catch(map, s, (s.captor)(x)) > 0,
{
    let (zero, here) = (|y: int| 0int, |y: int| if y == x { 1int } else { 0 });
    nothing(zero, map.tiles);
    change(zero, here, map.tiles, x);
    smaller(here, caught(s, (s.captor)(x)), map.tiles);
}

/// A play never pays more than it gets back.
pub(in crate::opening) proof fn no_play_is_below_zero(
    land: Land, target: Target, prices: Seq<[i64; STAGES]>, values: Seq<i64>, play: Play,
)
    requires
        is_goal(land, target, play),
        are_values(land, values),
    ensures
        ({
            let s = state(play, play.len());
            total(refunds(prices), land.sides@.len())
                + total(worth_until(prices, values, s, play.len() as int, 0), land.sides@.len()) >= 0
        }),
{
    let (map, s) = (map_of(land), state(play, play.len()));
    let (paid, worth) = (refunds(prices), worth_until(prices, values, s, play.len() as int, 0));
    let (both, zero) = (|x: int| paid(x) + worth(x), |x: int| 0int);
    invariants(map, play, play.len());
    added(paid, worth, both, map.tiles);
    nothing(zero, map.tiles);
    smaller(zero, both, map.tiles);
}

} // verus!
