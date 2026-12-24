//! Why no play is worth more than the bound. Only `just prove` reads this.
//!
//! [`grow`] turns the tiles that a wave enters into a tree, one move at a time. By
//! [`forest_fits`], the tables are at least as good as any tree. [`climb`] then adds up the
//! waves of a play, and [`no_play_is_below_zero`] adds the refund.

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

/// Whether a play captures what the target asks for, and as the node allows.
pub(in crate::opening) open spec fn is_plan(land: Land, target: Target, node: Node, play: Play) -> bool {
    let (map, s) = (map_of(land), state(play, play.len()));
    &&& is_play(map, play)
    &&& play.len() == target.round
    &&& captures(map, s, target.round as int) == target.captures
    &&& forall|x: int| 0 < x < map.tiles
        ==> node.first@[x] <= #[trigger] captor_stage(map, s, x, play.len()) <= node.last@[x]
}

/// The stage of the wave that captures a tile, or `STAGES`.
pub(in crate::opening) open spec fn captor_stage(map: Map, s: State, x: int, round: nat) -> int {
    if (s.captor)(x) == 0 { STAGES as int } else { stage_of(map, s, (s.captor)(x), round) }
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
enum Forest {
    Nil,
    Cons { there: bool, sub: Box<Forest>, rest: Box<Forest> },
}

spec fn parts(f: Forest) -> (bool, Box<Forest>, Box<Forest>) {
    match f {
        Forest::Nil => (false, Box::new(Forest::Nil), Box::new(Forest::Nil)),
        Forest::Cons { there, sub, rest } => (there, sub, rest),
    }
}

spec fn next(land: Land, tile: int, back: int, way: int) -> Side {
    side_of(land.sides@[tile]@, back, way)
}

spec fn width(land: Land, tile: int, back: int) -> int {
    ways_of(land.sides@[tile]@, back)
}

spec fn is_forest(land: Land, f: Forest, tile: int, back: int, way: int) -> bool
    decreases f,
{
    match f {
        Forest::Nil => true,
        Forest::Cons { there, sub, rest } => {
            let next = next(land, tile, back, way);
            &&& way < width(land, tile, back)
            &&& there ==> is_forest(land, *sub, next.tile as int, next.back as int, 0)
            &&& is_forest(land, *rest, tile, back, way + 1)
        },
    }
}

spec fn enters(land: Land, f: Forest, tile: int, back: int, way: int, x: int) -> bool
    decreases f,
{
    match f {
        Forest::Nil => false,
        Forest::Cons { there, sub, rest } => {
            let next = next(land, tile, back, way);
            ||| there && (next.tile == x || enters(land, *sub, next.tile as int, next.back as int, 0, x))
            ||| enters(land, *rest, tile, back, way + 1, x)
        },
    }
}

/// Adds up `g` over the tiles of a forest.
spec fn sum(land: Land, f: Forest, tile: int, back: int, way: int, g: spec_fn(int) -> int) -> int
    decreases f,
{
    match f {
        Forest::Nil => 0,
        Forest::Cons { there, sub, rest } => {
            let next = next(land, tile, back, way);
            let tree = g(next.tile as int) + sum(land, *sub, next.tile as int, next.back as int, 0, g);
            (if there { tree } else { 0 }) + sum(land, *rest, tile, back, way + 1, g)
        },
    }
}

/// Takes the first way of a forest apart.
proof fn unfold(land: Land, f: Forest, tile: int, back: int, way: int)
    ensures
        ({
            let (there, sub, rest) = parts(f);
            let next = next(land, tile, back, way);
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
    let side = next(land, tile, back, way);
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
proof fn put(land: Land, f: Forest, tile: int, back: int, way: int, k: int) -> (new: Forest)
    requires
        is_forest(land, f, tile, back, way),
        0 <= way <= k < width(land, tile, back),
        !enters(land, f, tile, back, way, next(land, tile, back, k).tile as int),
    ensures
        is_with(land, new, f, tile, back, way, next(land, tile, back, k).tile as int),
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
spec fn is_with(land: Land, new: Forest, old: Forest, tile: int, back: int, way: int, y: int) -> bool {
    &&& is_forest(land, new, tile, back, way)
    &&& forall|x: int| #[trigger] enters(land, new, tile, back, way, x) == (enters(land, old, tile, back, way, x) || x == y)
    &&& forall|g: spec_fn(int) -> int| #[trigger] sum(land, new, tile, back, way, g)
        == sum(land, old, tile, back, way, g) + g(y)
}

/// Enters a side of a tile that the forest has.
proof fn insert(land: Land, f: Forest, tile: int, back: int, way: int, from: int, k: int) -> (new: Forest)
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
    let side = next(land, tile, back, way);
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

proof fn is_side_place(land: Land, tile: int, back: int, way: int)
    requires
        is_sound(land),
        is_place(land, tile, back),
        0 <= way < width(land, tile, back),
    ensures
        ({
            let side = next(land, tile, back, way);
            &&& is_place(land, side.tile as int, side.back as int)
            &&& side.back < land.sides@[side.tile as int]@.len()
            &&& land.sides@[side.tile as int]@[side.back as int].tile == tile
            &&& land.distances@[side.tile as int] <= land.distances@[tile] + 1
        }),
{
    reveal(is_sound);
    assert(is_side(land, tile, next(land, tile, back, way)));
}

// The tables are as good as any tree.

spec fn one() -> spec_fn(int) -> int {
    |x: int| 1
}

spec fn count(cap: spec_fn(int) -> bool) -> spec_fn(int) -> int {
    |x: int| if cap(x) { 1int } else { 0 }
}

impl Stage {
    /// What entering a tile adds, if the wave captures the tiles of `cap`.
    spec fn adds(self, cap: spec_fn(int) -> bool) -> spec_fn(int) -> int {
        |x: int| if cap(x) { self.gains@[x] as int } else { -self.tolls@[x] }
    }

    spec fn is_full(self, land: Land) -> bool {
        &&& is_sound(land)
        &&& self.is_solved(land, self.largest + 1)
    }
}

proof fn ways_add(stage: Stage, land: Land, tile: int, back: int, way: int, here: int, rest: int, a: int, b: int)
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
                >= tree_row(levels, next(land, tile, back, way), here)[a]
                + beyond_row(levels, sides, tile, back, way + 1, rest)[b]
        }),
{
    reveal(is_sound);
    reveal(Stage::has_wave);
    let e = here + rest + 1;
    assert(stage.has_wave(land, e));
    let rows = stage.levels@[e]@[tile];
    assert(stage.has_rows(land, rows, tile, e));
    assert(stage.has_ways(land, rows.beyond[back], tile, back, way, e));
    if here > 0 {
        assert(stage.has_split(land, rows.beyond[back][way]@, tile, back, way, here, e - 1 - here));
    }
}

proof fn forest_fits(stage: Stage, land: Land, f: Forest, tile: int, back: int, way: int, cap: spec_fn(int) -> bool)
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
        let side = next(land, tile, back, way);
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

proof fn sizes_are_positive(land: Land, f: Forest, tile: int, back: int, way: int)
    ensures
        sum(land, f, tile, back, way, one()) >= 0,
    decreases f,
{
    if let Forest::Cons { there, sub, rest } = f {
        let side = next(land, tile, back, way);
        sizes_are_positive(land, *sub, side.tile as int, side.back as int, 0);
        sizes_are_positive(land, *rest, tile, back, way + 1);
    }
}

proof fn tree_fits(stage: Stage, land: Land, f: Forest, side: Side, cap: spec_fn(int) -> bool)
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
    reveal(Stage::has_wave);
    let e = 1 + sum(land, f, tile, back, 0, one());
    assert(stage.has_wave(land, e));
    let rows = stage.levels@[e]@[tile];
    assert(stage.has_rows(land, rows, tile, e));
    assert(stage.has_trees(land, rows.beyond[back], rows.trees[back]@, tile, back, e));
}

// A wave is a tree.

spec fn within(s: State, wave: int, g: spec_fn(int) -> int) -> spec_fn(int) -> int {
    |x: int| if (s.entered)(x, wave) { g(x) } else { 0 }
}

/// Whether a wave starts with a side of the general, and a forest beyond it.
spec fn is_wave(land: Land, s: State, wave: int, k: int, f: Forest) -> bool {
    let first = land.sides@[0]@[k].tile as int;
    &&& 0 <= k < land.sides@[0]@.len()
    &&& is_forest(land, f, first, NO_WAY as int, 0)
    &&& forall|x: int| #[trigger] (s.entered)(x, wave) <==> x == first || enters(land, f, first, NO_WAY as int, 0, x)
    &&& forall|g: spec_fn(int) -> int| #[trigger] total(within(s, wave, g), land.sides@.len())
        == g(first) + sum(land, f, first, NO_WAY as int, 0, g)
}

proof fn grow(land: Land, play: Play, turn: nat, wave: int, some: int) -> (found: (int, Forest))
    requires
        is_sound(land),
        is_play(map_of(land), play),
        turn <= play.len(),
        (state(play, turn).entered)(some, wave),
    ensures
        is_wave(land, state(play, turn), wave, found.0, found.1),
    decreases turn,
{
    let before = (turn - 1) as nat;
    let (map, old, s) = (map_of(land), state(play, before), state(play, turn));
    invariants(map, play, before);
    if forall|x: int| #[trigger] (s.entered)(x, wave) == (old.entered)(x, wave) {
        let found = grow(land, play, before, wave, some);
        assert forall|g: spec_fn(int) -> int| #[trigger] total(within(s, wave, g), map.tiles)
            == total(within(old, wave, g), map.tiles) by {
            same(within(s, wave, g), within(old, wave, g), map.tiles);
        }
        return found;
    }
    let m = play[before as int].unwrap();
    assert(is_legal(map, old, m));
    let k = choose|k: int| leads(land, m.start, k, m.end);
    if m.start == 0 {
        start_wave(land, old, s, wave, k);
        (k, Forest::Nil)
    } else {
        assert(is_consistent(old, m.start, before));
        let found = grow(land, play, before, wave, m.start);
        extend_wave(land, old, s, wave, found, m.start, k)
    }
}

/// Whether a wave enters one more tile.
spec fn is_next(old: State, new: State, wave: int, y: int) -> bool {
    &&& !(old.entered)(y, wave)
    &&& forall|x: int| #[trigger] (new.entered)(x, wave) == ((old.entered)(x, wave) || x == y)
}

proof fn start_wave(land: Land, old: State, new: State, wave: int, k: int)
    requires
        is_sound(land),
        0 <= k < land.sides@[0]@.len(),
        forall|x: int| !#[trigger] (old.entered)(x, wave),
        is_next(old, new, wave, land.sides@[0]@[k].tile as int),
    ensures
        is_wave(land, new, wave, k, Forest::Nil),
{
    reveal(is_sound);
    let y = land.sides@[0]@[k].tile as int;
    assert(is_side(land, 0, land.sides@[0]@[k]));
    assert forall|g: spec_fn(int) -> int| #[trigger] total(within(new, wave, g), land.sides@.len()) == g(y) by {
        nothing(within(old, wave, g), land.sides@.len());
        change(within(old, wave, g), within(new, wave, g), land.sides@.len(), y);
    }
}

proof fn extend_wave(
    land: Land, old: State, new: State, wave: int, found: (int, Forest), from: int, k: int,
) -> (next: (int, Forest))
    requires
        is_sound(land),
        0 < from < land.sides@.len(),
        0 <= k < land.sides@[from]@.len(),
        is_wave(land, old, wave, found.0, found.1),
        (old.entered)(from, wave),
        is_next(old, new, wave, land.sides@[from]@[k].tile as int),
    ensures
        is_wave(land, new, wave, next.0, next.1),
{
    reveal(is_sound);
    let y = land.sides@[from]@[k].tile as int;
    let first = land.sides@[0]@[found.0].tile as int;
    assert(is_side(land, 0, land.sides@[0]@[found.0]));
    assert(is_side(land, from, land.sides@[from]@[k]));
    let f = if from == first {
        put(land, found.1, first, NO_WAY as int, 0, k)
    } else {
        insert(land, found.1, first, NO_WAY as int, 0, from, k)
    };
    assert forall|g: spec_fn(int) -> int| #[trigger] total(within(new, wave, g), land.sides@.len())
        == g(first) + sum(land, f, first, NO_WAY as int, 0, g) by {
        assert(total(within(old, wave, g), land.sides@.len()) == g(first) + sum(land, found.1, first, NO_WAY as int, 0, g));
        change(within(old, wave, g), within(new, wave, g), land.sides@.len(), y);
    }
    (found.0, f)
}

/// The best wave of a size is as good as any that a play has.
proof fn wave_fits(stage: Stage, land: Land, play: Play, wave: int, cap: spec_fn(int) -> bool, some: int)
    requires
        stage.is_full(land),
        is_play(map_of(land), play),
        (state(play, play.len()).entered)(some, wave),
        total(within(state(play, play.len()), wave, one()), land.sides@.len()) <= stage.largest,
    ensures
        ({
            let (s, tiles) = (state(play, play.len()), land.sides@.len());
            let entered = total(within(s, wave, one()), tiles);
            let captures = total(within(s, wave, count(cap)), tiles);
            stage.waves@[entered]@[captures] >= total(within(s, wave, stage.adds(cap)), tiles)
        }),
{
    let (k, f) = grow(land, play, play.len(), wave, some);
    reveal(is_sound);
    reveal(Stage::has_wave);
    let side = land.sides@[0]@[k];
    assert(is_side(land, 0, side));
    let entered = total(within(state(play, play.len()), wave, one()), land.sides@.len());
    sizes_are_positive(land, f, side.tile as int, NO_WAY as int, 0);
    tree_fits(stage, land, f, side, cap);
    assert(stage.has_wave(land, entered));
    assert(is_best(stage.waves@[entered]@, stage.levels@[entered]@, side, entered));
    assert(row_of(0)[0] == 0);
}

// The waves of a play add up.

/// Leaves out waves that capture nothing.
spec fn kept(map: Map, s: State) -> spec_fn(int, int) -> bool {
    |x: int, w: int| (s.entered)(x, w) && catch(map, s, w) > 0
}

/// How many tiles the waves after one pass.
spec fn passes(map: Map, s: State, wave: int, round: nat) -> int {
    sizes(map, kept(map, s), wave + 1, round + 1) - (captures(map, s, round as int) - captures(map, s, wave))
}

proof fn one_wave(map: Map, play: Play, wave: nat)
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
        same(caught(s, w), within(s, w, count(|x: int| (s.captor)(x) == w)), map.tiles);
    } else {
        nothing(tiles_of(kept, w), map.tiles);
    }
    added(captured(s, w - 1), caught(s, w), captured(s, w), map.tiles);
    change(sizes_from(map, kept, w + 1), sizes_from(map, kept, w), end, w);
    change(later_waves(map, s, w), later_waves(map, s, w - 1), end, w);
}

proof fn passes_are_positive(map: Map, play: Play, wave: nat)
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

pub(in crate::opening) proof fn all_are_allowed(land: Land, target: Target, node: Node, play: Play)
    requires
        play.len() == target.round,
        is_play(map_of(land), play),
        captures(map_of(land), state(play, play.len()), target.round as int) == target.captures,
        node.is_for(land),
        forall|x: int| 0 <= x < land.sides@.len() ==> #[trigger] node.first@[x] == 0,
        forall|x: int| 0 <= x < land.sides@.len() ==> #[trigger] node.last@[x] == STAGES,
    ensures
        is_plan(land, target, node, play),
{
    let (map, s, end) = (map_of(land), state(play, play.len()), play.len() + 1);
    let zero = |x: int| 0int;
    nothing(zero, end);
    assert forall|x: int| 0 < x < map.tiles
        implies node.first@[x] <= #[trigger] captor_stage(map, s, x, play.len()) <= node.last@[x] by {
        smaller(zero, later_waves(map, s, (s.captor)(x)), end);
    }
}

/// What the tiles that waves up to one capture are worth in a stage.
spec fn worth_until(node: Node, values: Seq<i64>, s: State, wave: int, stage: int) -> spec_fn(int) -> int {
    |x: int| if 0 < (s.captor)(x) <= wave { node.credit(values, stage, x) } else { 0 }
}

/// The table is at least as good as the waves of a play up to one.
proof fn climb(bound: Bound<'_>, land: Land, target: Target, node: Node, values: Seq<i64>, play: Play, wave: nat)
    requires
        is_sound(land),
        target.is_possible(),
        bound.is_right(land, target, node, values),
        is_plan(land, target, node, play),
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
            &&& worth == UNKNOWN || worth >= total(worth_until(node, values, s, wave as int, stage), map.tiles)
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
    assert(stage.is_right(land, node, values, i));
    if wave == 0 {
        nothing(captured(s, 0), map.tiles);
        nothing(worth_until(node, values, s, 0, i), map.tiles);
        entries_take_time(map, play, round, 1, round + 1);
        let (some, all) = (sizes_from(map, kept(map, s), 1), sizes_from(map, s.entered, 1));
        assert forall|w: int| #![trigger all(w)] 0 <= w < round + 1 implies some(w) <= all(w) by {
            smaller(tiles_of(kept(map, s), w), tiles_of(s.entered, w), map.tiles);
        }
        smaller(some, all, round + 1);
        return;
    }
    climb(bound, land, target, node, values, play, (wave - 1) as nat);
    one_wave(map, play, wave);
    let j = stage_of(map, s, w - 1, round);
    let (e, c) = (size(map, kept(map, s), w), catch(map, s, w));
    if c == 0 {
        assert forall|x: int| 0 <= x < map.tiles implies #[trigger] (s.captor)(x) != w by {
            if (s.captor)(x) == w {
                let here = |y: int| if y == x { 1int } else { 0 };
                change(zero, here, map.tiles, x);
                smaller(here, caught(s, w), map.tiles);
            }
        }
        same(worth_until(node, values, s, w, i), worth_until(node, values, s, w - 1, i), map.tiles);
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
    assert(is_reached(worth, stage.waves@[e]@[c], before[left - c]@[more + e - c]));
    let cap = |x: int| (s.captor)(x) == w;
    let some = choose|x: int| 0 <= x < map.tiles && #[trigger] (s.captor)(x) == w;
    if !(exists|x: int| 0 <= x < map.tiles && #[trigger] (s.captor)(x) == w) {
        nothing(caught(s, w), map.tiles);
    }
    wave_fits(stage, land, play, w, cap, some);
    let (old, new) = (worth_until(node, values, s, w - 1, j), worth_until(node, values, s, w, i));
    let adds = within(s, w, stage.adds(cap));
    let both = |x: int| old(x) + adds(x);
    added(old, adds, both, map.tiles);
    assert forall|x: int| #![trigger new(x)] #![trigger both(x)] 0 <= x < map.tiles implies new(x) <= both(x) by {
        if x > 0 {
            assert(node.first@[x] <= captor_stage(map, s, x, round) <= node.last@[x]);
            let captor = (s.captor)(x);
            if 0 < captor < w {
                smaller(later_waves(map, s, w - 1), later_waves(map, s, captor), round + 1);
            }
        }
    }
    smaller(new, both, map.tiles);
}

/// A play never pays more than it gets back.
pub(in crate::opening) proof fn no_play_is_below_zero(
    bound: Bound<'_>, land: Land, target: Target, node: Node, values: Seq<i64>, play: Play,
)
    requires
        is_sound(land),
        target.is_possible(),
        are_values(land, values),
        bound.is_right(land, target, node, values),
        is_plan(land, target, node, play),
    ensures
        bound.worth() >= 0,
{
    let (map, s, round) = (map_of(land), state(play, play.len()), play.len());
    let w = round as int;
    climb(bound, land, target, node, values, play, round);
    invariants(map, play, round);
    nothing(later_waves(map, s, w), round + 1);
    nothing(sizes_from(map, kept(map, s), w + 1), round + 1);
    let (paid, worth) = (refunds(node), worth_until(node, values, s, w, 0));
    let (both, zero) = (|x: int| paid(x) + worth(x), |x: int| 0int);
    added(paid, worth, both, map.tiles);
    assert forall|x: int| #![trigger both(x)] 0 <= x < map.tiles implies zero(x) <= both(x) by {
        if x > 0 {
            assert(node.first@[x] <= captor_stage(map, s, x, round) <= node.last@[x]);
        }
    }
    nothing(zero, map.tiles);
    smaller(zero, both, map.tiles);
}

} // verus!
