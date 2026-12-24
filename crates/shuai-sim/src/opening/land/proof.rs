//! Why a land misses no tile that an opening can use. Only `just prove` reads this.

use super::super::bound::proof::{is_side, is_sound};
use super::super::proof::*;
use super::*;

verus! {

/// Whether the search has numbered the tiles so far and looked around the first `next`.
pub(super) open spec fn is_explored(
    grid: Grid, general: usize, passable: Seq<bool>, tiles: Seq<usize>, distances: Seq<usize>, numbers: Seq<Option<usize>>, next: int,
) -> bool {
    &&& numbers.len() == passable.len() == grid.tiles()
    &&& 0 <= next <= tiles.len() == distances.len()
    &&& tiles.len() == total(numbered(numbers), numbers.len())
    &&& 0 < tiles.len() && tiles[0] == general && distances[0] == 0
    &&& forall|i: int| 0 <= i < tiles.len() ==> (#[trigger] tiles[i]) < numbers.len() && numbers[tiles[i] as int] == Some(i as usize)
    &&& forall|x: int| 0 <= x < numbers.len() && (#[trigger] numbers[x]).is_some()
        ==> numbers[x].unwrap() < tiles.len() && tiles[numbers[x].unwrap() as int] == x
    &&& forall|i: int| 0 < i < tiles.len() ==> passable[(#[trigger] tiles[i]) as int]
    &&& forall|i: int, k: int| 0 <= i <= k < tiles.len() ==> #[trigger] distances[i] <= #[trigger] distances[k]
    &&& forall|i: int| 0 < i < tiles.len() ==> 1 <= #[trigger] distances[i] <= i
    &&& next < tiles.len() ==> distances[tiles.len() - 1] <= distances[next] + 1
    &&& forall|i: int, tile: int| 0 <= i < next && #[trigger] grid.is_near(tiles[i] as int, tile) && passable[tile]
        ==> is_beyond(distances, numbers, i, tile)
}

pub(super) open spec fn numbered(numbers: Seq<Option<usize>>) -> spec_fn(int) -> int {
    |x: int| if numbers[x].is_some() { 1int } else { 0 }
}

/// Whether a tile has a number and is at most one step further than another one.
pub(super) open spec fn is_beyond(distances: Seq<usize>, numbers: Seq<Option<usize>>, from: int, tile: int) -> bool {
    numbers[tile].is_some() && distances[numbers[tile].unwrap() as int] <= distances[from] + 1
}

pub(super) proof fn the_general_is_first(grid: Grid, general: usize, passable: Seq<bool>, tiles: Seq<usize>, distances: Seq<usize>, numbers: Seq<Option<usize>>)
    requires
        general < passable.len() == grid.tiles(),
        tiles =~= seq![general],
        distances =~= seq![0usize],
        numbers =~= Seq::new(passable.len(), |x: int| if x == general { Some(0usize) } else { None }),
    ensures
        is_explored(grid, general, passable, tiles, distances, numbers, 0),
{
    let none = |x: int| 0int;
    nothing(none, numbers.len());
    change(none, numbered(numbers), numbers.len(), general as int);
}

pub(super) proof fn numbers_are_few(numbers: Seq<Option<usize>>)
    ensures total(numbered(numbers), numbers.len()) <= numbers.len(),
{
    ones(numbers.len());
    smaller(numbered(numbers), |x: int| 1int, numbers.len());
}

pub(in crate::opening) proof fn ones(n: nat)
    ensures total(|x: int| 1int, n) == n,
    decreases n,
{
    if n > 0 {
        ones((n - 1) as nat);
    }
}

pub(super) proof fn one_more_tile(
    grid: Grid, general: usize, passable: Seq<bool>, tiles: Seq<usize>, distances: Seq<usize>, numbers: Seq<Option<usize>>, next: int,
    tile: usize,
)
    requires
        is_explored(grid, general, passable, tiles, distances, numbers, next),
        next < tiles.len() <= usize::MAX,
        distances[next] < usize::MAX,
        tile < numbers.len(),
        numbers[tile as int].is_none(),
        passable[tile as int],
    ensures
        ({
            let (more, far) = (tiles.push(tile), distances.push((distances[next] + 1) as usize));
            let now = numbers.update(tile as int, Some(tiles.len() as usize));
            &&& is_explored(grid, general, passable, more, far, now, next)
            &&& is_beyond(far, now, next, tile as int)
            &&& forall|from: int, x: int| 0 <= from < tiles.len() && 0 <= x < numbers.len() && #[trigger] is_beyond(distances, numbers, from, x)
                ==> is_beyond(far, now, from, x)
        }),
{
    let (more, far) = (tiles.push(tile), distances.push((distances[next] + 1) as usize));
    let now = numbers.update(tile as int, Some(tiles.len() as usize));
    change(numbered(numbers), numbered(now), numbers.len(), tile as int);
    assert forall|from: int, x: int| 0 <= from < tiles.len() && 0 <= x < numbers.len() && #[trigger] is_beyond(distances, numbers, from, x)
        implies is_beyond(far, now, from, x) by {}
    assert forall|i: int, x: int| 0 <= i < next && #[trigger] grid.is_near(more[i] as int, x) && passable[x]
        implies is_beyond(far, now, i, x) by {
        assert(grid.is_near(tiles[i] as int, x));
        assert(is_beyond(distances, numbers, i, x));
    }
}

pub(super) proof fn one_more_is_done(
    grid: Grid, general: usize, passable: Seq<bool>, tiles: Seq<usize>, distances: Seq<usize>, numbers: Seq<Option<usize>>, next: int,
    sides: Seq<Option<usize>>,
)
    requires
        grid.tiles() <= 0x10_0000,
        is_explored(grid, general, passable, tiles, distances, numbers, next),
        next < tiles.len(),
        forall|tile: int| #[trigger] grid.is_near(tiles[next] as int, tile)
            ==> exists|k: int| 0 <= k < 4 && #[trigger] sides[k] == Some(tile as usize),
        forall|k: int| 0 <= k < 4 && (#[trigger] sides[k]).is_some() && passable[sides[k].unwrap() as int]
            ==> is_beyond(distances, numbers, next, sides[k].unwrap() as int),
    ensures
        is_explored(grid, general, passable, tiles, distances, numbers, next + 1),
{
    assert forall|i: int, tile: int| 0 <= i < next + 1 && #[trigger] grid.is_near(tiles[i] as int, tile) && passable[tile]
        implies is_beyond(distances, numbers, i, tile) by {
        if i == next {
            let k = choose|k: int| 0 <= k < 4 && #[trigger] sides[k] == Some(tile as usize);
            assert(sides[k].unwrap() == tile);
        }
    }
}

/// Whether a list has the numbers of all tiles next to one, except the general.
pub(super) open spec fn has_near(grid: Grid, tiles: Seq<usize>, near: Seq<usize>, from: int) -> bool {
    &&& near.len() <= NO_WAY
    &&& forall|k: int| 0 <= k < near.len() ==> is_next_to(grid, tiles, from, (#[trigger] near[k]) as int)
    &&& forall|to: int| #[trigger] is_next_to(grid, tiles, from, to) ==> exists|k: int| 0 <= k < near.len() && #[trigger] near[k] == to
}

pub(super) open spec fn is_next_to(grid: Grid, tiles: Seq<usize>, from: int, to: int) -> bool {
    0 < to < tiles.len() && grid.is_near(tiles[from] as int, tiles[to] as int)
}

/// Whether a list has only numbers of tiles next to one.
pub(super) open spec fn lists_numbers(grid: Grid, numbers: Seq<Option<usize>>, tile: int, near: Seq<usize>) -> bool {
    forall|k: int| 0 <= k < near.len() ==> #[trigger] near[k] != 0
        && exists|next: int| #[trigger] grid.is_near(tile, next) && numbers[next] == Some(near[k])
}

/// Whether a list has the number of a tile, if that needs to be there.
pub(super) open spec fn is_listed(numbers: Seq<Option<usize>>, near: Seq<usize>, tile: int) -> bool {
    numbers[tile].is_some() && numbers[tile].unwrap() != 0
        ==> exists|k: int| 0 <= k < near.len() && #[trigger] near[k] == numbers[tile].unwrap()
}

pub(super) proof fn one_more_number(grid: Grid, numbers: Seq<Option<usize>>, tile: int, next: int, before: Seq<usize>, near: Seq<usize>)
    requires
        lists_numbers(grid, numbers, tile, before),
        grid.is_near(tile, next),
        numbers[next].is_some(),
        numbers[next].unwrap() != 0,
        near == before.push(numbers[next].unwrap()),
    ensures
        lists_numbers(grid, numbers, tile, near),
        is_listed(numbers, near, next),
        forall|x: int| #[trigger] is_listed(numbers, before, x) ==> is_listed(numbers, near, x),
{
    assert(near[before.len() as int] == numbers[next].unwrap());
    assert forall|k: int| 0 <= k < near.len() implies #[trigger] near[k] != 0
        && exists|next: int| #[trigger] grid.is_near(tile, next) && numbers[next] == Some(near[k]) by {
        if k < before.len() {
            assert(near[k] == before[k]);
        }
    }
    assert forall|x: int| #[trigger] is_listed(numbers, before, x) implies is_listed(numbers, near, x) by {
        if numbers[x].is_some() && numbers[x].unwrap() != 0 {
            let k = choose|k: int| 0 <= k < before.len() && #[trigger] before[k] == numbers[x].unwrap();
            assert(near[k] == before[k]);
        }
    }
}

pub(super) proof fn near_tiles(
    grid: Grid, general: usize, passable: Seq<bool>, tiles: Seq<usize>, distances: Seq<usize>, numbers: Seq<Option<usize>>,
    near: Seq<usize>, from: int,
)
    requires
        is_explored(grid, general, passable, tiles, distances, numbers, tiles.len() as int),
        grid.tiles() <= 0x10_0000,
        0 <= from < tiles.len(),
        near.len() <= NO_WAY,
        lists_numbers(grid, numbers, tiles[from] as int, near),
        forall|next: int| #[trigger] grid.is_near(tiles[from] as int, next) ==> is_listed(numbers, near, next),
    ensures
        has_near(grid, tiles, near, from),
{
    numbers_are_few(numbers);
    assert forall|k: int| 0 <= k < near.len() implies is_next_to(grid, tiles, from, (#[trigger] near[k]) as int) by {
        let next = choose|next: int| #[trigger] grid.is_near(tiles[from] as int, next) && numbers[next] == Some(near[k]);
        assert(tiles[numbers[next].unwrap() as int] == next);
    }
    assert forall|to: int| #[trigger] is_next_to(grid, tiles, from, to) implies exists|k: int| 0 <= k < near.len() && #[trigger] near[k] == to by {
        assert(numbers[tiles[to] as int] == Some(to as usize));
        assert(is_listed(numbers, near, tiles[to] as int));
    }
}

pub(super) proof fn near_are_tiles(grid: Grid, tiles: Seq<usize>, near: Seq<Vec<usize>>)
    requires
        forall|i: int| 0 <= i < near.len() ==> has_near(grid, tiles, (#[trigger] near[i])@, i),
    ensures
        forall|i: int, k: int| 0 <= i < near.len() && 0 <= k < near[i]@.len() ==> (#[trigger] near[i]@[k]) < tiles.len(),
        forall|i: int| 0 <= i < near.len() ==> (#[trigger] near[i])@.len() <= NO_WAY,
{
    assert forall|i: int, k: int| 0 <= i < near.len() && 0 <= k < near[i]@.len() implies (#[trigger] near[i]@[k]) < tiles.len() by {
        assert(has_near(grid, tiles, near[i]@, i));
        assert(is_next_to(grid, tiles, i, near[i]@[k] as int));
    }
}

/// Whether a land has every free tile next to its tiles.
pub(in crate::opening) open spec fn is_land_of(land: Land, grid: Grid, general: int, passable: Seq<bool>) -> bool {
    let (tiles, sides) = (land.tiles@, land.sides@);
    &&& 0 < tiles.len() == sides.len()
    &&& tiles[0] == general
    &&& forall|i: int| 0 <= i < tiles.len() ==> (#[trigger] tiles[i]) < grid.tiles()
    &&& forall|i: int, k: int| 0 <= i < k < tiles.len() ==> #[trigger] tiles[i] != #[trigger] tiles[k]
    &&& forall|i: int, tile: int| 0 <= i < tiles.len() && #[trigger] grid.is_near(tiles[i] as int, tile) && passable[tile] && tile != general
        ==> exists|k: int| 0 <= k < sides[i]@.len() && tiles[(#[trigger] sides[i]@[k]).tile as int] == tile
}

/// Whether ways lead to the tiles of a list, and tell which way leads back.
pub(super) open spec fn are_ways(near: Seq<Vec<usize>>, ways: Seq<Side>, from: int) -> bool {
    &&& ways.len() == near[from]@.len()
    &&& forall|k: int| 0 <= k < ways.len() ==> (#[trigger] ways[k]).tile == near[from]@[k] && is_back(near[ways[k].tile as int]@, ways[k].back, from)
}

pub(super) open spec fn is_back(near: Seq<usize>, back: usize, from: int) -> bool {
    if exists|k: int| 0 <= k < near.len() && #[trigger] near[k] == from { back < near.len() && near[back as int] == from } else { back == NO_WAY }
}

pub(super) proof fn the_land_is_right(
    grid: Grid, general: usize, passable: Seq<bool>, numbers: Seq<Option<usize>>, near: Seq<Vec<usize>>, land: Land,
)
    requires
        is_explored(grid, general, passable, land.tiles@, land.distances@, numbers, land.tiles@.len() as int),
        grid.tiles() <= 0x10_0000,
        near.len() == land.sides@.len() == land.tiles@.len(),
        forall|i: int| 0 <= i < near.len() ==> has_near(grid, land.tiles@, (#[trigger] near[i])@, i),
        forall|i: int| 0 <= i < near.len() ==> are_ways(near, (#[trigger] land.sides@[i])@, i),
    ensures
        is_sound(land),
        is_land_of(land, grid, general as int, passable),
{
    let (tiles, sides, distances) = (land.tiles@, land.sides@, land.distances@);
    numbers_are_few(numbers);
    assert forall|i: int, k: int| 0 <= i < tiles.len() && 0 <= k < sides[i]@.len() implies is_side(land, i, #[trigger] sides[i]@[k]) by {
        assert(has_near(grid, tiles, near[i]@, i));
        assert(are_ways(near, sides[i]@, i));
        let (to, back) = (sides[i]@[k].tile as int, sides[i]@[k].back);
        assert(is_next_to(grid, tiles, i, near[i]@[k] as int));
        assert(has_near(grid, tiles, near[to]@, to));
        assert(are_ways(near, sides[to]@, to));
        assert(is_beyond(distances, numbers, i, tiles[to] as int));
        assert(is_back(near[to]@, back, i));
        if i == 0 {
            assert forall|k: int| 0 <= k < near[to]@.len() implies #[trigger] near[to]@[k] != 0 by {
                assert(is_next_to(grid, tiles, to, near[to]@[k] as int));
            }
        } else {
            assert(is_next_to(grid, tiles, to, i));
            assert(sides[to]@[back as int].tile == near[to]@[back as int]);
        }
    }
    assert forall|i: int| 0 <= i < sides.len() implies (#[trigger] sides[i])@.len() <= NO_WAY by {
        assert(has_near(grid, tiles, near[i]@, i));
        assert(are_ways(near, sides[i]@, i));
    }
    reveal(is_sound);
    assert forall|i: int, tile: int| 0 <= i < tiles.len() && #[trigger] grid.is_near(tiles[i] as int, tile) && passable[tile] && tile != general
        implies exists|k: int| 0 <= k < sides[i]@.len() && tiles[(#[trigger] sides[i]@[k]).tile as int] == tile by {
        assert(is_beyond(distances, numbers, i, tile));
        let to = numbers[tile].unwrap() as int;
        assert(has_near(grid, tiles, near[i]@, i));
        assert(is_next_to(grid, tiles, i, to));
        let k = choose|k: int| 0 <= k < near[i]@.len() && #[trigger] near[i]@[k] == to;
        assert(are_ways(near, sides[i]@, i));
        assert(tiles[sides[i]@[k].tile as int] == tile);
    }
}

} // verus!
