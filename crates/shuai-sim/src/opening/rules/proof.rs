//! Why the planner's rules allow everything that the game does. Only `just prove` reads
//! this.
//!
//! The planner numbers the tiles that the general can reach. [`renamed`] writes orders
//! with these numbers, and [`they_agree`] shows that the armies stay the same.

use super::super::bound::{plays::*, proof::is_sound};
use super::super::divide::proof::amount;
use super::super::land::{Land, proof::*};
use super::super::proof::{Map, captures, *};
use super::*;

verus! {

/// The number of a tile.
spec fn number(land: Land, tile: int) -> int {
    choose|i: int| 0 <= i < land.tiles@.len() && #[trigger] land.tiles@[i] == tile
}

spec fn is_numbered(land: Land, tile: int) -> bool {
    exists|i: int| 0 <= i < land.tiles@.len() && #[trigger] land.tiles@[i] == tile
}

spec fn renamed(board: Board, land: Land, orders: Orders) -> Play {
    Seq::new(orders.len(), |turn: int| match orders[turn] {
        None => None,
        Some(order) => Some(Move {
            start: number(land, order.start as int),
            end: number(land, order.end as int),
            armies: moving(armies(board, orders, turn as nat)(order.start as int), order.half) as nat,
        }),
    })
}

#[verifier::opaque]
spec fn is_board_of(land: Land, board: Board) -> bool {
    &&& board.is_valid()
    &&& is_sound(land)
    &&& is_land_of(land, board.grid, board.general, board.passable)
}

/// Whether the armies are the same after some turns, and all on numbered tiles.
spec fn agree(board: Board, land: Land, orders: Orders, turns: nat) -> bool {
    let (now, s) = (armies(board, orders, turns), state(renamed(board, land, orders), turns));
    &&& forall|i: int| 0 <= i < land.tiles@.len() ==> (s.armies)(i) == now(#[trigger] land.tiles@[i] as int)
    &&& forall|tile: int| now(tile) != 0 ==> #[trigger] is_numbered(land, tile)
}

proof fn numbers_match(land: Land, board: Board, i: int)
    requires is_board_of(land, board), 0 <= i < land.tiles@.len(),
    ensures
        number(land, land.tiles@[i] as int) == i,
        is_numbered(land, land.tiles@[i] as int),
        land.tiles@[i] < board.grid.tiles(),
{
    reveal(is_board_of);
    let tile = land.tiles@[i] as int;
    assert(is_numbered(land, tile));
    let k = number(land, tile);
    assert(land.tiles@[k] == land.tiles@[i]);
}

proof fn sizes_match(land: Land, board: Board)
    requires is_board_of(land, board),
    ensures
        board.is_valid(),
        is_sound(land),
        0 < land.tiles@.len() == land.sides@.len(),
        land.tiles@[0] == board.general,
        number(land, board.general) == 0,
        is_numbered(land, board.general),
{
    reveal(is_board_of);
    numbers_match(land, board, 0);
}

/// Every step from a numbered tile leads to a numbered tile, and the planner knows it.
proof fn a_step_is_a_way(land: Land, board: Board, from: int, to: int)
    requires
        is_board_of(land, board),
        is_numbered(land, from),
        board.grid.is_near(from, to),
        board.passable[to] || to == board.general,
    ensures
        ({
            let (start, end) = (number(land, from), number(land, to));
            &&& 0 <= start < land.sides@.len() && 0 <= end < land.sides@.len()
            &&& land.tiles@[start] == from && land.tiles@[end] == to
            &&& is_numbered(land, to)
            &&& start != end
            &&& (map_of(land).near)(start, end)
        }),
{
    let start = number(land, from);
    sizes_match(land, board);
    if to != board.general {
        reveal(is_board_of);
        assert(board.grid.is_near(land.tiles@[start] as int, to));
        let k = choose|k: int| 0 <= k < land.sides@[start]@.len()
            && land.tiles@[(#[trigger] land.sides@[start]@[k]).tile as int] == to;
        a_way_leads_to_a_tile(land, start, k);
        numbers_match(land, board, land.sides@[start]@[k].tile as int);
        assert(leads(land, start, k, number(land, to)));
    }
    a_step_moves(board.grid, from, to);
}

proof fn a_step_moves(grid: Grid, a: int, b: int)
    requires grid.is_near(a, b),
    ensures a != b,
{
    if grid.width == 0 {
        assert(grid.width * grid.height == 0) by (nonlinear_arith)
            requires grid.width == 0;
    }
}

/// An allowed order is a legal move of the planner's rules.
proof fn an_order_is_legal(board: Board, land: Land, orders: Orders, turn: nat)
    requires
        is_board_of(land, board),
        follow_the_rules(board, orders),
        turn < orders.len(),
        orders[turn as int].is_some(),
        agree(board, land, orders, turn),
    ensures
        ({
            let play = renamed(board, land, orders);
            let (order, m) = (orders[turn as int].unwrap(), play[turn as int].unwrap());
            &&& is_legal(map_of(land), state(play, turn), m)
            &&& takes_all_or_half(state(play, turn), m)
            &&& is_numbered(land, order.start as int) && is_numbered(land, order.end as int)
            &&& order.start != order.end
        }),
{
    let play = renamed(board, land, orders);
    let (order, m) = (orders[turn as int].unwrap(), play[turn as int].unwrap());
    let now = armies(board, orders, turn);
    let s = state(play, turn);
    assert(is_allowed(board, now, order));
    assert(now(order.start as int) != 0);
    a_step_is_a_way(land, board, order.start as int, order.end as int);
    sizes_match(land, board);
    assert(land.tiles@[m.start] == order.start);
}

proof fn a_way_leads_to_a_tile(land: Land, from: int, k: int)
    requires is_sound(land), 0 <= from < land.sides@.len(), 0 <= k < land.sides@[from]@.len(),
    ensures 0 < land.sides@[from]@[k].tile < land.sides@.len(),
{
    reveal(is_sound);
    assert(super::super::bound::proof::is_side(land, from, land.sides@[from]@[k]));
}

proof fn they_agree(board: Board, land: Land, orders: Orders, turns: nat)
    requires
        is_board_of(land, board),
        follow_the_rules(board, orders),
        turns <= orders.len(),
    ensures
        agree(board, land, orders, turns),
    decreases turns,
{
    sizes_match(land, board);
    let play = renamed(board, land, orders);
    if turns == 0 {
        assert forall|i: int| 0 <= i < land.tiles@.len() implies
            (state(play, 0).armies)(i) == armies(board, orders, 0)(#[trigger] land.tiles@[i] as int) by {
            numbers_match(land, board, i);
        }
    } else {
        let turn = (turns - 1) as nat;
        they_agree(board, land, orders, turn);
        let (now, s) = (armies(board, orders, turn), state(play, turn));
        let (after, next) = (armies(board, orders, turns), state(play, turns));
        if orders[turn as int].is_some() {
            an_order_is_legal(board, land, orders, turn);
        }
        assert forall|i: int| 0 <= i < land.tiles@.len() implies (next.armies)(i) == after(#[trigger] land.tiles@[i] as int) by {
            numbers_match(land, board, i);
            assert((s.armies)(i) == now(land.tiles@[i] as int));
        }
        assert forall|tile: int| after(tile) != 0 implies #[trigger] is_numbered(land, tile) by {
            assert(now(tile) != 0 ==> is_numbered(land, tile));
        }
    }
}

/// Sums over the first tiles of a land are sums over the grid.
proof fn sums_agree(land: Land, board: Board, f: spec_fn(int) -> int, n: nat)
    requires
        is_board_of(land, board),
        n <= land.tiles@.len(),
    ensures
        total(|i: int| f(land.tiles@[i] as int), n) == total(first(land, f, n), board.grid.tiles() as nat),
    decreases n,
{
    let tiles = board.grid.tiles() as nat;
    if n == 0 {
        nothing(first(land, f, 0), tiles);
    } else {
        let less = (n - 1) as nat;
        sums_agree(land, board, f, less);
        let tile = land.tiles@[less as int] as int;
        numbers_match(land, board, less as int);
        assert forall|i: int| 0 <= i < less implies #[trigger] land.tiles@[i] != tile by {
            numbers_match(land, board, i);
        }
        change(first(land, f, less), first(land, f, n), tiles, tile);
        assert(first(land, f, less)(tile) == 0);
    }
}

/// A function on the first tiles of a land, and 0 elsewhere.
spec fn first(land: Land, f: spec_fn(int) -> int, n: nat) -> spec_fn(int) -> int {
    |tile: int| if exists|i: int| 0 <= i < n && #[trigger] land.tiles@[i] == tile { f(tile) } else { 0 }
}

proof fn the_play_is_real(board: Board, land: Land, orders: Orders)
    requires
        is_board_of(land, board),
        follow_the_rules(board, orders),
    ensures
        is_play(map_of(land), renamed(board, land, orders)),
        is_real(renamed(board, land, orders)),
{
    let play = renamed(board, land, orders);
    let map = map_of(land);
    sizes_match(land, board);
    assert forall|turn: int| 0 <= turn < play.len() && (#[trigger] play[turn]).is_some() implies
        is_legal(map, state(play, turn as nat), play[turn].unwrap()) && takes_all_or_half(state(play, turn as nat), play[turn].unwrap()) by {
        they_agree(board, land, orders, turn as nat);
        an_order_is_legal(board, land, orders, turn as nat);
    }
}

/// Orders capture as much as a play of the planner's rules.
proof fn they_capture_the_same(board: Board, land: Land, orders: Orders) -> (play: Play)
    requires
        is_board_of(land, board),
        follow_the_rules(board, orders),
    ensures
        is_play(map_of(land), play),
        is_real(play),
        play.len() == orders.len(),
        captures(map_of(land), state(play, play.len()), play.len() as int) == captured_by(board, orders),
{
    let (play, round) = (renamed(board, land, orders), orders.len());
    let map = map_of(land);
    the_play_is_real(board, land, orders);
    sizes_match(land, board);
    they_agree(board, land, orders, round);
    invariants(map, play, round);
    let (s, now) = (state(play, round), armies(board, orders, round));
    let f = has_army(board, now);
    let mine = |i: int| f(land.tiles@[i] as int);
    assert forall|i: int| #![trigger mine(i)] #![trigger captured(s, round as int)(i)] 0 <= i < map.tiles
        implies captured(s, round as int)(i) == mine(i) by {
        numbers_match(land, board, i);
        assert((s.armies)(i) == now(land.tiles@[i] as int));
        assert(i > 0 ==> is_consistent(s, i, round));
    }
    same(captured(s, round as int), mine, map.tiles);
    sums_agree(land, board, f, map.tiles);
    assert(mine =~= |i: int| f(land.tiles@[i] as int));
    let all = first(land, f, map.tiles);
    assert forall|tile: int| #![trigger all(tile)] #![trigger f(tile)] 0 <= tile < board.grid.tiles() implies all(tile) == f(tile) by {
        assert(now(tile) != 0 ==> is_numbered(land, tile));
    }
    same(all, f, board.grid.tiles() as nat);
    play
}

/// Whether no play of the planner's rules captures exactly some tiles.
pub(in crate::opening) open spec fn is_ruled_out(land: Land, round: nat, count: int) -> bool {
    forall|play: Play| #[trigger] is_play(map_of(land), play) && is_real(play) && play.len() == round
        ==> captures(map_of(land), state(play, play.len()), play.len() as int) != count
}

/// Orders capture fewer tiles than there are, and need two turns for each.
pub(in crate::opening) proof fn captures_are_few(board: Board, land: Land, round: nat, count: int)
    requires
        is_sound(land),
        is_land_of(land, board.grid, board.general, board.passable),
        board.is_valid(),
        count >= 0,
        round <= 2 * count + 2 || land.tiles@.len() <= count + 1,
    ensures
        is_most(board, round, count),
{
    reveal(is_board_of);
    assert forall|orders: Orders| #[trigger] follow_the_rules(board, orders) && orders.len() == round
        implies captured_by(board, orders) <= count by {
        let play = they_capture_the_same(board, land, orders);
        let (map, s) = (map_of(land), state(play, round));
        if round == 0 {
            nothing(captured(s, 0), map.tiles);
        } else {
            captures_take_time(map, play, round, round);
        }
        invariants(map, play, round);
        let others = |x: int| if x == 0 { 0int } else { 1 };
        ones(map.tiles);
        change(|x: int| 1int, others, map.tiles, 0);
        smaller(captured(s, round as int), others, map.tiles);
    }
}

/// If a count is ruled out, one less is the most.
pub(in crate::opening) proof fn one_less_is_most(board: Board, land: Land, round: nat, count: int)
    requires
        is_sound(land),
        is_land_of(land, board.grid, board.general, board.passable),
        board.is_valid(),
        is_most(board, round, count),
        is_ruled_out(land, round, count),
    ensures
        is_most(board, round, count - 1),
{
    reveal(is_board_of);
    assert forall|orders: Orders| #[trigger] follow_the_rules(board, orders) && orders.len() == round
        implies captured_by(board, orders) <= count - 1 by {
        let play = they_capture_the_same(board, land, orders);
    }
}

// Checking moves.

/// Whether orders follow the rules and make the first moves of a list.
pub(in crate::opening) open spec fn are_so_far(board: Board, orders: Orders, moves: Seq<OpeningMove>, next: int) -> bool {
    &&& 0 <= next <= moves.len()
    &&& follow_the_rules(board, orders)
    &&& forall|i: int| 0 <= i < next ==> (#[trigger] moves[i]).turn < orders.len() && orders[moves[i].turn as int] == Some(moves[i])
    &&& forall|turn: int| 0 <= turn < orders.len() && (#[trigger] orders[turn]).is_some() ==> moves.contains(orders[turn].unwrap())
}

pub(in crate::opening) open spec fn has_armies(board: Board, orders: Orders, there: Seq<usize>) -> bool {
    forall|tile: int| 0 <= tile < there.len() ==> (#[trigger] there[tile]) == armies(board, orders, orders.len())(tile)
}

/// Later orders do not change the armies of earlier turns.
proof fn the_past_stays(board: Board, before: Orders, orders: Orders, turns: nat)
    requires
        turns <= before.len() < orders.len(),
        orders.take(before.len() as int) =~= before,
    ensures
        armies(board, orders, turns) == armies(board, before, turns),
    decreases turns,
{
    if turns > 0 {
        the_past_stays(board, before, orders, (turns - 1) as nat);
        assert(orders.take(before.len() as int)[turns - 1] == orders[turns - 1]);
    }
}

/// What a turn leaves on a tile.
pub(in crate::opening) open spec fn after_turn(board: Board, turn: nat, order: Option<OpeningMove>, old: Seq<usize>, tile: int) -> int {
    let moved = match order {
        None => old[tile] as int,
        Some(order) => {
            let moved = moving(old[order.start as int] as int, order.half);
            old[tile] - (if tile == order.start { moved } else { 0 }) + if tile == order.end { moved } else { 0 }
        },
    };
    moved + if tile == board.general && turn % 2 == 1 { 1int } else { 0 }
}

pub(in crate::opening) proof fn one_more_turn(
    board: Board, before: Orders, orders: Orders, moves: Seq<OpeningMove>, next: int, old: Seq<usize>, there: Seq<usize>,
)
    requires
        board.is_valid(),
        old.len() == there.len() == board.passable.len(),
        has_armies(board, before, old),
        orders.len() == before.len() + 1,
        orders == before.push(orders.last()),
        match orders.last() {
            None => are_so_far(board, before, moves, next),
            Some(order) => {
                &&& are_so_far(board, before, moves, next - 1)
                &&& next <= moves.len() && moves[next - 1] == order && order.turn == before.len()
                &&& order.start < old.len() && order.end < old.len()
                &&& board.grid.is_near(order.start as int, order.end as int)
                &&& board.passable[order.end as int] || order.end == board.general
                &&& old[order.start as int] >= 2
            },
        },
        forall|tile: int| 0 <= tile < there.len() ==> (#[trigger] there[tile]) == after_turn(board, before.len(), orders.last(), old, tile),
    ensures
        are_so_far(board, orders, moves, next),
        has_armies(board, orders, there),
{
    let turn = before.len();
    assert(orders.take(turn as int) =~= before);
    armies_go_on(board, before, orders, old, there);
    if let Some(order) = orders.last() {
        assert(old[order.start as int] == armies(board, before, turn)(order.start as int));
        assert(is_allowed(board, armies(board, before, turn), order));
    }
    one_more_order(board, before, orders);
    assert forall|t: int| 0 <= t < orders.len() && (#[trigger] orders[t]).is_some() implies moves.contains(orders[t].unwrap()) by {
        if t < turn {
            assert(before[t] == orders[t]);
        } else {
            assert(moves[next - 1] == orders[t].unwrap());
        }
    }
    assert forall|i: int| 0 <= i < next implies (#[trigger] moves[i]).turn < orders.len() && orders[moves[i].turn as int] == Some(moves[i]) by {
        if orders.last().is_none() || i < next - 1 {
            assert(before[moves[i].turn as int] == Some(moves[i]));
        }
    }
}

proof fn armies_go_on(board: Board, before: Orders, orders: Orders, old: Seq<usize>, there: Seq<usize>)
    requires
        old.len() == there.len(),
        has_armies(board, before, old),
        orders.len() == before.len() + 1,
        orders.take(before.len() as int) =~= before,
        orders.last().is_some() ==> orders.last().unwrap().start < old.len(),
        forall|tile: int| 0 <= tile < there.len() ==> (#[trigger] there[tile]) == after_turn(board, before.len(), orders.last(), old, tile),
    ensures
        has_armies(board, orders, there),
{
    let turn = before.len();
    the_past_stays(board, before, orders, turn);
    let now = armies(board, before, turn);
    assert forall|tile: int| 0 <= tile < there.len() implies (#[trigger] there[tile]) == armies(board, orders, orders.len())(tile) by {
        assert(old[tile] == now(tile));
        if let Some(order) = orders.last() {
            assert(old[order.start as int] == now(order.start as int));
        }
    }
}

proof fn one_more_order(board: Board, before: Orders, orders: Orders)
    requires
        follow_the_rules(board, before),
        orders.len() == before.len() + 1,
        orders.take(before.len() as int) =~= before,
        orders.last().is_some() ==> is_allowed(board, armies(board, before, before.len()), orders.last().unwrap()),
    ensures
        follow_the_rules(board, orders),
{
    assert forall|t: int| 0 <= t < orders.len() && (#[trigger] orders[t]).is_some()
        implies is_allowed(board, armies(board, orders, t as nat), orders[t].unwrap()) by {
        the_past_stays(board, before, orders, t as nat);
        if t < before.len() {
            assert(orders.take(before.len() as int)[t] == orders[t]);
        }
    }
}

pub(in crate::opening) proof fn they_do_capture(board: Board, orders: Orders, moves: Seq<OpeningMove>)
    requires
        are_so_far(board, orders, moves, moves.len() as int),
    ensures
        do_capture(board, orders.len(), moves, captured_by(board, orders)),
{
    assert(are_orders(orders, moves));
}

/// Waiting for the whole round captures nothing.
pub(in crate::opening) proof fn waiting_captures_nothing(board: Board, round: nat)
    requires board.is_valid(),
    ensures do_capture(board, round, Seq::empty(), 0),
{
    let orders: Orders = Seq::new(round, |turn: int| None);
    waiting_moves_nothing(board, orders, round);
    nothing(has_army(board, armies(board, orders, round)), board.grid.tiles() as nat);
    assert(follow_the_rules(board, orders));
}

proof fn waiting_moves_nothing(board: Board, orders: Orders, turns: nat)
    requires
        turns <= orders.len(),
        forall|turn: int| 0 <= turn < orders.len() ==> (#[trigger] orders[turn]).is_none(),
    ensures
        forall|tile: int| tile != board.general ==> #[trigger] armies(board, orders, turns)(tile) == 0,
    decreases turns,
{
    if turns > 0 {
        waiting_moves_nothing(board, orders, (turns - 1) as nat);
        assert(orders[turns - 1].is_none());
        let before = armies(board, orders, (turns - 1) as nat);
        assert forall|tile: int| tile != board.general implies #[trigger] armies(board, orders, turns)(tile) == 0 by {
            assert(before(tile) == 0);
        }
    }
}

} // verus!
