//! What the planner promises, in the rules of the game. Only `just prove` reads this.
//!
//! [`is_best`] is the promise behind `Opening::is_optimal`. It only talks about armies on
//! a grid, so it does not depend on how the planner works.

pub(super) mod proof;

use super::OpeningMove;
use super::proof::total;
use crate::grid::Grid;
use vstd::prelude::*;

verus! {

/// A map with one general and tiles that it may capture.
pub struct Board {
    pub grid: Grid,
    pub general: int,
    pub passable: Seq<bool>,
}

impl Board {
    pub open spec fn is_valid(self) -> bool {
        0 <= self.general < self.passable.len() == self.grid.tiles() <= 0x10_0000
    }
}

pub open spec fn board_of(grid: Grid, general: usize, passable: Seq<bool>) -> Board {
    Board { grid, general: general as int, passable }
}

/// What to do on each turn. `None` waits.
pub type Orders = Seq<Option<OpeningMove>>;

/// How many armies move: half of them, or all but one.
pub open spec fn moving(army: int, half: bool) -> int {
    if half { army / 2 } else { army - 1 }
}

/// The armies on each tile after some turns.
pub open spec fn armies(board: Board, orders: Orders, turns: nat) -> spec_fn(int) -> int
    decreases turns,
{
    if turns == 0 {
        |tile: int| if tile == board.general { 1 } else { 0 }
    } else {
        let turn = turns - 1;
        let before = armies(board, orders, turn as nat);
        let moved = match orders[turn] {
            None => before,
            Some(order) => after_move(before, order),
        };
        // The general makes an army on every other turn.
        |tile: int| moved(tile) + if tile == board.general && turn % 2 == 1 { 1int } else { 0 }
    }
}

pub open spec fn after_move(before: spec_fn(int) -> int, order: OpeningMove) -> spec_fn(int) -> int {
    let moved = moving(before(order.start as int), order.half);
    |tile: int| before(tile) - (if tile == order.start { moved } else { 0 }) + if tile == order.end { moved } else { 0 }
}

/// Whether an army can move to a tile next to it. One has to stay behind.
pub open spec fn is_allowed(board: Board, armies: spec_fn(int) -> int, order: OpeningMove) -> bool {
    &&& board.grid.is_near(order.start as int, order.end as int)
    &&& board.passable[order.end as int] || order.end == board.general
    &&& armies(order.start as int) >= 2
}

/// Whether every order is allowed when it is its turn.
pub open spec fn follow_the_rules(board: Board, orders: Orders) -> bool {
    forall|turn: int| 0 <= turn < orders.len() && (#[trigger] orders[turn]).is_some()
        ==> is_allowed(board, armies(board, orders, turn as nat), orders[turn].unwrap())
}

/// How many tiles have armies after all orders, without the general.
pub open spec fn captured_by(board: Board, orders: Orders) -> int {
    total(has_army(board, armies(board, orders, orders.len())), board.grid.tiles() as nat)
}

pub open spec fn has_army(board: Board, armies: spec_fn(int) -> int) -> spec_fn(int) -> int {
    |tile: int| if tile != board.general && armies(tile) > 0 { 1int } else { 0 }
}

/// Whether orders make some moves on their turns, and nothing else.
pub open spec fn are_orders(orders: Orders, moves: Seq<OpeningMove>) -> bool {
    &&& forall|i: int| 0 <= i < moves.len() ==> (#[trigger] moves[i]).turn < orders.len() && orders[moves[i].turn as int] == Some(moves[i])
    &&& forall|turn: int| 0 <= turn < orders.len() && (#[trigger] orders[turn]).is_some() ==> moves.contains(orders[turn].unwrap())
}

/// Whether moves follow the rules and capture some tiles by the end of a round.
pub open spec fn do_capture(board: Board, round: nat, moves: Seq<OpeningMove>, captures: int) -> bool {
    exists|orders: Orders| #[trigger] follow_the_rules(board, orders) && orders.len() == round && are_orders(orders, moves)
        && captured_by(board, orders) == captures
}

/// Whether no orders at all capture more tiles than some.
pub open spec fn is_most(board: Board, round: nat, captures: int) -> bool {
    forall|orders: Orders| #[trigger] follow_the_rules(board, orders) && orders.len() == round ==> captured_by(board, orders) <= captures
}

/// Whether moves capture as many tiles as they claim, and no others capture more.
pub open spec fn is_best(board: Board, round: nat, moves: Seq<OpeningMove>, captures: int) -> bool {
    do_capture(board, round, moves, captures) && is_most(board, round, captures)
}

} // verus!
