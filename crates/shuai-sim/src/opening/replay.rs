//! Plays moves by the rules of the game, to check what a plan really captures.

#![expect(clippy::needless_range_loop, reason = "the proofs talk about indices")]

use super::OpeningMove;
use crate::grid::Grid;

#[cfg(verus_only)]
use {
    super::proof::total,
    super::rules::{proof::*, *},
    vstd::prelude::*,
};

/// Returns how many tiles some moves capture, or `None` if the rules do not allow them.
#[cfg_attr(verus_only, verus_spec(count =>
    requires
        board_of(grid, general, passable@).is_valid(),
    ensures
        count.is_some() ==> do_capture(board_of(grid, general, passable@), round as nat, moves@, count.unwrap() as int),
))]
pub(super) fn count_captures(
    grid: Grid,
    general: usize,
    passable: &[bool],
    round: usize,
    moves: &[OpeningMove],
) -> Option<usize> {
    let mut there: Vec<usize> = vec![0; passable.len()];
    there[general] = 1;
    let mut next = 0;
    proof_decl! {
        let ghost board = board_of(grid, general, passable@);
        let ghost mut orders: Orders = Seq::empty();
    }
    #[cfg_attr(verus_only, verus_spec(
        invariant
            board == board_of(grid, general, passable@),
            board.is_valid(),
            there@.len() == passable@.len(),
            orders.len() == turn,
            are_so_far(board, orders, moves@, next as int),
            has_armies(board, orders, there@),
    ))]
    for turn in 0..round {
        proof_decl! { let ghost before = orders; let ghost old = there@; }
        proof! {
            let is_next = next < moves@.len() && moves@[next as int].turn == turn;
            orders = orders.push(if is_next { Some(moves@[next as int]) } else { None });
        }
        if next < moves.len() && moves[next].turn == turn {
            let OpeningMove {
                start, end, half, ..
            } = moves[next];
            if !is_near(grid, start, end) || !(passable[end] || end == general) || there[start] < 2
            {
                return None;
            }
            let leaving = if half {
                there[start] / 2
            } else {
                there[start] - 1
            };
            there[start] -= leaving;
            there[end] = there[end].checked_add(leaving)?;
            next += 1;
        }
        if turn % 2 == 1 {
            there[general] = there[general].checked_add(1)?;
        }
        proof! { one_more_turn(board, before, orders, moves@, next as int, old, there@); }
    }
    if next < moves.len() {
        return None;
    }
    let mut count = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            there@.len() == passable@.len(),
            board == board_of(grid, general, passable@),
            has_armies(board, orders, there@),
            count <= tile,
            count == total(has_army(board, armies(board, orders, orders.len())), tile as nat),
    ))]
    for tile in 0..there.len() {
        if tile != general && there[tile] > 0 {
            count += 1;
        }
    }
    proof! { they_do_capture(board, orders, moves@); }
    Some(count)
}

/// Returns whether two tiles share an edge.
#[cfg_attr(verus_only, verus_spec(is_near =>
    requires
        grid.tiles() <= 0x10_0000,
    ensures
        is_near ==> grid.is_near(a as int, b as int),
))]
fn is_near(grid: Grid, a: usize, b: usize) -> bool {
    if a >= grid.size() {
        return false;
    }
    let sides = grid.sides(a);
    #[cfg_attr(verus_only, verus_spec(
        invariant
            forall|k: int| 0 <= k < 4 && (#[trigger] sides@[k]).is_some() ==> grid.is_near(a as int, sides@[k].unwrap() as int),
    ))]
    for index in 0..4 {
        if sides[index] == Some(b) {
            return true;
        }
    }
    false
}
