//! Plans the first round: which moves own the best land when it ends.
//!
//! The general sends out waves. Each wave captures some tiles and passes others that
//! earlier waves took. A plan is built from its last wave to its first, in a game where
//! an army can divide in any way. That game allows everything the real one does, so the
//! best plan there is optimal if the real rules can play it.
//!
//! - `land` numbers the tiles and `wave` tells which waves fit into the round.
//! - `bound` tells how much a group of plans can be worth at most.
//! - `prices` makes that bound tight.
//! - `search` finds good plans.
//! - `settle` goes through all plans, and `divide` tells it which ones cannot be played.
//! - `moves` turns waves into moves of the real game.
//! - `replay` plays them once more, to check what they capture.
//!
//! `just prove` checks that `Opening::is_optimal` keeps its promise. `rules.rs` has the
//! promise, in the rules of the game.

mod bound;
mod divide;
mod land;
mod moves;
mod prices;
#[cfg(verus_only)]
pub mod proof;
mod replay;
#[cfg(verus_only)]
pub mod rules;
mod search;
mod settle;
#[cfg(test)]
mod tests;
mod wave;

#[cfg(verus_only)]
use {
    bound::proof::is_sound,
    land::proof::is_land_of,
    rules::{proof::*, *},
    settle::proof::is_made_from,
    vstd::{prelude::*, view::View as _},
};

use bound::{Bound, STAGES};
use land::Land;
use prices::good_prices;
use replay::count_captures;
use search::Search;
use settle::{Answer, settle};
use wave::Target;

use crate::grid::Grid;
use crate::view::{Terrain, View};

/// When every tile gets its first army, which is when the opening ends.
#[cfg_attr(verus_only, verus_verify)]
pub const ROUND: usize = 50;
/// Far more than any map has, so that no sum is too large.
#[cfg_attr(verus_only, verus_verify)]
const MOST_TILES: usize = 0x10_0000;
/// How many partial plans to keep of a kind while looking for any plan. The wider
/// search finds the rare plans that the first one misses.
const WIDTHS: [usize; 2] = [5, 50];
/// How many to keep with good prices, which cost more time to find.
#[cfg_attr(verus_only, verus_verify)]
const WIDEST: usize = 200;

/// One move of an opening.
#[cfg_attr(verus_only, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpeningMove {
    /// The turn to make the move on.
    pub turn: usize,
    /// The tile the army leaves.
    pub start: usize,
    /// The tile the army enters.
    pub end: usize,
    /// Whether half of the army stays, instead of one.
    pub half: bool,
}

/// The moves of the first round, in order.
#[cfg_attr(verus_only, verus_verify)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Opening {
    /// The moves by turn. Turns without a move wait for more armies.
    pub moves: Vec<OpeningMove>,
    /// How many tiles the moves capture, without the general.
    pub captures: usize,
    /// Whether no opening captures more tiles.
    pub is_optimal: bool,
}

impl Opening {
    /// Plans the opening of a view's player, or returns `None` if its general is not in view.
    ///
    /// It takes the best plan that a short search finds, without proving anything.
    #[must_use]
    pub fn for_view(view: &View) -> Option<Self> {
        let general = view.generals[view.player]?;
        let mut passable: Vec<bool> = (view.terrain.iter())
            .map(|terrain| matches!(terrain, Terrain::Empty | Terrain::Fog))
            .collect();
        for &city in &view.cities {
            passable[city] = false;
        }
        Some(plan_opening(view.grid, general, &passable, None, 0))
    }
}

/// Plans an opening from `general` over the tiles that are `passable`.
///
/// The `weights` tell how much each tile is worth. The plan prefers valuable tiles, but
/// no weight makes up for a capture less.
///
/// The search may take `steps` steps through all plans to prove that none captures more,
/// which is about 20 million a second. Nearly all maps need far fewer. The same input
/// always gives the same plan. Cities count as impassable, because they cost more armies
/// than an opening has.
///
/// # Panics
/// Panics if the general is not on the grid, if the grid has more than a million tiles or
/// if `passable` or `weights` do not have one entry for each tile.
#[cfg_attr(verus_only, verus_spec(opening =>
    requires
        board_of(grid, general, passable@).is_valid(),
        weights.is_some() ==> weights.unwrap()@.len() == passable@.len(),
    ensures
        opening.is_optimal ==> is_best(
            board_of(grid, general, passable@), ROUND as nat, opening.moves@, opening.captures as int),
))]
#[must_use]
pub fn plan_opening(
    grid: Grid,
    general: usize,
    passable: &[bool],
    weights: Option<&[u16]>,
    steps: usize,
) -> Opening {
    assert!(grid.size() <= MOST_TILES, "the grid is too large");
    assert!(passable.len() == grid.size(), "every tile needs an entry");
    assert!(general < grid.size(), "the general needs a tile");
    if let Some(weights) = weights {
        assert!(weights.len() == grid.size(), "every tile needs a weight");
    }
    plan_round(ROUND, grid, general, passable, weights, steps)
}

/// Plans an opening that ends after `round` turns.
#[cfg_attr(verus_only, verus_spec(opening =>
    requires
        round <= ROUND,
        board_of(grid, general, passable@).is_valid(),
    ensures
        opening.is_optimal ==> is_best(
            board_of(grid, general, passable@), round as nat, opening.moves@, opening.captures as int),
))]
fn plan_round(
    round: usize,
    grid: Grid,
    general: usize,
    passable: &[bool],
    weights: Option<&[u16]>,
    mut steps: usize,
) -> Opening {
    let land = Land::new(grid, general, passable);
    // Each capture needs an army, and the general makes one in two turns.
    let mut captures = (round.saturating_sub(1) / 2).min(land.tiles.len() - 1);
    let mut is_optimal = true;
    proof_decl! { let ghost board = board_of(grid, general, passable@); }
    proof! { captures_are_few(board, land, round as nat, captures as int); }
    #[cfg_attr(verus_only, verus_spec(
        invariant
            round <= ROUND,
            2 * captures <= round,
            captures > 0 ==> 2 * captures < round,
            board == board_of(grid, general, passable@),
            board.is_valid(),
            is_sound(land),
            is_land_of(land, grid, general as int, passable@),
            is_optimal ==> is_most(board, round as nat, captures as int),
        decreases captures,
    ))]
    while captures > 0 {
        let target = Target { captures, round };
        let answer = find(&land, target, &mut steps);
        if let Some(moves) = answer.moves {
            let moves = place(&land, target, weights, moves);
            let count = count_captures(grid, general, passable, round, &moves);
            return Opening {
                is_optimal: is_optimal && count == Some(captures),
                moves,
                captures,
            };
        }
        proof! {
            if answer.is_impossible && is_optimal {
                one_less_is_most(board, land, round as nat, captures as int);
            }
        }
        is_optimal = is_optimal && answer.is_impossible;
        captures -= 1;
    }
    proof! { waiting_captures_nothing(board, round as nat); }
    let moves: Vec<OpeningMove> = vec![];
    proof! { assert(moves@ =~= Seq::empty()); }
    Opening {
        moves,
        captures,
        is_optimal,
    }
}

/// Looks for any plan with the captures of a target.
#[cfg_attr(verus_only, verus_spec(answer =>
    requires
        is_sound(*land),
        target.is_possible(),
    ensures
        answer.is_impossible ==> is_ruled_out(*land, target.round as nat, target.captures as int),
))]
fn find(land: &Land, target: Target, steps: &mut usize) -> Answer {
    if let Some(moves) = guess(land, target) {
        return Answer {
            moves: Some(moves),
            is_impossible: false,
        };
    }
    if *steps == 0 {
        return Answer {
            moves: None,
            is_impossible: false,
        };
    }
    let values = vec![0; land.sides.len()];
    let mut prices = good_prices(land, target, &values, -1);
    // Any price gives a bound that holds, but every tile needs one.
    prices.resize(land.sides.len(), [0; STAGES]);
    let bound = Bound::new(land, target, &values, &prices);
    if let Some(moves) = sample(land, target, &bound, &values, WIDEST) {
        return Answer {
            moves: Some(moves),
            is_impossible: false,
        };
    }
    proof! { assert(is_made_from(bound, (prices@, values@))); }
    settle(land, target, &bound, steps)
}

/// Looks for any plan without good prices.
#[cfg_attr(verus_only, verus_verify(external_body))]
fn guess(land: &Land, target: Target) -> Option<Vec<OpeningMove>> {
    // Far tiles lead the search to long waves, which have the most ways to continue.
    let values = scale(
        land.distances
            .iter()
            .map(|&distance| u16::try_from(distance).expect("a round is short")),
    );
    let prices = vec![[0; STAGES]; values.len()];
    let bound = Bound::new(land, target, &values, &prices);
    let mut widths = WIDTHS.iter();
    widths.find_map(|&width| sample(land, target, &bound, &values, width))
}

/// Looks for any plan among the best `width` partial ones of each kind.
#[cfg_attr(verus_only, verus_verify(external_body))]
fn sample(
    land: &Land,
    target: Target,
    bound: &Bound,
    values: &[i64],
    width: usize,
) -> Option<Vec<OpeningMove>> {
    let mut search = Search::new(land, target, bound, values, -1);
    search.sample(width);
    search.moves
}

/// Looks for a plan with higher weights, and tells where the moves are on the grid.
#[cfg_attr(verus_only, verus_verify(external_body))]
fn place(
    land: &Land,
    target: Target,
    weights: Option<&[u16]>,
    mut moves: Vec<OpeningMove>,
) -> Vec<OpeningMove> {
    if let Some(weights) = weights {
        moves = improve(land, target, weights, moves);
    }
    for next in &mut moves {
        (next.start, next.end) = (land.tiles[next.start], land.tiles[next.end]);
    }
    moves
}

/// Looks for a plan with higher weights.
fn improve(
    land: &Land,
    target: Target,
    weights: &[u16],
    moves: Vec<OpeningMove>,
) -> Vec<OpeningMove> {
    let values = scale(land.tiles.iter().map(|&tile| weights[tile]));
    let mut captured: Vec<usize> = moves.iter().map(|next| next.end).collect();
    captured.sort_unstable();
    captured.dedup();
    let value = captured.iter().map(|&tile| values[tile]).sum();
    let prices = good_prices(land, target, &values, value);
    let bound = Bound::new(land, target, &values, &prices);
    let mut search = Search::new(land, target, &bound, &values, value);
    search.moves = Some(moves);
    search.sample(WIDEST);
    search.moves.expect("the first plan stays")
}

/// Spreads weights over the range that the bound works with.
fn scale(weights: impl Iterator<Item = u16> + Clone) -> Vec<i64> {
    let most = weights.clone().max().unwrap_or(0).max(1);
    let factor = bound::MOST_VALUE / i64::from(most);
    weights.map(|weight| i64::from(weight) * factor).collect()
}
