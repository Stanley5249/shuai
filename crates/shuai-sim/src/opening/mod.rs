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
//!
//! `proof.rs` has the proofs behind these rules, and `just prove` checks them.

mod bound;
mod divide;
mod land;
mod moves;
mod prices;
#[cfg(verus_only)]
mod proof;
mod search;
mod settle;
#[cfg(test)]
mod tests;
mod wave;

#[cfg(verus_only)]
use vstd::prelude::*;

use bound::{Bound, STAGES};
use land::Land;
use prices::good_prices;
use search::Search;
use settle::{Answer, settle};
use wave::Target;

use crate::grid::Grid;
use crate::view::{Terrain, View};

/// When every tile gets its first army, which is when the opening ends.
pub const ROUND: usize = 50;
/// How many partial plans to keep of a kind while looking for any plan. The wider
/// search finds the rare plans that the first one misses.
const WIDTHS: [usize; 2] = [5, 50];
/// How many to keep with good prices, which cost more time to find.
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
/// The search may look at `steps` steps of all plans to prove that none captures more. A
/// hundred of them take about a second. The same input always gives the same plan. Cities
/// count as impassable, because they cost more armies than an opening has.
///
/// # Panics
/// Panics if `passable` or `weights` do not have one entry for each tile of `grid`.
#[must_use]
pub fn plan_opening(
    grid: Grid,
    general: usize,
    passable: &[bool],
    weights: Option<&[u16]>,
    steps: usize,
) -> Opening {
    assert_eq!(passable.len(), grid.size(), "every tile needs an entry");
    if let Some(weights) = weights {
        assert_eq!(weights.len(), grid.size(), "every tile needs a weight");
    }
    plan_round(ROUND, grid, general, passable, weights, steps)
}

/// Plans an opening that ends after `round` turns.
fn plan_round(
    round: usize,
    grid: Grid,
    general: usize,
    passable: &[bool],
    weights: Option<&[u16]>,
    mut steps: usize,
) -> Opening {
    assert!(round <= ROUND, "the tables cover no longer round");
    let land = Land::new(grid, general, passable);
    let most = round.saturating_sub(1) / 2;
    let mut is_optimal = true;
    for captures in (1..=most).rev() {
        let target = Target { captures, round };
        if land.tiles.len() <= captures {
            continue;
        }
        let Answer {
            moves,
            is_impossible,
        } = find(&land, target, &mut steps);
        let Some(mut moves) = moves else {
            is_optimal &= is_impossible;
            continue;
        };
        if let Some(weights) = weights {
            moves = improve(&land, target, weights, moves);
        }
        for next in &mut moves {
            (next.start, next.end) = (land.tiles[next.start], land.tiles[next.end]);
        }
        return Opening {
            moves,
            captures,
            is_optimal,
        };
    }
    Opening {
        is_optimal,
        ..Opening::default()
    }
}

/// Looks for any plan with the captures of a target.
fn find(land: &Land, target: Target, steps: &mut usize) -> Answer {
    let found = |moves| Answer {
        moves,
        is_impossible: false,
    };
    // Far tiles lead the search to long waves, which have the most ways to continue.
    let values = scale(
        land.distances
            .iter()
            .map(|&distance| u16::try_from(distance).expect("a round is short")),
    );
    let prices = vec![[0; STAGES]; values.len()];
    let bound = Bound::new(land, target, &values, &prices);
    let mut search = Search::new(land, target, &bound, &values, -1);
    for width in WIDTHS {
        search.sample(width);
        if search.moves.is_some() {
            return found(search.moves);
        }
    }
    if *steps == 0 {
        return found(None);
    }
    let values = vec![0; values.len()];
    let prices = good_prices(land, target, &values, -1);
    let bound = Bound::new(land, target, &values, &prices);
    let mut search = Search::new(land, target, &bound, &values, -1);
    search.sample(WIDEST);
    if search.moves.is_some() {
        return found(search.moves);
    }
    settle(land, target, &bound, steps)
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
