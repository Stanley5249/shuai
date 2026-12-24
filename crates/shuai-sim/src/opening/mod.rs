//! Plans the first round: which moves own the best land when it ends.
//!
//! The general sends out waves. Each wave captures some tiles and passes others that
//! earlier waves took. A plan is built from its last wave to its first, in a game where
//! an army can divide in any way. That game allows everything the real one does, so the
//! best plan there is optimal if the real rules can play it.
//!
//! - `land` numbers the tiles and `wave` tells which waves fit into the round.
//! - `bound` tells how much a partial plan can still be worth.
//! - `search` finds good plans and proves that nothing beats them.
//! - `moves` turns waves into moves of the real game.
//!
//! `proof.rs` has the proofs behind these rules, and `just prove` checks them.

mod bound;
mod land;
mod moves;
#[cfg(verus_only)]
mod proof;
mod search;
#[cfg(test)]
mod tests;
mod wave;

use bound::Bound;
use land::Land;
use search::Search;
use wave::Target;

use crate::grid::Grid;
use crate::view::{Terrain, View};

/// When every tile gets its first army, which is when the opening ends.
pub const ROUND: usize = 50;
/// How many partial plans to keep of a kind while looking for any plan. The wider
/// search finds the rare plans that the first one misses.
const WIDTHS: [usize; 2] = [5, 50];

/// One move of an opening.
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
    /// Whether no opening is better. An opening with more captures is always better, and
    /// weights decide between those with equally many.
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
/// The `weights` tell how much each tile is worth. Only their differences matter, because
/// no weight makes up for a capture less.
///
/// The search may enter `steps` tiles to prove its plan, or to find a better one. A
/// million of them take about a second. The same input always gives the same plan. Cities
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
    let most = round.saturating_sub(1) / 2;
    let mut is_optimal = true;
    for captures in (1..=most).rev() {
        let target = Target { captures, round };
        let land = Land::new(grid, general, passable, target.largest_wave());
        if land.tiles.len() <= captures {
            continue;
        }
        let (moves, is_proved) = find(&land, target, &mut steps);
        is_optimal &= is_proved;
        let Some(mut moves) = moves else {
            continue;
        };
        if let Some(weights) = weights {
            let is_best;
            (moves, is_best) = improve(&land, target, weights, moves, steps);
            is_optimal &= is_best;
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

/// Looks for any plan, and returns it with whether that settles if there is one.
fn find(land: &Land, target: Target, steps: &mut usize) -> (Option<Vec<OpeningMove>>, bool) {
    // Far tiles lead the search to long waves, which have the most ways to continue.
    let values = scale(
        land.distances
            .iter()
            .map(|&distance| u16::try_from(distance).expect("a round is short")),
    );
    let least = least_value(&values, target);
    let bound = Bound::new(land, target, &values);
    let mut search = Search::new(land, target, &bound, &values, least);
    for width in WIDTHS {
        search.sample(width);
        if search.moves.is_some() {
            return (search.moves, true);
        }
    }
    if *steps == 0 {
        return (None, false);
    }
    let bound = bound.lower(&values, least);
    let mut search = Search::new(land, target, &bound, &values, least);
    search.steps = *steps;
    let is_proved = search.exhaust(true) && search.unplayable.is_none();
    *steps = search.steps;
    let is_found = search.moves.is_some();
    (search.moves, is_proved || is_found)
}

/// Looks for the plan with the highest weights, and returns it with whether it is.
fn improve(
    land: &Land,
    target: Target,
    weights: &[u16],
    moves: Vec<OpeningMove>,
    steps: usize,
) -> (Vec<OpeningMove>, bool) {
    let values = scale(land.tiles.iter().map(|&tile| weights[tile]));
    let mut captured: Vec<usize> = moves.iter().map(|next| next.end).collect();
    captured.sort_unstable();
    captured.dedup();
    let value = captured.iter().map(|&tile| values[tile]).sum();
    let bound = Bound::new(land, target, &values).lower(&values, value);
    let mut search = Search::new(land, target, &bound, &values, value);
    search.moves = Some(moves);
    search.sample(WIDTHS[0]);
    search.steps = steps;
    let is_best = search.close_in();
    (search.moves.expect("the first plan stays"), is_best)
}

/// Spreads weights over the range that the bound works with.
fn scale(weights: impl Iterator<Item = u16> + Clone) -> Vec<i64> {
    let most = weights.clone().max().unwrap_or(0).max(1);
    let factor = bound::MOST_VALUE / i64::from(most);
    weights.map(|weight| i64::from(weight) * factor).collect()
}

/// Returns a value that every plan exceeds.
fn least_value(values: &[i64], target: Target) -> i64 {
    let mut values = values[1..].to_vec();
    values.sort_unstable();
    values[..target.captures].iter().sum::<i64>() - 1
}
