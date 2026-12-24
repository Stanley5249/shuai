//! Proves that no plan captures enough tiles.
//!
//! The bound of all plans is often too high, because it lets waves disagree about who
//! captures a tile. So the proof splits the plans in two by the wave that captures one
//! tile, until every part has a bound below 0. Only its prices give a plan a value here,
//! and no plan that exists ends below 0.

#[cfg(verus_only)]
use {
    super::bound::{plays::*, proof::is_sound},
    super::proof::{Play, captures, is_play, state},
    vstd::prelude::*,
};

use super::bound::{AGAIN, Bound, MOST_VALUE, Node, Prices, STAGES, Usage};
use super::land::Land;
use super::wave::Target;

/// How often to change the prices for all plans, and for each part of them.
const TRIES: usize = 60;
#[cfg_attr(verus_only, verus_verify)]
const TRIES_OF_PART: usize = 18;
/// How much to change them at first.
const STEP: i64 = MOST_VALUE / 16;
const STEP_OF_PART: i64 = MOST_VALUE / 256;
/// Tries without a better bound before the prices change in smaller steps.
const PATIENCE: usize = 6;

/// Returns whether it can prove that no play captures as many tiles as the target.
///
/// It looks at up to `parts` parts of the plans, and takes them off the number. Good
/// `prices` make it faster.
#[cfg_attr(verus_only, verus_spec(is_impossible =>
    requires
        is_sound(*land),
        target.is_possible(),
    ensures
        is_impossible ==> forall|play: Play| #[trigger] is_play(map_of(*land), play) && play.len() == target.round
            ==> captures(map_of(*land), state(play, play.len()), play.len() as int) != target.captures,
))]
pub(super) fn is_impossible(
    land: &Land,
    target: Target,
    prices: Prices,
    parts: &mut usize,
) -> bool {
    let mut node = Node::all(vec![[0; STAGES]; land.sides.len()]);
    node.take(prices);
    proof! {
        assert forall|play: Play| #[trigger] is_play(map_of(*land), play) && play.len() == target.round
            && captures(map_of(*land), state(play, play.len()), play.len() as int) == target.captures
            implies is_plan(*land, target, node, play) by {
            all_are_allowed(*land, target, node, play);
        }
    }
    refute(land, target, node, parts)
}

/// Returns whether it can prove that a node has no plan.
#[cfg_attr(verus_only, verus_spec(is_refuted =>
    requires
        is_sound(*land),
        target.is_possible(),
        all.is_for(*land),
        forall|x: int| 0 <= x < all.first@.len() ==> #[trigger] all.first@[x] <= STAGES,
    ensures
        is_refuted ==> forall|play: Play| !#[trigger] is_plan(*land, target, all, play),
        *final(parts) <= *old(parts),
    decreases *old(parts),
))]
fn refute(land: &Land, target: Target, all: Node, parts: &mut usize) -> bool {
    if *parts == 0 {
        return false;
    }
    *parts -= 1;
    let mut node = all;
    let tiles = land.sides.len();
    let worthless: Vec<i64> = vec![0; tiles];
    let mut guide = Guide::of_part(&node.prices);
    #[cfg_attr(verus_only, verus_spec(
        invariant
            is_sound(*land),
            target.is_possible(),
            node.is_for(*land),
            tiles == land.sides@.len(),
            worthless@.len() == tiles,
            forall|x: int| 0 <= x < tiles ==> #[trigger] worthless@[x] == 0,
            node.first == all.first,
            node.last == all.last,
            *parts < *old(parts),
    ))]
    for _ in 0..TRIES_OF_PART {
        let bound = Bound::new(land, target, &worthless, &node);
        if bound.value() < 0 {
            proof! {
                assert forall|play: Play| !#[trigger] is_plan(*land, target, all, play) by {
                    if is_plan(*land, target, all, play) {
                        no_play_is_below_zero(bound, *land, target, node, worthless@, play);
                    }
                }
            }
            return true;
        }
        node.take(guide.adjust(&bound, &node));
    }
    let (prices, tile) = guide.split(&node);
    node.take(prices);
    match tile {
        Some(tile) if tile < tiles && node.first[tile] < STAGES => {
            let mut later = node.clone();
            later.first[tile] = node.first[tile] + 1;
            node.last[tile] = node.first[tile];
            proof! {
                assert forall|play: Play| #[trigger] is_plan(*land, target, all, play)
                    implies is_plan(*land, target, later, play) || is_plan(*land, target, node, play) by {
                    let s = state(play, play.len());
                    if captor_stage(map_of(*land), s, tile as int, play.len()) <= all.first@[tile as int] {
                        assert(is_plan(*land, target, node, play));
                    } else {
                        assert(is_plan(*land, target, later, play));
                    }
                }
            }
            refute(land, target, later, parts) && refute(land, target, node, parts)
        }
        // Only better prices can help now.
        _ => {
            proof! {
                assert forall|play: Play| #[trigger] is_plan(*land, target, all, play)
                    implies is_plan(*land, target, node, play) by {}
            }
            refute(land, target, node, parts)
        }
    }
}

/// Returns prices for all plans that bring their bound close to `enough`.
pub(super) fn good_prices(land: &Land, target: Target, values: &[i64], enough: i64) -> Prices {
    let mut node = Node::all(vec![[0; STAGES]; land.sides.len()]);
    // Without values, far tiles cost less because fewer waves want them.
    let distances = &land.distances;
    let far = distances[target.captures];
    let farthest = distances[distances.len() - 1].min(target.largest_wave());
    let unit = MOST_VALUE / i64::try_from(farthest).expect("a wave is short");
    for (prices, &distance) in node.prices.iter_mut().zip(distances).skip(1) {
        prices[AGAIN] =
            unit * i64::try_from(far.saturating_sub(distance)).expect("a wave is short");
    }
    let mut guide = Guide::new(&node.prices, STEP);
    for _ in 0..TRIES {
        let bound = Bound::new(land, target, values, &node);
        node.prices = guide.adjust(&bound, &node);
        if guide.best.0 <= enough {
            break;
        }
    }
    guide.best.1
}

/// Looks for good prices and for the tile to split on. A proof does not depend on its
/// advice, except for how long it takes.
#[cfg_attr(verus_only, verus_verify(external_body))]
struct Guide {
    /// How much to change the prices.
    step: i64,
    stale: usize,
    best: (i64, Prices),
    /// How often the best plans broke a rule on each tile.
    faults: Vec<i64>,
    /// How often they used each tile in its first stage, and in others.
    uses: Vec<(i64, i64)>,
}

#[cfg_attr(verus_only, verus_verify)]
impl Guide {
    #[cfg_attr(verus_only, verus_verify(external_body))]
    fn new(prices: &Prices, step: i64) -> Self {
        Self {
            step,
            stale: 0,
            best: (i64::MAX, prices.clone()),
            faults: vec![0; prices.len()],
            uses: vec![(0, 0); prices.len()],
        }
    }

    #[cfg_attr(verus_only, verus_verify(external_body))]
    fn of_part(prices: &Prices) -> Self {
        Self::new(prices, STEP_OF_PART)
    }

    /// Raises the price of what the best plan does wrong.
    #[cfg_attr(verus_only, verus_verify(external_body))]
    fn adjust(&mut self, bound: &Bound, node: &Node) -> Prices {
        let mut node = node.clone();
        let value = bound.value();
        self.stale += 1;
        if value < self.best.0 {
            self.best = (value, node.prices.clone());
            self.stale = 0;
        }
        if self.stale == PATIENCE {
            self.stale = 0;
            self.step = (self.step / 2).max(1);
            node.prices.clone_from(&self.best.1);
        }
        let Usage { captures, passes } = bound.usage();
        for tile in 1..self.faults.len() {
            let total: i64 = captures.iter().map(|stage| stage[tile]).sum();
            self.faults[tile] += (total - 1).max(0);
            node.prices[tile][AGAIN] += self.step * (total - 1);
            node.prices[tile][AGAIN] = node.again(tile);
            let mut before = total;
            for stage in 0..AGAIN {
                before -= captures[stage][tile];
                let excess = passes[stage][tile] - before;
                self.faults[tile] += excess.max(0);
                node.prices[tile][stage] += self.step * excess;
                node.prices[tile][stage] = node.toll(stage, tile);
            }
            let first = captures[node.first[tile].min(STAGES - 1)][tile];
            let passes: i64 = passes.iter().map(|stage| stage[tile]).sum();
            self.uses[tile].0 += first;
            self.uses[tile].1 += total + passes - first;
        }
        node.prices
    }

    /// Returns the best prices, and a tile whose first stage to tell from the later ones.
    #[cfg_attr(verus_only, verus_verify(external_body))]
    fn split(self, node: &Node) -> (Prices, Option<usize>) {
        let tile = (1..self.faults.len())
            .filter(|&tile| node.first[tile] < node.last[tile] && self.uses[tile] != (0, 0))
            .max_by_key(|&tile| {
                let (first, others) = self.uses[tile];
                (
                    self.faults[tile],
                    first.min(others),
                    first.max(others),
                    self.faults.len() - tile,
                )
            });
        (self.best.1, tile)
    }
}
