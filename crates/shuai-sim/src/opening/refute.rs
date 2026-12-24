//! Proves that no plan captures enough tiles.
//!
//! The bound of all plans is often too high, because it lets waves disagree about who
//! captures a tile. So the proof splits the plans in two by the wave that captures one
//! tile, until every part has a bound below 0. Only its prices give a plan a value here,
//! and no plan that exists ends below 0.

use super::bound::{AGAIN, Bound, MOST_VALUE, Node, Prices, STAGES, Usage};
use super::land::Land;
use super::wave::Target;

/// How often to change the prices for all plans, and for each part of them.
const TRIES: [usize; 2] = [60, 18];
/// How much to change them at first.
const STEPS: [i64; 2] = [MOST_VALUE / 16, MOST_VALUE / 256];
/// Tries without a better bound before the prices change in smaller steps.
const PATIENCE: usize = 6;

/// Returns whether it can prove that a node has no plan.
///
/// It looks at up to `parts` parts of the plans, and takes them off the number.
pub(super) fn refute(land: &Land, target: Target, mut node: Node, parts: &mut usize) -> bool {
    if *parts == 0 {
        return false;
    }
    *parts -= 1;
    let worthless = vec![0; land.tiles.len()];
    let mut guide = Guide::new(&node.prices, STEPS[1]);
    for _ in 0..TRIES[1] {
        let bound = Bound::new(land, target, &worthless, &node);
        if bound.value() < 0 {
            return true;
        }
        guide.adjust(&bound, &mut node);
    }
    let tile = guide.split(&node);
    node.prices = guide.best.1;
    let Some(tile) = tile else {
        // Only better prices can help now.
        return refute(land, target, node, parts);
    };
    let first = node.first[tile];
    let mut later = node.clone();
    node.last[tile] = first;
    later.first[tile] = first + 1;
    refute(land, target, later, parts) && refute(land, target, node, parts)
}

/// Returns all plans, with prices that bring their bound close to `enough`.
pub(super) fn all_plans(land: &Land, target: Target, values: &[i64], enough: i64) -> Node {
    let mut node = Node::root(land);
    // Without values, far tiles cost less because fewer waves want them.
    let distances = &land.distances;
    let far = distances[target.captures];
    let farthest = distances[distances.len() - 1].min(target.largest_wave());
    let unit = MOST_VALUE / i64::try_from(farthest).expect("a wave is short");
    for (prices, &distance) in node.prices.iter_mut().zip(distances).skip(1) {
        prices[AGAIN] =
            unit * i64::try_from(far.saturating_sub(distance)).expect("a wave is short");
    }
    let mut guide = Guide::new(&node.prices, STEPS[0]);
    for _ in 0..TRIES[0] {
        let bound = Bound::new(land, target, values, &node);
        guide.adjust(&bound, &mut node);
        if guide.best.0 <= enough {
            break;
        }
    }
    node.prices = guide.best.1;
    node
}

/// Looks for good prices and for the tile to split on. A proof does not depend on its
/// advice, except for how long it takes.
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

impl Guide {
    fn new(prices: &Prices, step: i64) -> Self {
        Self {
            step,
            stale: 0,
            best: (i64::MAX, prices.clone()),
            faults: vec![0; prices.len()],
            uses: vec![(0, 0); prices.len()],
        }
    }

    /// Raises the price of what the best plan does wrong.
    fn adjust(&mut self, bound: &Bound, node: &mut Node) {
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
    }

    /// Picks a tile whose first stage to tell from the later ones.
    fn split(&self, node: &Node) -> Option<usize> {
        (1..self.faults.len())
            .filter(|&tile| node.first[tile] < node.last[tile] && self.uses[tile] != (0, 0))
            .max_by_key(|&tile| {
                let (first, others) = self.uses[tile];
                (
                    self.faults[tile],
                    first.min(others),
                    first.max(others),
                    self.faults.len() - tile,
                )
            })
    }
}
