//! Looks for prices that bring the bound of all plans down. Nothing has to prove them,
//! because every price gives a bound that holds.

#[cfg(verus_only)]
use vstd::prelude::*;

use super::bound::{AGAIN, Bound, MOST_VALUE, Prices, STAGES, Usage, again, toll};
use super::land::Land;
use super::wave::Target;

/// How often to change the prices.
const TRIES: usize = 60;
/// How much to change them at first.
const STEP: i64 = MOST_VALUE / 16;
/// Tries without a better bound before the prices change in smaller steps.
const PATIENCE: usize = 6;

/// Returns prices for all plans that bring their bound close to `enough`.
#[cfg_attr(verus_only, verus_verify(external_body))]
pub(super) fn good_prices(land: &Land, target: Target, values: &[i64], enough: i64) -> Prices {
    let mut prices: Prices = vec![[0; STAGES]; land.sides.len()];
    // Without values, far tiles cost less because fewer waves want them.
    let distances = &land.distances;
    let far = distances[target.captures];
    let farthest = distances[distances.len() - 1].min(target.largest_wave());
    let unit = MOST_VALUE / i64::try_from(farthest).expect("a wave is short");
    for (prices, &distance) in prices.iter_mut().zip(distances).skip(1) {
        prices[AGAIN] =
            unit * i64::try_from(far.saturating_sub(distance)).expect("a wave is short");
    }
    let mut guide = Guide::new(&prices);
    for _ in 0..TRIES {
        let bound = Bound::new(land, target, values, &prices);
        guide.adjust(&bound, &mut prices);
        if guide.best.0 <= enough {
            break;
        }
    }
    guide.best.1
}

struct Guide {
    /// How much to change the prices.
    step: i64,
    stale: usize,
    best: (i64, Prices),
}

impl Guide {
    fn new(prices: &Prices) -> Self {
        Self {
            step: STEP,
            stale: 0,
            best: (i64::MAX, prices.clone()),
        }
    }

    /// Raises the price of what the best plan does wrong.
    fn adjust(&mut self, bound: &Bound, prices: &mut Prices) {
        let value = bound.value();
        self.stale += 1;
        if value < self.best.0 {
            self.best = (value, prices.clone());
            self.stale = 0;
        }
        if self.stale == PATIENCE {
            self.stale = 0;
            self.step = (self.step / 2).max(1);
            prices.clone_from(&self.best.1);
        }
        let Usage { captures, passes } = bound.usage();
        for (tile, prices) in prices.iter_mut().enumerate().skip(1) {
            let total: i64 = captures.iter().map(|stage| stage[tile]).sum();
            prices[AGAIN] = again(prices) + self.step * (total - 1);
            prices[AGAIN] = again(prices);
            let mut before = total;
            for stage in 0..AGAIN {
                before -= captures[stage][tile];
                let excess = passes[stage][tile] - before;
                prices[stage] = toll(prices, stage) + self.step * excess;
                prices[stage] = toll(prices, stage);
            }
        }
    }
}
