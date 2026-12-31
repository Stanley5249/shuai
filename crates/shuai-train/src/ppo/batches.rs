//! Chooses the decisions to learn from, and their order.

use fastrand::Rng;
use parquet_derive::ParquetRecordWriter;

use super::decision::{Decision, Source, is_active_policy};
use super::settings::Settings;
use crate::device::{CHIPS, HALF, chip_of};
use crate::positions::STATES;

/// Returns the decisions to learn from, apart for each chip that keeps their observations.
///
/// Below 100 percent, each chip keeps the policy decisions with the largest
/// `|normalized advantage|`, and other decisions only fill what is left.
pub(super) fn training_pools(
    decisions: &[Decision],
    mean: f32,
    deviation: f32,
    percent: usize,
    settings: Settings,
) -> [Vec<u32>; CHIPS] {
    let mut pools = [const { Vec::new() }; CHIPS];
    for index in 0..decisions.len() {
        pools[chip_of(index)].push(u32::try_from(index).expect("a round fits in u32"));
    }
    if percent < 100 {
        for pool in &mut pools {
            let keep = pool.len() / (100 / percent);
            let (mut policy, other): (Vec<u32>, Vec<u32>) =
                (pool.iter()).partition(|&&i| is_active_policy(&decisions[i as usize], settings));
            if keep < policy.len() {
                let magnitude =
                    |i: u32| ((decisions[i as usize].advantage - mean) / deviation).abs();
                policy.select_nth_unstable_by(keep, |&i, &j| {
                    magnitude(j).total_cmp(&magnitude(i)).then(i.cmp(&j))
                });
            }
            policy.extend(other);
            policy.truncate(keep);
            *pool = policy;
        }
    }
    pools
}

/// Decisions of one kind of position in a round, before and after [`training_pools`].
#[derive(Debug, Default, Clone, ParquetRecordWriter)]
pub(super) struct Coverage {
    round_id: usize,
    /// Whether the game restarted from a recorded position.
    restarted: bool,
    /// The codes of [`Holdings::state`](crate::positions::Holdings::state).
    army: usize,
    income: usize,
    cities: usize,
    /// Moves of a frozen opponent, which teach nothing.
    rival: usize,
    /// Moves of the policy.
    policy: usize,
    /// Moves of the policy that the round learned from, on both sides of the mean advantage.
    kept_above: usize,
    kept_below: usize,
}

impl Coverage {
    const CODES: usize = 2 * STATES;

    pub(super) fn code(restarted: bool, [army, income, cities]: [usize; 3]) -> usize {
        usize::from(restarted) * STATES + (army * 3 + income) * 4 + cities
    }

    /// Counts every kind that the round met.
    pub(super) fn count(
        round_id: usize,
        decisions: &[Decision],
        pools: &[Vec<u32>; CHIPS],
        mean: f32,
        settings: Settings,
    ) -> Vec<Self> {
        let mut rows: Vec<Self> = (0..Self::CODES)
            .map(|code| Self {
                round_id,
                restarted: code >= STATES,
                army: code % STATES / 12,
                income: code % 12 / 4,
                cities: code % 4,
                ..Self::default()
            })
            .collect();
        for one in decisions {
            let row = &mut rows[one.situation];
            if one.source == Source::Rival {
                row.rival += 1;
            } else if is_active_policy(one, settings) {
                row.policy += 1;
            }
        }
        for &index in pools.iter().flatten() {
            let one = &decisions[index as usize];
            if is_active_policy(one, settings) {
                let row = &mut rows[one.situation];
                if one.advantage >= mean {
                    row.kept_above += 1;
                } else {
                    row.kept_below += 1;
                }
            }
        }
        rows.retain(|row| row.rival + row.policy > 0);
        rows
    }
}

/// Shuffles the decisions of each chip and deals them out in equal runs.
pub(super) fn batches_of(pools: &mut [Vec<u32>; CHIPS], rng: &mut Rng) -> Vec<u32> {
    const RUN: usize = HALF / CHIPS;
    for pool in pools.iter_mut() {
        rng.shuffle(pool);
    }
    let runs = pools[0].len() / RUN;
    (0..runs)
        .flat_map(|run| pools.iter().flat_map(move |pool| &pool[run * RUN..][..RUN]))
        .copied()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::BOARDS;
    use crate::ppo::decision::{sample_decision, spread};

    #[test]
    fn filtering_ranks_both_tails_after_centering() {
        let pattern = [3.0, 4.0, 0.0, 9.0, 4.0, 3.0, 4.0, 4.0];
        let decisions: Vec<Decision> = (0..BOARDS)
            .map(|index| Decision {
                advantage: pattern[index % 8],
                ..sample_decision(0.0, 0.0, false)
            })
            .collect();
        let (mean, deviation) = spread(&decisions, Settings::default());
        for (percent, places) in [
            (100, &[0, 1, 2, 3, 4, 5, 6, 7][..]),
            (50, &[0, 2, 3, 5]),
            (25, &[2, 3]),
        ] {
            let pools = training_pools(&decisions, mean, deviation, percent, Settings::default());
            for (chip, mut pool) in pools.into_iter().enumerate() {
                pool.sort_unstable();
                let wanted: Vec<u32> = (0..u32::try_from(BOARDS).unwrap())
                    .filter(|&i| chip_of(i as usize) == chip && places.contains(&(i % 8)))
                    .collect();
                assert_eq!(pool, wanted);
            }
        }
    }

    #[test]
    fn batches_visit_every_decision_once_on_its_own_chip() {
        let decisions: Vec<Decision> = (0..3 * BOARDS)
            .map(|_| sample_decision(0.0, 0.0, false))
            .collect();
        let mut pools = training_pools(&decisions, 0.0, 1.0, 100, Settings::default());
        let mut order = batches_of(&mut pools, &mut Rng::with_seed(9));
        for (place, &index) in order.iter().enumerate() {
            assert_eq!(chip_of(index as usize), chip_of(place));
        }
        order.sort_unstable();
        assert!(order.into_iter().map(|i| i as usize).eq(0..decisions.len()));
    }
}
