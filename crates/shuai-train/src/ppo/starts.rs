//! Tracks the curriculum and rebuilds the same games on resume.

use std::sync::atomic::{AtomicU32, Ordering};

use fastrand::Rng;
use serde::{Deserialize, Serialize};
use shuai_net::ObservationSchema;
use shuai_sim::prelude::Setup;

use super::settings::Settings;
use crate::starts::{MapPool, PositionPool, Start, StartRules};

/// What [`StartSource::rebuild`] needs to make a game again.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) struct TableOrigin {
    seed: u64,
    progress_bits: u32,
}

/// Makes the games of a run, always the same ones for a seed.
pub(super) struct StartSource {
    small_maps: f32,
    rules: StartRules,
    schema: ObservationSchema,
    /// The bits of how far the run is, from 0 to 1 (updated only between rounds).
    progress: AtomicU32,
}

impl StartSource {
    pub(super) fn new(
        train_maps: Vec<Setup>,
        positions: Option<PositionPool>,
        progress: f32,
        settings: Settings,
        schema: ObservationSchema,
    ) -> Self {
        Self {
            small_maps: settings.small_maps,
            rules: StartRules {
                pool: MapPool::new(train_maps),
                positions,
                position_share: settings.positions,
                distance_curriculum: settings.distance_curriculum,
                skip_opening: settings.skip_opening,
                late_start: settings.late_start,
                cheap_cities: settings.cheap_cities,
            },
            schema,
            progress: AtomicU32::new(progress.to_bits()),
        }
    }

    /// Plans the openings that the games of this run will play.
    pub(super) fn plan_openings(&self) {
        if let Some(pool) = &self.rules.pool
            && !self.rules.distance_curriculum
            && !self.rules.skip_opening
        {
            pool.plan_all();
        }
    }

    pub(super) fn next(&self, rng: &mut Rng) -> (Start, TableOrigin) {
        let origin = TableOrigin {
            seed: rng.u64(..),
            progress_bits: self.progress.load(Ordering::Relaxed),
        };
        (self.rebuild(origin), origin)
    }

    pub(super) fn rebuild(&self, origin: TableOrigin) -> Start {
        Start::with_rules(
            origin.seed,
            f32::from_bits(origin.progress_bits),
            self.small_maps,
            self.schema,
            &self.rules,
        )
    }

    pub(super) fn set_progress(&self, progress: f32) {
        self.progress.store(progress.to_bits(), Ordering::Relaxed);
    }
}
