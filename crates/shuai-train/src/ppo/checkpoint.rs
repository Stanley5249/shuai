//! Everything that continues a run exactly.

use std::error::Error;
use std::fs;
use std::path::Path;

use fastrand::Rng;
use rayon::prelude::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView, serialize_to_file};
use serde::{Deserialize, Serialize};
use shuai_net::ObservationSchema;
use shuai_search::tick_with_moves;
use shuai_sim::prelude::Attack;

use super::TABLES;
use super::gate::Gate;
use super::league::League;
use super::play::{GROWTH, Table};
use super::settings::Settings;
use super::starts::{StartSource, TableOrigin};
use crate::device::Stream;

#[derive(Serialize, Deserialize)]
pub(super) struct Progress {
    pub(super) seed: u64,
    pub(super) rounds: usize,
    pub(super) round: usize,
    pub(super) updates: usize,
    pub(super) shape: [usize; 5],
    #[serde(default)]
    pub(super) spatial: bool,
    #[serde(default = "default_legacy_obs")]
    pub(super) obs: String,
    pub(super) settings: Settings,
    #[serde(default)]
    pub(super) rng: u64,
    #[serde(default)]
    pub(super) gate: Gate,
}

pub(super) fn default_legacy_obs() -> String {
    ObservationSchema::LegacyTurnLog
        .as_metadata_str()
        .to_owned()
}

#[derive(Serialize, Deserialize)]
pub(super) struct SavedTable {
    origin: TableOrigin,
    moves: [Vec<Option<Attack>>; 2],
    rng: u64,
    potential: f32,
    growth: [[f32; 2]; GROWTH.len()],
    has_rival: bool,
    meets_rival: bool,
}

#[derive(Serialize, Deserialize)]
pub(super) struct SavedLeague {
    pub(super) now: serde_json::Value,
    past_rounds: Vec<usize>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct PpoCheckpoint {
    pub(super) progress: Progress,
    tables: Vec<SavedTable>,
    league: SavedLeague,
}

pub(super) type LoadedCheckpoint = (PpoCheckpoint, Option<Vec<f32>>);

impl PpoCheckpoint {
    pub(super) fn capture(progress: &Progress, tables: &[Table], league: &League) -> Self {
        Self {
            progress: Progress {
                seed: progress.seed,
                rounds: progress.rounds,
                round: progress.round,
                updates: progress.updates,
                shape: progress.shape,
                spatial: progress.spatial,
                obs: progress.obs.clone(),
                settings: progress.settings,
                rng: progress.rng,
                gate: progress.gate,
            },
            tables: tables
                .iter()
                .map(|table| SavedTable {
                    origin: table.origin,
                    moves: table.moves.clone(),
                    rng: table.rng.get_seed(),
                    potential: table.potential,
                    growth: table.growth,
                    has_rival: table.has_rival,
                    meets_rival: table.meets_rival,
                })
                .collect(),
            league: SavedLeague {
                now: league.now.clone(),
                past_rounds: league.past.iter().map(|&(round, _)| round).collect(),
            },
        }
    }

    pub(super) fn save_atomic(
        &self,
        path: &Path,
        stream: &mut Stream,
        rival_weights: Option<&[f32]>,
    ) -> Result<(), Box<dyn Error>> {
        let mut staging_name = path.file_name().unwrap_or_default().to_os_string();
        staging_name.push(format!(".pending.{}", std::process::id()));
        let staging = path.with_file_name(staging_name);
        stream.device().save_checkpoint(&staging)?;
        let bytes = fs::read(&staging)?;
        let (_, header) = SafeTensors::read_metadata(&bytes)?;
        let mut tensors = SafeTensors::deserialize(&bytes)?.tensors();
        let data = serde_json::to_vec(self)?;
        tensors.push((
            "ppo_v2".into(),
            TensorView::new(Dtype::U8, vec![data.len()], &data)?,
        ));
        let rival_bytes: Vec<u8>;
        if let Some(weights) = rival_weights {
            rival_bytes = weights.iter().flat_map(|w| w.to_le_bytes()).collect();
            tensors.push((
                "league_rival".into(),
                TensorView::new(Dtype::F32, vec![weights.len()], &rival_bytes)?,
            ));
        }
        serialize_to_file(tensors, header.metadata().clone(), &staging)?;
        fs::rename(&staging, path)?;
        Ok(())
    }

    pub(super) fn load(path: &Path) -> Result<LoadedCheckpoint, Box<dyn Error>> {
        let bytes = fs::read(path)?;
        let safetensors = SafeTensors::deserialize(&bytes)?;
        let tensor = safetensors.tensor("ppo_v2").map_err(|_| {
            "PPO resume requires an atomic ppo_v2 checkpoint (not raw optimizer state or weights)"
        })?;
        let checkpoint: Self = serde_json::from_slice(tensor.data())?;
        let rival = match safetensors.tensor("league_rival") {
            Ok(tensor) if tensor.dtype() == Dtype::F32 => {
                let (chunks, _) = tensor.data().as_chunks::<4>();
                Some(chunks.iter().map(|&b| f32::from_le_bytes(b)).collect())
            }
            _ => None,
        };
        Ok((checkpoint, rival))
    }

    pub(super) fn restore_tables(
        self,
        starts: &StartSource,
    ) -> Result<(Progress, Vec<Table>, SavedLeague), Box<dyn Error>> {
        if self.tables.len() != TABLES {
            return Err(format!(
                "checkpoint has {} tables, expected {TABLES}",
                self.tables.len()
            )
            .into());
        }
        let tables: Result<Vec<Table>, String> = self
            .tables
            .into_par_iter()
            .map(|saved| -> Result<Table, String> {
                if saved.moves[0].len() != saved.moves[1].len() {
                    return Err("unequal move counts in saved PPO table".to_owned());
                }
                let mut now = starts.rebuild(saved.origin);
                for (&m0, &m1) in saved.moves[0].iter().zip(&saved.moves[1]) {
                    let executed = tick_with_moves(&mut now.game, [m0, m1]);
                    for (player, seat) in now.seats.iter_mut().enumerate() {
                        seat.observer.moved(executed[player]);
                    }
                    if now.game.winning_team().is_some() || now.game.turn() >= now.limit {
                        return Err("checkpoint contains a finished active PPO table".to_owned());
                    }
                    for seat in &mut now.seats {
                        seat.update(&now.game);
                    }
                }
                Ok(Table {
                    origin: saved.origin,
                    now,
                    moves: saved.moves,
                    rng: Rng::with_seed(saved.rng),
                    potential: saved.potential,
                    growth: saved.growth,
                    has_rival: saved.has_rival,
                    meets_rival: saved.meets_rival,
                })
            })
            .collect();
        Ok((self.progress, tables?, self.league))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppo_checkpoint_round_trips_active_tables_bit_for_bit() {
        let starts = StartSource::new(
            Vec::new(),
            None,
            0.25,
            Settings::default(),
            ObservationSchema::SeatTiePriority,
        );
        let mut rng = Rng::with_seed(99);
        let mut table = Table::new(&starts, Settings::default(), true, rng.fork());
        for _ in 0..6 {
            let chosen = [0, 1].map(|p| {
                table.now.seats[p]
                    .observer
                    .actions()
                    .first()
                    .and_then(|&a| table.now.seats[p].observer.frame().attack(a.into()))
            });
            for p in 0..2 {
                table.moves[p].push(chosen[p]);
            }
            let executed = tick_with_moves(&mut table.now.game, chosen);
            for (p, seat) in table.now.seats.iter_mut().enumerate() {
                seat.observer.moved(executed[p]);
                seat.update(&table.now.game);
            }
            if table.now.game.winning_team().is_some() {
                break;
            }
        }
        let saved = SavedTable {
            origin: table.origin,
            moves: table.moves.clone(),
            rng: table.rng.get_seed(),
            potential: table.potential,
            growth: table.growth,
            has_rival: table.has_rival,
            meets_rival: table.meets_rival,
        };
        let json = serde_json::to_vec(&saved).unwrap();
        let restored_saved: SavedTable = serde_json::from_slice(&json).unwrap();
        let mut now = starts.rebuild(restored_saved.origin);
        for (&m0, &m1) in restored_saved.moves[0].iter().zip(&restored_saved.moves[1]) {
            let executed = tick_with_moves(&mut now.game, [m0, m1]);
            for (p, seat) in now.seats.iter_mut().enumerate() {
                seat.observer.moved(executed[p]);
                seat.update(&now.game);
            }
        }
        for p in 0..2 {
            let (mut a, mut b) = (
                vec![0.0; crate::device::BOARD_INPUTS],
                vec![0.0; crate::device::BOARD_INPUTS],
            );
            table.now.seats[p].observer.encode(&mut a);
            now.seats[p].observer.encode(&mut b);
            assert_eq!(a, b);
        }
    }
}
