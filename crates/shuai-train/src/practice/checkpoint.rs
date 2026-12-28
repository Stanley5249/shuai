//! Rebuilds views from moves so hidden state never enters a bot observation.

use std::collections::{HashMap, VecDeque};
use std::error::Error;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use fastrand::Rng;
use safetensors::tensor::{Dtype, SafeTensors, TensorView, serialize_to_file};
use serde::{Deserialize, Serialize};
use shuai_net::{ObservationSchema, Shape};
use shuai_search::tick_with_moves;
use shuai_sim::prelude::Attack;

use super::{
    Budget, Device, Episode, EpisodeReader, HyperParams, PolicyTarget, Table, Tier, build_game,
    replay_to,
};

type Moves = [Vec<Option<Attack>>; 2];
type Policies = [Vec<PolicyTarget>; 2];
type Training = (Vec<Table>, VecDeque<Arc<Episode>>, Vec<EpisodeReader>);

#[derive(Serialize, Deserialize, Clone, Copy)]
pub(super) struct Origin {
    pub tier: Tier,
    pub seed: u64,
}

#[derive(Serialize, Deserialize)]
struct Active {
    origin: Origin,
    moves: Moves,
    policies: Policies,
    openings: [Option<usize>; 2],
    rng: u64,
}

#[derive(Serialize, Deserialize)]
struct Completed {
    origin: Origin,
    moves: Moves,
    policies: Policies,
    winner: usize,
}

#[derive(Serialize, Deserialize)]
struct Reader {
    episode: usize,
    start_seed: u64,
    step: usize,
    rng: u64,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Schedule {
    pub run_seed: u64,
    pub total: usize,
    pub round: usize,
    pub updates: usize,
    pub rng: u64,
}

#[derive(Serialize, Deserialize)]
pub(super) struct State {
    pub schedule: Schedule,
    shape: [usize; 4],
    #[serde(default)]
    dynamics: usize,
    #[serde(default)]
    spatial: bool,
    #[serde(default = "default_obs_schema")]
    obs: String,
    sp_candidates: usize,
    #[serde(default)]
    hyperparams: HyperParams,
    tables: Vec<Active>,
    episodes: Vec<Completed>,
    buffered: usize,
    readers: Vec<Reader>,
}

fn default_obs_schema() -> String {
    ObservationSchema::LegacyTurnLog
        .as_metadata_str()
        .to_owned()
}

fn shape_array(shape: Shape) -> [usize; 4] {
    [shape.width, shape.layers, shape.heads, shape.hidden]
}

impl State {
    #[expect(
        clippy::too_many_arguments,
        reason = "captures the complete training state in one call"
    )]
    pub fn capture(
        shape: Shape,
        schema: ObservationSchema,
        sp_candidates: usize,
        hyperparams: HyperParams,
        tables: &[Table],
        buffer: &VecDeque<Arc<Episode>>,
        readers: &[EpisodeReader],
        schedule: Schedule,
    ) -> Self {
        let tables = tables
            .iter()
            .map(|t| Active {
                origin: Origin {
                    tier: t.tier,
                    seed: t.seed,
                },
                moves: t.moves.clone(),
                policies: t.policies.clone(),
                openings: t.openings.each_ref().map(|o| o.as_ref().map(|(_, i)| *i)),
                rng: t.rng.get_seed(),
            })
            .collect();
        // A reader can still hold a game evicted from the rolling buffer.
        let mut episodes = Vec::new();
        let mut index = HashMap::new();
        let mut register = |episode: &Arc<Episode>| {
            *index.entry(Arc::as_ptr(episode)).or_insert_with(|| {
                let id = episodes.len();
                episodes.push(Completed {
                    origin: episode.origin,
                    moves: episode.moves.clone(),
                    policies: episode.policies.clone(),
                    winner: episode.winner,
                });
                id
            })
        };
        for episode in buffer {
            register(episode);
        }
        let readers = readers
            .iter()
            .map(|r| Reader {
                episode: register(&r.episode),
                start_seed: r.start_seed,
                step: r.step,
                rng: r.rng.get_seed(),
            })
            .collect();
        Self {
            schedule,
            shape: shape_array(shape),
            dynamics: shape.dynamics,
            spatial: shape.spatial,
            obs: schema.as_metadata_str().to_owned(),
            sp_candidates,
            hyperparams,
            tables,
            episodes,
            buffered: buffer.len(),
            readers,
        }
    }

    pub fn save(&self, path: &Path, device: &mut Device) -> Result<(), Box<dyn Error>> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let mut staging = path.as_os_str().to_owned();
        staging.push(format!(".pending.{}", std::process::id()));
        let staging = Path::new(&staging);
        device.save_checkpoint(staging)?;
        let bytes = fs::read(staging)?;
        self.pack(&bytes, staging)?;
        fs::rename(staging, path)?;
        Ok(())
    }

    fn pack(&self, bytes: &[u8], path: &Path) -> Result<(), Box<dyn Error>> {
        let (_, header) = SafeTensors::read_metadata(bytes)?;
        let mut tensors = SafeTensors::deserialize(bytes)?.tensors();
        let data = serde_json::to_vec(self)?;
        tensors.push((
            "self_play_v2".into(),
            TensorView::new(Dtype::U8, vec![data.len()], &data)?,
        ));
        serialize_to_file(tensors, header.metadata().clone(), path)?;
        Ok(())
    }

    pub fn restore(self, schema: ObservationSchema) -> Result<Training, Box<dyn Error>> {
        let mut tables = Vec::new();
        for saved in self.tables {
            let mut t = Table::from_seed(saved.origin.tier, saved.origin.seed, schema);
            if saved.moves[0].len() != saved.moves[1].len()
                || saved.policies[0].len() != saved.moves[0].len()
                || saved.policies[1].len() != saved.moves[1].len()
            {
                return Err("unequal live move or policy counts".into());
            }
            for (&first, &second) in saved.moves[0].iter().zip(&saved.moves[1]) {
                let executed = tick_with_moves(&mut t.game, [first, second]);
                for (player, seat) in t.seats.iter_mut().enumerate() {
                    seat.observer.moved(executed[player]);
                }
                if t.game.winning_team().is_some() || t.game.turn() >= t.turn_limit {
                    return Err("checkpoint contains a finished live game".into());
                }
                for seat in &mut t.seats {
                    seat.update(&t.game);
                }
            }
            t.moves = saved.moves;
            t.policies = saved.policies;
            for (opening, cursor) in t.openings.iter_mut().zip(saved.openings) {
                match cursor {
                    None => *opening = None,
                    Some(i) => {
                        let (plan, next) = opening.as_mut().ok_or("missing opening")?;
                        if i > plan.moves.len() {
                            return Err("invalid opening cursor".into());
                        }
                        *next = i;
                    }
                }
            }
            t.rng = Rng::with_seed(saved.rng);
            tables.push(t);
        }
        let mut pool = Vec::new();
        for e in self.episodes {
            let tier = e.origin.tier;
            let (setup, warmup, _, _, _) = build_game(tier, &mut Rng::with_seed(e.origin.seed));
            let turns = u32::try_from(e.moves[0].len())?;
            if turns == 0
                || turns > tier.max_turns()
                || e.moves[0].len() != e.moves[1].len()
                || e.policies[0].len() != e.moves[0].len()
                || e.policies[1].len() != e.moves[1].len()
                || e.winner > 1
            {
                return Err("invalid replay episode".into());
            }
            pool.push(Arc::new(Episode {
                origin: e.origin,
                setup,
                warmup,
                moves: e.moves,
                policies: e.policies,
                winner: e.winner,
                total_turns: turns + warmup,
                tier,
            }));
        }
        let buffer = pool
            .get(..self.buffered)
            .ok_or("missing buffered episodes")?
            .iter()
            .cloned()
            .collect();
        let mut readers = Vec::new();
        for r in self.readers {
            let episode = Arc::clone(pool.get(r.episode).ok_or("missing reader episode")?);
            if r.step > episode.moves[0].len() {
                return Err("invalid reader position".into());
            }
            let (game, seat) =
                super::reader_view(&episode, schema, &mut Rng::with_seed(r.start_seed));
            let (game, seat, step) = replay_to(&episode, game, seat, r.step);
            if step != r.step {
                return Err("reader crossed end of episode".into());
            }
            readers.push(EpisodeReader {
                episode,
                schema,
                start_seed: r.start_seed,
                game,
                seat,
                step,
                rng: Rng::with_seed(r.rng),
            });
        }
        Ok((tables, buffer, readers))
    }
}

pub(super) fn load(
    path: &Path,
    budget: Budget,
    run_seed: u64,
    shape: Shape,
    schema: ObservationSchema,
    sp_candidates: usize,
    hyperparams: HyperParams,
) -> Result<State, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let tensor = SafeTensors::deserialize(&bytes)?
        .tensor("self_play_v2")
        .map_err(|_| {
            "self-play requires a full v2 checkpoint, not inference weights or optimizer state alone"
        })?;
    let state: State = serde_json::from_slice(tensor.data())?;
    state.validate(budget, run_seed, shape, schema, sp_candidates, hyperparams)?;
    Ok(state)
}

impl State {
    fn validate(
        &self,
        budget: Budget,
        run_seed: u64,
        shape: Shape,
        schema: ObservationSchema,
        sp_candidates: usize,
        hyperparams: HyperParams,
    ) -> Result<(), Box<dyn Error>> {
        let s = &self.schedule;
        let expected_readers = if self.buffered >= super::MIN_EPISODES {
            super::READERS
        } else {
            0
        };
        if !matches!(budget, Budget::Rounds(n) if n.get() == s.total)
            || s.run_seed != run_seed
            || self.shape != shape_array(shape)
            || self.dynamics != shape.dynamics
            || self.spatial != shape.spatial
            || self.obs != schema.as_metadata_str()
            || self.sp_candidates != sp_candidates
            || self.hyperparams != hyperparams
            || s.round == 0
            || s.round >= s.total
            || self.tables.len() != super::TABLES
            || self.buffered > hyperparams.buffer_capacity
            || self.readers.len() != expected_readers
        {
            return Err("incompatible or complete self-play checkpoint: use the original seed, shape, observation schema, hyperparameters, and total rounds".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bf16::Bf16;
    use crate::device::BOARD_INPUTS;
    use crate::seat::{Labels, Seat};

    const TEST_SHAPE: Shape = Shape {
        width: 256,
        layers: 6,
        heads: 8,
        hidden: 768,
        dynamics: 0,
        spatial: false,
    };

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "checks every incompatible resume field"
    )]
    fn only_an_unfinished_schedule_with_the_same_seed_and_budget_can_resume() {
        let budget = Budget::Rounds(12.try_into().unwrap());
        let schedule = Schedule {
            run_seed: 731,
            total: 12,
            round: 1,
            updates: 0,
            rng: 1,
        };
        let defaults = HyperParams::default();
        let mut state = State::capture(
            TEST_SHAPE,
            ObservationSchema::SeatTiePriority,
            4,
            defaults,
            &[],
            &VecDeque::new(),
            &[],
            schedule,
        );
        state.tables = (0..super::super::TABLES)
            .map(|_| Active {
                origin: Origin {
                    tier: Tier::Tactical,
                    seed: 2,
                },
                moves: [vec![], vec![]],
                policies: [vec![], vec![]],
                openings: [None, None],
                rng: 0,
            })
            .collect();
        state
            .validate(
                budget,
                731,
                TEST_SHAPE,
                ObservationSchema::SeatTiePriority,
                4,
                defaults,
            )
            .unwrap();
        assert!(
            state
                .validate(
                    budget,
                    731,
                    TEST_SHAPE,
                    ObservationSchema::LegacyTurnLog,
                    4,
                    defaults,
                )
                .is_err()
        );
        assert!(
            state
                .validate(
                    budget,
                    732,
                    TEST_SHAPE,
                    ObservationSchema::SeatTiePriority,
                    4,
                    defaults,
                )
                .is_err()
        );
        assert!(
            state
                .validate(
                    budget,
                    731,
                    TEST_SHAPE,
                    ObservationSchema::SeatTiePriority,
                    8,
                    defaults,
                )
                .is_err()
        );
        assert!(
            state
                .validate(
                    budget,
                    731,
                    TEST_SHAPE,
                    ObservationSchema::SeatTiePriority,
                    4,
                    HyperParams {
                        grad_clip: 2.5,
                        ..defaults
                    },
                )
                .is_err()
        );
        assert!(
            state
                .validate(
                    Budget::Rounds(11.try_into().unwrap()),
                    731,
                    TEST_SHAPE,
                    ObservationSchema::SeatTiePriority,
                    4,
                    defaults,
                )
                .is_err()
        );
        state.schedule.round = 12;
        assert!(
            state
                .validate(
                    budget,
                    731,
                    TEST_SHAPE,
                    ObservationSchema::SeatTiePriority,
                    4,
                    defaults,
                )
                .is_err()
        );
    }

    fn inputs(seat: &Seat) -> Vec<Bf16> {
        let mut input = vec![Bf16::default(); BOARD_INPUTS];
        seat.encode(&mut input);
        input
    }

    #[test]
    fn replay_restores_observations_and_readers_even_after_eviction() {
        let schema = ObservationSchema::SeatTiePriority;
        let mut table = Table::from_seed(Tier::Tactical, 731, schema);
        for _ in 0..8 {
            let mut chosen = [None; 2];
            for (player, seat) in table.seats.iter_mut().enumerate() {
                let action = seat
                    .observer
                    .actions()
                    .next()
                    .and_then(|i| seat.observer.frame().attack(i));
                chosen[player] = action;
                table.moves[player].push(action);
                table.policies[player].push(PolicyTarget {
                    entries: vec![(action, 127)],
                });
            }
            let executed = tick_with_moves(&mut table.game, chosen);
            for (player, seat) in table.seats.iter_mut().enumerate() {
                seat.observer.moved(executed[player]);
                seat.update(&table.game);
            }
        }
        let episode = Arc::new(Episode {
            origin: Origin {
                seed: table.seed,
                tier: table.tier,
            },
            tier: table.tier,
            setup: table.setup.clone(),
            warmup: table.warmup,
            moves: table.moves.clone(),
            policies: table.policies.clone(),
            winner: 0,
            total_turns: table.game.turn(),
        });
        let mut reader = EpisodeReader::new(&[episode], schema, Rng::with_seed(17));
        reader.read_and_advance(&[], HyperParams::default().gamma, &mut inputs(&reader.seat));
        let schedule = Schedule {
            run_seed: 4,
            total: 12,
            round: 3,
            updates: 32,
            rng: 12,
        };
        let state = State::capture(
            TEST_SHAPE,
            schema,
            4,
            HyperParams::default(),
            std::slice::from_ref(&table),
            &VecDeque::new(),
            std::slice::from_ref(&reader),
            schedule,
        );
        let bytes = serde_json::to_vec(&state).unwrap();
        let (tables, buffer, readers) = serde_json::from_slice::<State>(&bytes)
            .unwrap()
            .restore(schema)
            .unwrap();
        assert!(buffer.is_empty());
        assert_eq!(table.rng.get_seed(), tables[0].rng.get_seed());
        for (old, new) in table.seats.iter().zip(&tables[0].seats) {
            assert_eq!(inputs(old), inputs(new));
        }
        assert_eq!(reader.step, readers[0].step);
        assert_eq!(reader.rng.get_seed(), readers[0].rng.get_seed());
        assert_eq!(inputs(&reader.seat), inputs(&readers[0].seat));
    }
}
