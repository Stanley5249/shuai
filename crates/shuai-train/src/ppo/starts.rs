//! The games that a run starts.

use std::error::Error;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use fastrand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use shuai_net::{Frame, ObservationSchema, OpeningPlan, OpeningStep};
use shuai_search::{World, tick_with_moves};
use shuai_sim::prelude::{Attack, Game, Setup};

use super::settings::Settings;
use crate::curriculum::{Tier, build_distance_game, build_game};
use crate::positions::Position;
use crate::recording::GameLog;
use crate::seat::Seat;

/// The most ticks that a late player loses. It stays even, because generals grow on even ticks.
pub(super) const LATEST: usize = 20;
/// The ticks of a planned opening.
const OPENING: usize = 50;
/// The most ticks that a game plays after it restarts from a position.
const RESTART_TICKS: u32 = 1000;

/// A game at the first decision that the network has to make.
pub struct Start {
    pub(super) seed: u64,
    pub(super) setup: Setup,
    pub(super) log: Option<GameLog>,
    pub(super) tier: Tier,
    pub game: Game,
    pub(super) homes: [usize; 2],
    /// The place in the pool of the position that the game restarted from.
    pub(super) position: Option<usize>,

    pub seats: [Seat; 2],
    pub limit: u32,
}

impl Start {
    pub fn new(seed: u64, progress: f32, small_maps: f32, schema: ObservationSchema) -> Self {
        Self::with_rules(seed, progress, small_maps, schema, &StartRules::default())
    }

    fn with_rules(
        seed: u64,
        progress: f32,
        small_maps: f32,
        schema: ObservationSchema,
        rules: &StartRules,
    ) -> Self {
        let mut rng = Rng::with_seed(seed);
        let maps = rules.pool.as_ref().map(|pool| pool.maps.as_slice());
        if let Some(pool) = &rules.positions
            && rng.f32() < rules.position_share
        {
            return Self::from_position(seed, pool, &mut rng);
        }
        let mut planned = None;
        let (tier, mut setup, mut game, homes, limit, min_dist) = if rules.distance_curriculum {
            let (setup, _, game, homes, limit, min_dist) =
                build_distance_game(maps, progress, &mut rng);
            (Tier::Full, setup, game, homes, limit, Some(min_dist))
        } else {
            let tier = pick_tier(progress, small_maps, &mut rng);
            let (setup, _, game, homes, limit) = if tier == Tier::Full
                && let Some(pool) = &rules.pool
            {
                let index = rng.usize(..pool.maps.len());
                let is_swapped = rng.bool();
                let setup = pool.setup(index, is_swapped);
                planned = Some(pool.opening(index, is_swapped));
                let game = Game::new(&setup).expect("train pool maps are valid");
                let homes = [setup.generals[0], setup.generals[1]];
                (setup, 0, game, homes, tier.max_turns())
            } else {
                build_game(tier, &mut rng)
            };
            (tier, setup, game, homes, limit, None)
        };
        if tier == Tier::Full && rules.cheap_cities > 0.0 && rng.f32() < rules.cheap_cities {
            let price = rng.f32();
            for city in &mut setup.cities {
                #[expect(clippy::cast_possible_truncation, reason = "cities hold small armies")]
                let army = (city.army as f32 * price) as i32;
                city.army = army;
            }
            game = Game::new(&setup).expect("cheaper cities leave the map valid");
        }
        let mut seats = [0, 1].map(|player| {
            Seat::new(&game, player, &mut rng)
                .with_schema(schema)
                .with_min_general_distance(min_dist)
        });
        if tier == Tier::Full && !rules.distance_curriculum && !rules.skip_opening {
            // Some games leave the plan early, because contact can interrupt it in play too.
            let end = if rng.f32() < 0.85 {
                u32::MAX
            } else {
                rng.u32(0..50)
            };
            let own;
            let opening = if let Some(opening) = planned {
                opening
            } else {
                own = plan_opening(&setup);
                &own
            };
            let mut delays = [0; 2];
            if rules.late_start > 0.0 && rng.f32() < rules.late_start {
                delays[rng.usize(..2)] = 2 * rng.usize(1..=LATEST / 2);
            }
            play_opening(&mut game, &mut seats, opening, delays, end);
        }
        Self {
            tier,
            seed,
            setup,
            log: None,
            game,
            homes,
            position: None,
            seats,
            limit,
        }
    }

    /// Continues a recorded game with fresh moves. Both players keep the memory they had.
    fn from_position(seed: u64, pool: &PositionPool, rng: &mut Rng) -> Self {
        let index = rng.usize(..pool.positions.len());
        let World { game, seats } = pool.worlds[index].clone();
        let setup = pool.positions[index].setup.clone();
        let frames = [0, 1].map(|_| Frame::random(setup.grid, rng));
        let [first, second] = &seats;
        let seats = [
            first.reframed(frames[0].clone()),
            second.reframed(frames[1].clone()),
        ];
        Self {
            tier: Tier::Full,
            seed,
            log: None,
            homes: [setup.generals[0], setup.generals[1]],
            limit: (game.turn() + RESTART_TICKS).min(crate::positions::LIMIT),
            setup,
            game,
            position: Some(index),
            seats,
        }
    }

    /// Measures the lead of player 0 in land, army and cities.
    pub(super) fn potential(&self) -> f32 {
        let mut land = [1.0_f32; 2];
        let mut army = [1.0_f32; 2];
        for score in self.game.scores() {
            land[score.player] += score.land as f32;
            army[score.player] += score.army as f32;
        }
        let mut cities = [1.0_f32; 2];
        for city in self.setup.cities.iter().map(|c| c.tile) {
            if let Some(owner) = self.game.owner(city) {
                cities[owner] += 1.0;
            }
        }
        let lead = |[mine, theirs]: [f32; 2]| ((mine / theirs).log10()).clamp(-1.0, 1.0);
        0.3 * lead(land) + 0.3 * lead(army) + 0.4 * lead(cities)
    }
}

/// Starts with small maps, where random moves already meet and capture generals.
pub(super) fn pick_tier(progress: f32, small_maps: f32, rng: &mut Rng) -> Tier {
    let (tactical, medium) = if progress < 0.05 {
        (0.40, 0.35)
    } else if progress < 0.15 {
        (0.20, 0.30)
    } else {
        (0.05, 0.10)
    };
    let (tactical, medium) = (small_maps * tactical, small_maps * medium);
    let roll = rng.f32();
    if roll < tactical {
        Tier::Tactical
    } else if roll < tactical + medium {
        Tier::Medium
    } else {
        Tier::Full
    }
}

/// The orders of both players on each tick, until one of them leaves its plan.
pub(super) type Opening = Vec<[Option<Attack>; 2]>;

/// Plans both openings of a map, which only depend on the map.
pub(super) fn plan_opening(setup: &Setup) -> Opening {
    let mut game = Game::new(setup).expect("training maps are valid");
    let mut plans = [0, 1].map(|player| OpeningPlan::start(&game.view(player, false)));
    let mut opening = Vec::with_capacity(OPENING);
    loop {
        let mut moves = [None; 2];
        for (player, plan) in plans.iter_mut().enumerate() {
            let Some(plan) = plan else { return opening };
            match plan.step(&game.view(player, false)) {
                OpeningStep::Move(attack) => moves[player] = Some(attack),
                OpeningStep::Wait => {}
                OpeningStep::Done => return opening,
            }
        }
        opening.push(moves);
        tick_with_moves(&mut game, moves);
    }
}

/// Plays an opening until turn `end`. A player with a delay waits first and repeats its plan
/// that many ticks later, so it has not finished when the network takes over.
pub(super) fn play_opening(
    game: &mut Game,
    seats: &mut [Seat; 2],
    opening: &Opening,
    delays: [usize; 2],
    end: u32,
) {
    for tick in 0..opening.len() {
        if game.turn() >= end {
            return;
        }
        let moves = [0, 1].map(|player| {
            let planned = tick.checked_sub(delays[player])?;
            // A late wave can find a tile that the opponent took meanwhile.
            opening[planned][player].filter(|&attack| {
                game.owner(attack.start) == Some(player) && game.army(attack.start) > 1
            })
        });
        let executed = tick_with_moves(game, moves);
        for (seat, attack) in seats.iter_mut().zip(executed) {
            seat.observer.moved(attack);
            seat.update(game);
        }
    }
}

/// The training maps, with the planned opening of each.
pub(super) struct MapPool {
    maps: Vec<Setup>,
    /// The openings of each map as it is and with swapped players, once somebody needed them.
    openings: Vec<[OnceLock<Opening>; 2]>,
}

impl MapPool {
    /// Returns `None` without maps.
    fn new(maps: Vec<Setup>) -> Option<Self> {
        let openings = maps.iter().map(|_| Default::default()).collect();
        (!maps.is_empty()).then_some(Self { maps, openings })
    }

    fn setup(&self, index: usize, is_swapped: bool) -> Setup {
        let mut setup = self.maps[index].clone();
        if is_swapped {
            setup.generals.swap(0, 1);
        }
        setup
    }

    fn opening(&self, index: usize, is_swapped: bool) -> &Opening {
        self.openings[index][usize::from(is_swapped)]
            .get_or_init(|| plan_opening(&self.setup(index, is_swapped)))
    }

    /// Plans every opening ahead. A plan takes about 40 ms, and the card would wait for it.
    fn plan_all(&self) {
        (0..self.maps.len()).into_par_iter().for_each(|index| {
            for is_swapped in [false, true] {
                self.opening(index, is_swapped);
            }
        });
    }
}

/// Recorded positions and the memory of both players, ready to copy. Playing the moves again for
/// every game would keep the card waiting.
pub(super) struct PositionPool {
    positions: Vec<Position>,
    worlds: Vec<World>,
}

impl PositionPool {
    /// Returns `None` without positions.
    pub(super) fn new(
        positions: Vec<Position>,
        schema: ObservationSchema,
    ) -> Result<Option<Self>, Box<dyn Error>> {
        let worlds = (positions.par_iter())
            .map(|position| {
                (position.restore(schema, &mut Rng::with_seed(0))).map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((!positions.is_empty()).then_some(Self { positions, worlds }))
    }
}

/// How the games of a run start.
#[derive(Default)]
pub(super) struct StartRules {
    pool: Option<MapPool>,
    positions: Option<PositionPool>,
    position_share: f32,
    distance_curriculum: bool,
    skip_opening: bool,
    late_start: f32,
    cheap_cities: f32,
}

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
            let clock = Instant::now();
            pool.plan_all();
            tracing::info!(maps = pool.maps.len(), elapsed = ?clock.elapsed(), "planned openings");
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::positions::Holdings;
    use crate::ppo::play::count_resources;
    use shuai_sim::prelude::random_map;

    fn first_maps(count: u64) -> Vec<Setup> {
        (0..count).map(|seed| random_map(&[1, 2], seed)).collect()
    }

    #[test]
    fn full_games_start_after_the_opening_with_matching_observers() {
        let start = (0..40)
            .map(|seed| Start::new(seed, 1.0, 1.0, ObservationSchema::SeatTiePriority))
            .find(|start| start.tier == Tier::Full && start.game.turn() == 50)
            .expect("most games play the whole opening");
        for seat in &start.seats {
            let land = (0..start.game.grid().size())
                .filter(|&tile| start.game.owner(tile) == Some(seat.player))
                .count();
            assert!(land > 15, "{land}");
            assert!(seat.actions().len() > 1);
        }
        assert!(start.potential().abs() < 0.3);
    }

    #[test]
    fn a_restart_repeats_the_position_and_both_memories() {
        let setup = random_map(&[1, 2], 5);
        let mut rng = Rng::with_seed(8);
        let mut game = Game::new(&setup).unwrap();
        let schema = ObservationSchema::default();
        let mut seats = [0, 1].map(|player| Seat::new(&game, player, &mut rng));
        for _ in 0..90 {
            let chosen = [0, 1].map(|player: usize| {
                let actions = seats[player].actions();
                let action = actions[rng.usize(..actions.len())];
                seats[player].observer.frame().attack(action.into())
            });
            let executed = tick_with_moves(&mut game, chosen);
            for (seat, attack) in seats.iter_mut().zip(executed) {
                seat.observer.moved(attack);
                seat.update(&game);
            }
        }
        let position = Position {
            replay: "test".into(),
            setup,
            turn: game.turn(),
            moves: game.moves().to_vec(),
            holdings: Holdings::of(&game),
            odds: 0.5,
        };
        let rules = StartRules {
            positions: PositionPool::new(vec![position], schema).unwrap(),
            position_share: 1.0,
            ..StartRules::default()
        };
        let start = Start::with_rules(3, 1.0, 0.0, schema, &rules);
        assert_eq!(start.game.turn(), 90);
        assert_eq!(start.position, Some(0));
        for player in 0..2 {
            assert_eq!(start.game.view(player, false), game.view(player, false));
            let encode = |observer: &shuai_net::Observer| {
                let mut inputs = vec![0.0; crate::device::BOARD_INPUTS];
                observer.encode_for(seats[player].observer.frame(), &mut inputs);
                inputs
            };
            assert!(
                encode(&start.seats[player].observer) == encode(&seats[player].observer),
                "player {player} remembers something else"
            );
        }
        // The production clock goes on, so the next army still grows on the same tick.
        let mut later = [start.game, game];
        for _ in 0..12 {
            for game in &mut later {
                game.tick();
            }
            assert_eq!(later[0].scores(), later[1].scores());
        }
    }

    #[test]
    fn a_late_player_is_behind_after_the_opening() {
        let rules = StartRules {
            pool: MapPool::new(first_maps(2)),
            late_start: 1.0,
            ..StartRules::default()
        };
        let mut gaps = Vec::new();
        for seed in 0..40 {
            let start = Start::with_rules(seed, 1.0, 0.0, ObservationSchema::default(), &rules);
            if start.game.turn() == 50 {
                let (lands, armies) = count_resources(&start.game);
                gaps.push(lands[0].abs_diff(lands[1]));
                // Waiting costs land, but no player loses the army of its general.
                assert!(armies.iter().all(|&army| army > 20), "{armies:?}");
            }
        }
        gaps.sort_unstable();
        assert!(gaps.len() > 20 && gaps[gaps.len() / 2] >= 4, "{gaps:?}");
    }

    #[test]
    fn cheap_cities_change_only_their_price() {
        let maps = first_maps(2);
        let start = |cheap_cities| {
            let rules = StartRules {
                pool: MapPool::new(maps.clone()),
                cheap_cities,
                ..StartRules::default()
            };
            Start::with_rules(3, 1.0, 0.0, ObservationSchema::default(), &rules).setup
        };
        let (usual, cheap) = (start(0.0), start(1.0));
        assert_eq!(usual.generals, cheap.generals);
        assert_eq!(usual.mountains, cheap.mountains);
        for (usual, cheap) in usual.cities.iter().zip(&cheap.cities) {
            assert_eq!(usual.tile, cheap.tile);
            assert!((0..=usual.army).contains(&cheap.army));
        }
        assert_ne!(usual.cities, cheap.cities);
    }
}
