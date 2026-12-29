//! Midgame positions that games can restart from.
//!
//! A position keeps the setup and the moves that led to it. Playing the moves again gives both
//! players the memory they had, and nothing of what the recorded players did later.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs;
use std::io::Write;
use std::path::Path;

use fastrand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use shuai_net::{Network, ObservationSchema};
use shuai_search::{World, tick_with_moves};
use shuai_sim::pool::canonical_board_key;
use shuai_sim::prelude::*;

use crate::seat::Seat;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The turn at which a game counts as a draw, as in the arena.
const LIMIT: u32 = 2000;

/// A position of a recorded game.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Position {
    /// The replay that the position comes from.
    pub replay: String,
    pub setup: Setup,
    pub turn: u32,
    /// The executed moves before `turn`, oldest first.
    pub moves: Vec<Move>,
    /// What both players own, to choose positions by.
    pub holdings: Holdings,
    /// The share of games that player 0 won when a network continued for both sides.
    pub odds: f32,
}

impl Position {
    /// Plays the moves again and returns the position with the memory of both players.
    ///
    /// # Errors
    /// Returns an error if the simulator does not repeat the recorded moves.
    pub fn restore(&self, schema: ObservationSchema, rng: &mut Rng) -> Result<World> {
        let mut game = Game::new(&self.setup)?;
        let mut seats =
            [0, 1].map(|player| Seat::new(&game, player, rng).with_schema(schema));
        let mut rest = self.moves.as_slice();
        while game.turn() < self.turn {
            let count = (rest.iter().take_while(|step| step.turn == game.turn())).count();
            let (now, later) = rest.split_at(count);
            rest = later;
            let mut chosen = [None; 2];
            for step in now {
                chosen[step.player] = Some(Attack {
                    start: step.start,
                    end: step.end,
                    half: step.half,
                });
            }
            let executed = tick_with_moves(&mut game, chosen);
            if executed != chosen || count > 2 || game.winning_team().is_some() {
                return Err(format!("{} differs at turn {}", self.replay, game.turn()).into());
            }
            for (seat, attack) in seats.iter_mut().zip(executed) {
                seat.observer.moved(attack);
                seat.update(&game);
            }
        }
        Ok(World { game, seats })
    }
}

/// What both players own in a position.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Holdings {
    pub army: [i64; 2],
    pub land: [u32; 2],
    pub cities: [u32; 2],
}

/// The number of [`Holdings::state`] codes.
pub const STATES: usize = 36;

impl Holdings {
    pub fn of(game: &Game) -> Self {
        let mut all = Self::default();
        for score in game.scores() {
            all.army[score.player] = score.army;
            all.land[score.player] = score.land;
        }
        for owner in game.city_owners().flatten() {
            all.cities[owner] += 1;
        }
        all
    }

    /// Returns the army that each player gains in 50 ticks.
    pub fn income(self) -> [i64; 2] {
        [0, 1].map(|player| i64::from(self.land[player]) + 25 * i64::from(self.cities[player] + 1))
    }

    /// Codes the army gap, the income gap and who owns cities, as `player` would tell them.
    ///
    /// A gap is 0 behind, 1 level within 10% and 2 ahead. The cities are 0 for nobody, 1 for
    /// this player, 2 for the opponent and 3 for both.
    pub fn state(self, player: usize) -> [usize; 3] {
        let gap = |pair: [i64; 2]| {
            let (mine, theirs) = (pair[player].max(1) * 10, pair[1 - player].max(1) * 10);
            if mine * 11 < theirs * 10 {
                0
            } else if theirs * 11 < mine * 10 {
                2
            } else {
                1
            }
        };
        let owns = |player: usize| usize::from(self.cities[player] > 0);
        [
            gap(self.army),
            gap(self.income()),
            owns(player) + 2 * owns(1 - player),
        ]
    }
}

/// How a game went on from a position.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ending {
    pub winner: Option<usize>,
    pub turn: u32,
}

impl Ending {
    pub fn of(game: &Game) -> Self {
        Self {
            winner: game.winning_team().map(|team| usize::from(team - 1)),
            turn: game.turn(),
        }
    }

    pub fn is_over(self) -> bool {
        self.winner.is_some() || self.turn >= LIMIT
    }
}

/// Spreads the numbers of games over the seeds.
pub fn game_seed(seed: u64, number: usize) -> u64 {
    seed ^ (number as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

fn read_replays(folder: &Path, wanted: Option<&HashSet<String>>) -> Result<Vec<Replay>> {
    let mut paths = (fs::read_dir(folder)?)
        .map(|file| file.map(|file| file.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    paths.retain(|path| {
        path.extension().is_some_and(|ext| ext == "gior")
            && wanted.is_none_or(|ids| {
                path.file_stem()
                    .is_some_and(|id| ids.contains(&*id.to_string_lossy()))
            })
    });
    paths.sort();
    Ok(paths
        .into_par_iter()
        .filter_map(|path| Replay::decode(&fs::read(path).ok()?).ok())
        .filter(|replay| replay.setup.generals.len() == 2)
        .collect())
}

/// Writes what both players own every `every` ticks of each replay, for queries.
///
/// # Errors
/// Returns an error if a file cannot be read or written.
pub fn scan(folder: &Path, output: &Path, every: u32) -> Result<()> {
    let rows: Vec<String> = read_replays(folder, None)?
        .into_par_iter()
        .map(|replay| {
            let end = replay.finish();
            let winner = end
                .winning_team()
                .map_or(-1, |team| i32::from(team) - 1);
            // The recording ends at the last move, or where somebody gave up.
            let is_exit = !replay.exits.is_empty();
            let mut playback = replay.play();
            let mut text = String::new();
            while !playback.is_finished() {
                playback.tick();
                let game = playback.game();
                if !game.turn().is_multiple_of(every) && !playback.is_finished() {
                    continue;
                }
                let all = Holdings::of(game);
                let [army, land, cities] = [
                    all.army,
                    all.land.map(i64::from),
                    all.cities.map(i64::from),
                ];
                text += &format!(
                    "{},{},{},{winner},{is_exit},{},{},{},{},{},{}\n",
                    replay.id, game.turn(), end.turn(),
                    army[0], army[1], land[0], land[1], cities[0], cities[1],
                );
            }
            text
        })
        .collect();
    let mut file = fs::File::create(output)?;
    writeln!(
        file,
        "id,turn,end_turn,winner,is_exit,army0,army1,land0,land1,cities0,cities1"
    )?;
    for text in rows {
        file.write_all(text.as_bytes())?;
    }
    Ok(())
}

/// What [`collect`] draws.
pub struct Wanted {
    pub seed: u64,
    /// The positions to take from each replay at most.
    pub each: usize,
    /// The games that judge each position.
    pub games: usize,
}

/// Draws positions from the replays of a map pool and keeps those that both sides can still win.
///
/// The network continues each position for both sides. A side that wins fewer than one game in
/// eight has already lost.
///
/// # Errors
/// Returns an error if the pool or a file is damaged.
pub fn collect(
    maps: &Path,
    excluded: &[&str],
    folder: &Path,
    python: &str,
    network: &Network,
    output: &Path,
    wanted: &Wanted,
) -> Result<()> {
    let read = |path: &Path| -> Result<Vec<shuai_sim::pool::Map>> {
        Ok(serde_json::from_slice(&fs::read(path)?)?)
    };
    let ids: HashSet<String> = read(maps)?.into_iter().map(|map| map.id).collect();
    let mut banned = HashSet::new();
    for path in excluded {
        for map in read(Path::new(path))? {
            banned.insert(canonical_board_key(&map.text.parse()?));
        }
    }
    let schema = network.schema();
    let replays = read_replays(folder, Some(&ids))?;
    let found: Vec<(Position, World)> = replays
        .par_iter()
        .filter(|replay| {
            replay.setup.speed.to_bits() == 1.0_f64.to_bits()
                && !banned.contains(&canonical_board_key(&replay.setup))
        })
        .flat_map_iter(|replay| draw_positions(replay, schema, wanted))
        .collect();
    let restored = found.len();
    let games = wanted.games;
    let (positions, worlds): (Vec<Position>, Vec<World>) = found.into_iter().unzip();
    let endings = crate::rollout::finish(python, &network, &worlds, games, wanted.seed)?;
    let mut kept = Vec::new();
    let mut rejected = HashMap::<&str, usize>::new();
    for ((mut position, world), endings) in
        positions.into_iter().zip(&worlds).zip(endings.chunks(games))
    {
        let wins = |player| (endings.iter().filter(|one| one.winner == Some(player))).count();
        let mut left: Vec<u32> = (endings.iter())
            .map(|one| one.turn - world.game.turn())
            .collect();
        left.sort_unstable();
        position.odds = wins(0) as f32 / games as f32;
        if 8 * wins(0) < games || 8 * wins(1) < games {
            *rejected.entry("one side has lost").or_default() += 1;
        } else if left[games / 2] < 20 {
            *rejected.entry("the game is almost over").or_default() += 1;
        } else {
            kept.push(position);
        }
    }
    eprintln!(
        "{}",
        json!({"replays": replays.len(), "restored": restored, "kept": kept.len(), "rejected": rejected})
    );
    fs::write(output, serde_json::to_vec(&kept)?)?;
    Ok(())
}

fn draw_positions(
    replay: &Replay,
    schema: ObservationSchema,
    wanted: &Wanted,
) -> Vec<(Position, World)> {
    let end = replay.exits.first().map_or(u32::MAX, |&(_, turn)| turn);
    let end = end.min(replay.finish().turn());
    // The first turns are the opening, and the last ones only carry out the end.
    let turns: Vec<u32> = (75..end.saturating_sub(15)).collect();
    if turns.is_empty() {
        return Vec::new();
    }
    let digest = (replay.id.bytes()).fold(wanted.seed, |sum, byte| {
        sum.wrapping_mul(0x100_0000_01b3) ^ u64::from(byte)
    });
    let mut rng = Rng::with_seed(digest);
    let share = turns.len() / wanted.each;
    (0..wanted.each)
        .filter(|_| share > 0)
        .filter_map(|part| {
            let turn = turns[part * share + rng.usize(..share)];
            let mut position = Position {
                replay: replay.id.clone(),
                setup: replay.setup.clone(),
                turn,
                moves: (replay.moves.iter().copied())
                    .filter(|step| step.turn < turn)
                    .collect(),
                holdings: Holdings::default(),
                odds: 0.5,
            };
            let world = position.restore(schema, &mut rng).ok()?;
            position.holdings = Holdings::of(&world.game);
            Some((position, world))
        })
        .collect()
}

/// Reads the positions of a pool.
///
/// # Errors
/// Returns an error if the file is missing or damaged.
pub fn load(path: &Path) -> Result<Vec<Position>> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

/// Plays each position from both seats against a baseline and prints one line per game.
///
/// # Errors
/// Returns an error if a position cannot be restored or the card stops answering.
pub fn score(
    python: &str,
    positions: &[Position],
    networks: [&Network; 2],
    repeats: usize,
    seed: u64,
) -> Result<()> {
    let schemas = networks.map(Network::schema);
    if schemas[0] != schemas[1] {
        return Err("both networks must read the same observations".into());
    }
    let worlds = (positions.par_iter().enumerate())
        .map(|(index, position)| {
            position
                .restore(schemas[0], &mut Rng::with_seed(seed ^ index as u64))
                .map_err(|error| error.to_string())
        })
        .collect::<std::result::Result<Vec<World>, String>>()?;
    let endings = crate::rollout::compete(python, networks, &worlds, repeats, seed)?;
    let mut out = std::io::stdout().lock();
    for (number, ending) in endings.iter().enumerate() {
        let index = number / (2 * repeats);
        let (position, seat) = (&positions[index], number % 2);
        let odds = [position.odds, 1.0 - position.odds][seat];
        writeln!(
            out,
            "{}",
            json!({"position": index, "replay": position.replay, "turn": position.turn,
                "seat": seat, "odds": odds, "state": position.holdings.state(seat),
                "won": ending.winner == Some(seat), "drawn": ending.winner.is_none(),
                "end": ending.turn})
        )?;
    }
    Ok(())
}
