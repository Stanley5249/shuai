//! Midgame positions that games can restart from.
//!
//! A position keeps the setup and the moves that led to it. Playing the moves again gives both
//! players the memory they had, and nothing of what the recorded players did later.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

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
pub const LIMIT: u32 = 2000;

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
    /// Moves that won more often than those of the network.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<Plan>,
}

/// What one player does with one stack, a tile per turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Plan {
    pub player: usize,
    pub tiles: Vec<usize>,
}

impl Position {
    /// Plays the moves again and returns the position with the memory of both players.
    ///
    /// # Errors
    /// Returns an error if the simulator does not repeat the recorded moves.
    pub fn restore(&self, schema: ObservationSchema, rng: &mut Rng) -> Result<World> {
        let mut game = Game::new(&self.setup)?;
        let mut seats = [0, 1].map(|player| Seat::new(&game, player, rng).with_schema(schema));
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
            let winner = end.winning_team().map_or(-1, |team| i32::from(team) - 1);
            // The recording ends at the last move, or where somebody gave up.
            let homes = &replay.setup.generals;
            let distance = replay.setup.grid.distance(homes[0], homes[1]);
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
                let [army, land, cities] =
                    [all.army, all.land.map(i64::from), all.cities.map(i64::from)];
                writeln!(
                    text,
                    "{},{distance},{},{},{winner},{is_exit},{},{},{},{},{},{}",
                    replay.id,
                    game.turn(),
                    end.turn(),
                    army[0],
                    army[1],
                    land[0],
                    land[1],
                    cities[0],
                    cities[1],
                )
                .expect("a string always grows");
            }
            text
        })
        .collect();
    let mut file = fs::File::create(output)?;
    writeln!(
        file,
        "id,distance,turn,end_turn,winner,is_exit,army0,army1,land0,land1,cities0,cities1"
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
    let every: Vec<&World> = worlds.iter().collect();
    let endings = crate::rollout::finish(python, network, &every, games, wanted.seed, |_, _| None)?;
    let mut kept = Vec::new();
    let mut rejected = HashMap::<&str, usize>::new();
    for ((mut position, world), endings) in positions
        .into_iter()
        .zip(&worlds)
        .zip(endings.chunks(games))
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
                plan: None,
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

/// What a stack could do instead of buying a city.
const PLANS: [&str; 5] = ["policy", "buy", "press", "expand", "home"];

/// A stack that can afford a city that its player knows.
struct Offer {
    position: usize,
    player: usize,
    city: usize,
    price: i32,
    stack: i32,
    /// Steps on the true board from the stack to the nearest enemy tile, for analysis only.
    enemy_steps: usize,
    /// The largest enemy army within eight steps of our general, for analysis only.
    threat: i32,
    /// The tiles that the stack visits under each plan. The policy has none.
    routes: Vec<Vec<usize>>,
}

/// Returns the steps to every tile that `is_open` lets an army cross, and where each came from.
fn walk(grid: Grid, start: usize, is_open: impl Fn(usize) -> bool) -> Vec<Option<(usize, usize)>> {
    let mut steps = vec![None; grid.size()];
    steps[start] = Some((0, start));
    let mut queue = std::collections::VecDeque::from([start]);
    while let Some(tile) = queue.pop_front() {
        let (count, _) = steps[tile].expect("the queue holds reached tiles");
        for near in grid.neighbors(tile) {
            if steps[near].is_none() && is_open(near) {
                steps[near] = Some((count + 1, tile));
                queue.push_back(near);
            }
        }
    }
    steps
}

fn route(steps: &[Option<(usize, usize)>], end: usize) -> Vec<usize> {
    let mut tiles = vec![end];
    while let Some((1.., before)) = steps[tiles[tiles.len() - 1]] {
        tiles.push(before);
    }
    tiles.reverse();
    tiles
}

#[expect(clippy::too_many_lines, reason = "the plans share one set of paths")]
fn find_offer(position: usize, world: &World, player: usize) -> Option<Offer> {
    let World { game, seats } = world;
    let observer = &seats[player].observer;
    let grid = game.grid();
    let me = u8::try_from(player).expect("two players");
    let knows = |tile| observer.remembered_terrain(tile);
    let is_mine = |tile| knows(tile) == Terrain::Player(me);
    let is_enemy = |tile| knows(tile) == Terrain::Player(1 - me);
    let is_open = |tile| {
        (is_mine(tile) || knows(tile) == Terrain::Empty) && !observer.is_known_city(tile)
            || is_mine(tile)
    };
    let home =
        (0..grid.size()).find(|&tile| game.view(player, false).generals[player] == Some(tile))?;
    let stack = (0..grid.size())
        .rev()
        .filter(|&tile| tile != home && is_mine(tile) && (30..=80).contains(&game.army(tile)))
        .max_by_key(|&tile| game.army(tile))?;
    let steps = walk(grid, stack, is_open);
    let (length, city, before) = (0..grid.size())
        .filter(|&tile| {
            observer.is_known_city(tile) && knows(tile) == Terrain::Empty && observer.is_seen(tile)
        })
        .filter_map(|city| {
            let (count, before) = (grid.neighbors(city))
                .filter_map(|near| Some((steps[near]?.0, near)))
                .min()?;
            Some((count + 1, city, before))
        })
        .min()?;
    let mut buy = route(&steps, before);
    buy.push(city);
    // Every step leaves one army behind, and neutral land adds nothing.
    let mut army = game.army(stack);
    for &tile in &buy[1..buy.len() - 1] {
        army += if is_mine(tile) {
            observer.remembered_army(tile) - 1
        } else {
            -1
        };
    }
    let price = observer.remembered_army(city);
    if length > 8 || army < price + 2 {
        return None;
    }
    let cut = |mut tiles: Vec<usize>| {
        tiles.truncate(length + 1);
        tiles
    };
    // Enemy land blocks no one, so the attack may cross it.
    let forward = walk(grid, stack, |tile| is_open(tile) || is_enemy(tile));
    let nearest = |wanted: &dyn Fn(usize) -> bool| {
        (0..grid.size())
            .filter(|&tile| wanted(tile))
            .filter_map(|tile| Some((forward[tile]?.0, tile)))
            .min()
            .map(|(_, tile)| tile)
    };
    let press = match observer.enemy_home() {
        Some(general) => general,
        None => nearest(&is_enemy)?,
    };
    forward[press]?;
    let mut expand = vec![stack];
    while expand.len() <= length {
        let last = expand[expand.len() - 1];
        let from = walk(grid, last, is_open);
        let Some((_, tile)) = (0..grid.size())
            .filter(|tile| !is_mine(*tile) && !expand.contains(tile))
            .filter_map(|tile| Some((from[tile]?.0, tile)))
            .min()
        else {
            break;
        };
        expand.extend_from_slice(&route(&from, tile)[1..]);
    }
    let true_steps = walk(grid, stack, |tile| {
        game.owner(tile).is_some()
            || !matches!(game.view(player, true).terrain[tile], Terrain::Mountain)
    });
    let home_steps = walk(grid, home, |_| true);
    let enemy = |tile: &usize| game.owner(*tile) == Some(1 - player);
    Some(Offer {
        position,
        player,
        city,
        price,
        stack: game.army(stack),
        enemy_steps: (0..grid.size())
            .filter(enemy)
            .filter_map(|tile| Some(true_steps[tile]?.0))
            .min()?,
        threat: (0..grid.size())
            .filter(enemy)
            .filter(|&tile| home_steps[tile].is_some_and(|(count, _)| count <= 8))
            .map(|tile| game.army(tile))
            .max()
            .unwrap_or(0),
        routes: vec![
            Vec::new(),
            buy,
            cut(route(&forward, press)),
            cut(expand),
            cut(route(&steps, home)),
        ],
    })
}

/// The outcome of the games that followed one plan.
#[derive(Default, Clone, Copy)]
struct Outcome {
    won: f32,
    bought: f32,
    ended_before_payback: f32,
}

/// Every affordable city of some positions, ready to play.
struct Market<'a> {
    positions: &'a [Position],
    worlds: Vec<World>,
    offers: Vec<Offer>,
}

impl<'a> Market<'a> {
    fn open(positions: &'a [Position], schema: ObservationSchema, seed: u64) -> Result<Self> {
        let worlds = (positions.par_iter().enumerate())
            .map(|(index, position)| {
                position
                    .restore(schema, &mut Rng::with_seed(seed ^ index as u64))
                    .map_err(|error| error.to_string())
            })
            .collect::<std::result::Result<Vec<World>, String>>()?;
        let offers = (worlds.par_iter().enumerate())
            .flat_map_iter(|(index, world)| {
                [0, 1]
                    .into_iter()
                    .filter_map(move |player| find_offer(index, world, player))
            })
            .collect();
        Ok(Self {
            positions,
            worlds,
            offers,
        })
    }

    /// Plays `games` games for each case, which names an offer and one of [`PLANS`].
    fn play(
        &self,
        python: &str,
        network: &Network,
        cases: &[(usize, usize)],
        games: usize,
        seed: u64,
    ) -> Result<Vec<Outcome>> {
        let worlds: Vec<&World> = (cases.iter())
            .map(|&(offer, _)| &self.worlds[self.offers[offer].position])
            .collect();
        let bought: Vec<AtomicBool> = (0..cases.len() * games)
            .map(|_| AtomicBool::new(false))
            .collect();
        let order = |number: usize, game: &Game| {
            let (offer, plan) = cases[number / games];
            let offer = &self.offers[offer];
            let ticks = (game.turn() - self.positions[offer.position].turn) as usize;
            if ticks <= 30 && game.owner(offer.city) == Some(offer.player) {
                bought[number].store(true, Ordering::Relaxed);
            }
            let &[start, end] = offer.routes[plan].get(ticks..ticks + 2)? else {
                return None;
            };
            let can_move = game.owner(start) == Some(offer.player) && game.army(start) > 1;
            can_move.then_some((
                offer.player,
                Some(Attack {
                    start,
                    end,
                    half: false,
                }),
            ))
        };
        let endings = crate::rollout::finish(python, network, &worlds, games, seed, order)?;
        let outcomes = (cases.iter())
            .zip(endings.chunks(games).zip(bought.chunks(games)))
            .map(|(&(offer, _), (endings, bought))| {
                let offer = &self.offers[offer];
                let payback = self.positions[offer.position].turn
                    + u32::try_from(offer.routes[1].len()).expect("routes are short")
                    + 2 * offer.price.max(0).cast_unsigned();
                let share = |count: usize| count as f32 / games as f32;
                let count = |wanted: &dyn Fn(&Ending) -> bool| {
                    share(endings.iter().filter(|one| wanted(one)).count())
                };
                Outcome {
                    won: count(&|one| one.winner == Some(offer.player)),
                    bought: share(
                        (bought.iter())
                            .filter(|one| one.load(Ordering::Relaxed))
                            .count(),
                    ),
                    ended_before_payback: count(&|one| one.turn < payback),
                }
            })
            .collect();
        Ok(outcomes)
    }
}

/// Continues every affordable city with each of [`PLANS`] and prints how the games went.
///
/// # Errors
/// Returns an error if a position cannot be restored or the card stops answering.
pub fn trade(
    python: &str,
    positions: &[Position],
    network: &Network,
    games: usize,
    seed: u64,
) -> Result<()> {
    let market = Market::open(positions, network.schema(), seed)?;
    let cases: Vec<(usize, usize)> = (0..market.offers.len())
        .flat_map(|offer| (0..PLANS.len()).map(move |plan| (offer, plan)))
        .collect();
    let outcomes = market.play(python, network, &cases, games, seed)?;
    let mut out = std::io::stdout().lock();
    for (&(offer, plan), outcome) in cases.iter().zip(outcomes) {
        let offer = &market.offers[offer];
        let position = &positions[offer.position];
        writeln!(
            out,
            "{}",
            json!({"replay": position.replay, "turn": position.turn, "seat": offer.player,
                "plan": PLANS[plan], "state": position.holdings.state(offer.player),
                "city": offer.city, "price": offer.price, "stack": offer.stack,
                "steps": offer.routes[1].len() - 1, "enemy_steps": offer.enemy_steps,
                "threat": offer.threat, "won": outcome.won, "bought": outcome.bought,
                "ended_before_payback": outcome.ended_before_payback})
        )?;
    }
    Ok(())
}

/// Writes a pool in which positions carry the purchase of a city if it wins more games.
///
/// A purchase must beat the network by a tenth of the games twice. The second set is fresh and
/// twice as large, because the first one also picks purchases that were only lucky.
///
/// # Errors
/// Returns an error if a position cannot be restored or the card stops answering.
pub fn plan(
    python: &str,
    positions: &[Position],
    network: &Network,
    output: &Path,
    games: usize,
    seed: u64,
) -> Result<()> {
    const GAIN: f32 = 0.1;
    let market = Market::open(positions, network.schema(), seed)?;
    let mut offers: Vec<usize> = (0..market.offers.len()).collect();
    let mut gains = Vec::new();
    for look in 1..=2 {
        let cases: Vec<(usize, usize)> = (offers.iter())
            .flat_map(|&offer| [(offer, 0), (offer, 1)])
            .collect();
        let outcomes = market.play(python, network, &cases, look * games, seed + look as u64)?;
        gains = (outcomes.as_chunks::<2>().0.iter())
            .map(|[policy, buy]| buy.won - policy.won)
            .collect();
        let mean = gains.iter().sum::<f32>() / gains.len().max(1) as f32;
        eprintln!(
            "{}",
            json!({"look": look, "offers": offers.len(), "mean_gain": mean})
        );
        (offers, gains) = (offers.into_iter().zip(gains))
            .filter(|&(_, gain)| gain >= GAIN)
            .unzip();
    }
    eprintln!("{}", json!({"plans": offers.len(), "gains": gains}));
    let mut pool = positions.to_vec();
    for offer in offers {
        let offer = &market.offers[offer];
        pool[offer.position].plan = Some(Plan {
            player: offer.player,
            tiles: offer.routes[1].clone(),
        });
    }
    fs::write(output, serde_json::to_vec(&pool)?)?;
    Ok(())
}
