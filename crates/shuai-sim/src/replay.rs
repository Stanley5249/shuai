//! The replay files of generals.io, which its own viewer also reads.

use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use thiserror::Error;

use crate::game::{Attack, Defeat, Game, Move};
use crate::grid::Grid;
use crate::setup::{City, Setup, SetupError};

/// The version this crate writes.
const VERSION: u32 = 19;
/// The first version recorded under the current move order.
const OLDEST_VERSION: u32 = 15;

/// The fields that hold terrain and rules this crate does not simulate.
const UNSUPPORTED: [(usize, &str); 7] = [
    (16, "swamps"),
    (21, "modifiers"),
    (22, "observatories"),
    (23, "lookouts"),
    (24, "deserts"),
    (28, "tunnels"),
    (34, "strongholds"),
];

/// A replay file that cannot be played.
#[derive(Debug, Error)]
pub enum ReplayError {
    /// The bytes are not `LZString` data.
    #[error("the file is not a compressed replay")]
    Compression,
    /// The decompressed text is not a JSON array.
    #[error("the replay is not a JSON array")]
    Json(#[from] serde_json::Error),
    /// The game was recorded under older rules, or by a newer server.
    #[error("replay version {0} is not supported")]
    Version(u32),
    /// A field is missing or has another type.
    #[error("replay field {index} is malformed")]
    Field {
        /// The position in the replay's array.
        index: usize,
        /// Why it could not be read.
        #[source]
        source: serde_json::Error,
    },
    /// The game used terrain or modifiers this crate does not simulate.
    #[error("the game uses {0}, which the simulator does not support")]
    Unsupported(&'static str),
    /// A move or surrender names a player who is not in the game.
    #[error("the replay names player {0}, who is not in the game")]
    Player(usize),
    /// A self-play export cannot reproduce the recorded game.
    #[error("invalid self-play recording: {0}")]
    Recording(String),
    /// The map cannot start a game.
    #[error(transparent)]
    Setup(#[from] SetupError),
}

/// A recorded game: how it started and what every player did.
#[derive(Debug, Clone, PartialEq)]
pub struct Replay {
    /// The name of the game, which is also its file name on the site.
    pub id: String,
    /// The players' names.
    pub usernames: Vec<String>,
    /// The number of each player's color.
    pub colors: Vec<usize>,
    /// How the game started.
    pub setup: Setup,
    /// Every executed move, oldest first.
    pub moves: Vec<Move>,
    /// Who gave up and when, as in [`Game::exits`].
    pub exits: Vec<(usize, u32)>,
}

impl Replay {
    /// Records a game that started from `setup`.
    #[must_use]
    pub fn record(id: String, usernames: Vec<String>, setup: Setup, game: &Game) -> Self {
        Self {
            id,
            colors: (0..usernames.len()).collect(),
            usernames,
            setup,
            moves: game.moves().to_vec(),
            exits: game.exits().to_vec(),
        }
    }

    /// Reads a single self-play game exported by the recording SQL views.
    /// Returns its explicit end tick, including waits after the last move.
    ///
    /// # Errors
    /// Returns an error if the simulator cannot reproduce the events or result.
    pub fn from_self_play(bytes: &[u8]) -> Result<(Self, u32), ReplayError> {
        #[derive(serde::Deserialize)]
        struct Recording {
            game_id: String,
            setup: Setup,
            end_tick: u32,
            winner: Option<usize>,
            move_count: usize,
            moves: Vec<Move>,
            exits: Vec<(usize, u32)>,
        }
        let data: Recording =
            serde_json::from_slice(bytes).map_err(|e| ReplayError::Recording(e.to_string()))?;
        let grid = data.setup.grid;
        // Bound allocations and playback before accepting an uploaded file.
        if grid.width.saturating_mul(grid.height) > 65_536
            || data.end_tick > 50_002
            || data.setup.teams != [1, 2]
            || !(0.1..=25.0).contains(&data.setup.speed)
            || data
                .setup
                .cities
                .iter()
                .chain(&data.setup.neutrals)
                .any(|c| !(0..=1_000_000).contains(&c.army))
        {
            return Err(ReplayError::Recording("unsupported map or duration".into()));
        }
        data.setup.validate()?;
        if data.moves.len() != data.move_count
            || data.moves.iter().any(|m| {
                m.player >= 2
                    || m.turn >= data.end_tick
                    || m.start >= grid.size()
                    || m.end >= grid.size()
            })
            || data.exits.iter().any(|&(p, t)| p >= 2 || t > data.end_tick)
        {
            return Err(ReplayError::Recording("invalid move or exit".into()));
        }
        let replay = Self {
            id: data.game_id,
            setup: data.setup,
            moves: data.moves,
            exits: data.exits,
            usernames: vec!["P0".into(), "P1".into()],
            colors: vec![0, 1],
        };
        let mut playback = replay.play();
        for _ in 0..data.end_tick {
            if playback.game().winning_team().is_some() {
                return Err(ReplayError::Recording("end tick after victory".into()));
            }
            playback.tick_before_end();
        }
        while playback.surrender() {}
        let game = playback.game();
        if game.moves() != replay.moves
            || game.exits() != replay.exits
            || game.winning_team().map(|t| usize::from(t - 1)) != data.winner
        {
            return Err(ReplayError::Recording(
                "events or winner disagree with simulation".into(),
            ));
        }
        Ok((replay, data.end_tick))
    }

    /// Reads a `.gior` file.
    ///
    /// # Errors
    /// Returns an error for a damaged file, and for a game this crate cannot simulate.
    pub fn decode(file: &[u8]) -> Result<Self, ReplayError> {
        Self::parse(&Self::decompress(file)?)
    }

    /// Reads only the replay ID and starting position from a `.gior` file.
    ///
    /// # Errors
    /// Returns an error for damaged data or unsupported game rules.
    pub fn decode_setup(file: &[u8]) -> Result<(String, Setup), ReplayError> {
        let fields = Fields(serde_json::from_str(&Self::decompress(file)?)?);
        Ok((fields.read(1)?, fields.setup()?))
    }

    /// Returns the JSON text in a `.gior` file of any version.
    ///
    /// # Errors
    /// Returns an error if the bytes are not compressed text.
    pub fn decompress(file: &[u8]) -> Result<String, ReplayError> {
        let text = lz_str::decompress_from_uint8_array(file).ok_or(ReplayError::Compression)?;
        String::from_utf16(&text).map_err(|_| ReplayError::Compression)
    }

    /// Reads the text from [`Self::decompress`].
    ///
    /// # Errors
    /// Returns an error for damaged text, and for a game this crate cannot simulate.
    pub fn parse(text: &str) -> Result<Self, ReplayError> {
        let fields = Fields(serde_json::from_str(text)?);

        let setup = fields.setup()?;
        let in_game = |player| {
            if player < setup.generals.len() {
                Ok(player)
            } else {
                Err(ReplayError::Player(player))
            }
        };
        let moves = (fields
            .list::<(usize, usize, usize, u8, u32)>(10)?
            .into_iter())
        .map(|(player, start, end, half, turn)| {
            Ok(Move {
                player: in_game(player)?,
                start,
                end,
                half: half != 0,
                turn,
            })
        })
        .collect::<Result<_, ReplayError>>()?;
        let exits = (fields.list::<(usize, u32)>(11)?.into_iter())
            .map(|(player, turn)| Ok((in_game(player)?, turn)))
            .collect::<Result<_, ReplayError>>()?;
        let usernames: Vec<String> = fields.read(4)?;
        if usernames.len() != setup.generals.len() {
            return Err(ReplayError::Field {
                index: 4,
                source: serde::de::Error::custom("username count differs from player count"),
            });
        }
        let colors = match fields.list(18)? {
            colors if colors.is_empty() => (0..setup.generals.len()).collect(),
            colors if colors.len() == setup.generals.len() => colors,
            _ => {
                return Err(ReplayError::Field {
                    index: 18,
                    source: serde::de::Error::custom("color count differs from player count"),
                });
            }
        };
        Ok(Self {
            id: fields.read(1)?,
            usernames,
            colors,
            setup,
            moves,
            exits,
        })
    }

    /// Writes a `.gior` file, which the site's viewer can also open.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let Setup {
            grid,
            generals,
            teams,
            mountains,
            cities,
            neutrals,
            speed,
        } = &self.setup;
        let tiles = |cities: &[City]| cities.iter().map(|city| city.tile).collect::<Vec<_>>();
        let armies = |cities: &[City]| cities.iter().map(|city| city.army).collect::<Vec<_>>();
        let moves: Vec<_> = (self.moves.iter())
            .map(|step| {
                (
                    step.player,
                    step.start,
                    step.end,
                    u8::from(step.half),
                    step.turn,
                )
            })
            .collect();
        let players = generals.len();
        let empty: [u8; 0] = [];
        let fields = json!([
            VERSION,
            self.id,
            grid.width,
            grid.height,
            self.usernames,
            vec![0; players],
            tiles(cities),
            armies(cities),
            generals,
            mountains,
            moves,
            self.exits,
            teams,
            null,
            tiles(neutrals),
            armies(neutrals),
            empty,
            empty,
            self.colors,
            empty,
            [speed, &0.5, &0.5, &0.0, &0.5, &0.5, &0.0, &0.0, &0.0],
            empty,
            empty,
            empty,
            empty,
            {},
            empty,
            empty,
            empty,
            empty,
            null,
            0,
            10,
            25,
            empty,
            empty,
            null,
            null,
            null
        ]);
        lz_str::compress_to_uint8_array(&fields.to_string())
    }

    /// Plays the whole recording and returns the game as it ended.
    ///
    /// # Panics
    /// Panics if the setup was changed into one that cannot start a game.
    #[must_use]
    pub fn finish(&self) -> Game {
        let mut playback = self.play();
        while !playback.is_finished() {
            playback.tick();
        }
        playback.game
    }

    /// Starts playing the recorded game from turn 0.
    ///
    /// # Panics
    /// Panics if the setup was changed into one that cannot start a game.
    #[must_use]
    pub fn play(&self) -> Playback {
        Playback {
            game: Game::new(&self.setup).expect("a replay has a valid setup"),
            replay: self.clone(),
            next_move: 0,
            next_exit: 0,
        }
    }
}

/// A recorded game being played again.
#[derive(Debug, Clone)]
pub struct Playback {
    game: Game,
    replay: Replay,
    next_move: usize,
    next_exit: usize,
}

impl Playback {
    /// Returns the game at the current turn.
    #[must_use]
    pub fn game(&self) -> &Game {
        &self.game
    }

    /// Returns the recorded game.
    #[must_use]
    pub fn replay(&self) -> &Replay {
        &self.replay
    }

    /// Applies the next recorded surrender of the current turn.
    ///
    /// Returns `false` if none is left. [`Self::tick`] applies the rest by itself.
    pub fn surrender(&mut self) -> bool {
        self.apply_exit(false)
    }

    fn apply_exit(&mut self, before_end: bool) -> bool {
        let Some(&(player, turn)) = self.replay.exits.get(self.next_exit) else {
            return false;
        };
        if turn > self.game.turn() {
            return false;
        }
        self.next_exit += 1;
        let has_moves_now = self
            .replay
            .moves
            .get(self.next_move)
            .is_some_and(|step| step.turn <= self.game.turn());
        let has_later_exit = self
            .replay
            .exits
            .get(self.next_exit)
            .is_some_and(|&(_, next_turn)| next_turn > turn);
        if self.game.is_dead(player) {
            self.game.release_land(player);
        } else if before_end
            || self.next_move < self.replay.moves.len()
            || has_later_exit
            || self.game.will_time_out(has_moves_now)
        {
            // Moves or ticks after the exit mean the player left or timed out rather than
            // surrendering immediately.
            self.game.leave(player);
        } else {
            self.game.surrender(player);
        }
        true
    }

    /// Plays one recorded turn. Returns who lost.
    pub fn tick(&mut self) -> Vec<Defeat> {
        self.tick_inner(false)
    }

    fn tick_before_end(&mut self) -> Vec<Defeat> {
        self.tick_inner(true)
    }

    fn tick_inner(&mut self, before_end: bool) -> Vec<Defeat> {
        while self.apply_exit(before_end) {}
        while let Some(step) = self.replay.moves.get(self.next_move)
            && step.turn <= self.game.turn()
        {
            let attack = Attack {
                start: step.start,
                end: step.end,
                half: step.half,
            };
            let index = i64::try_from(self.next_move).unwrap_or(i64::MAX);
            self.game.push_attack(step.player, attack, index);
            self.next_move += 1;
        }
        self.game.tick()
    }

    /// Returns whether the game was won or the recording ends here.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        let recorded_all =
            self.next_move == self.replay.moves.len() && self.next_exit == self.replay.exits.len();
        recorded_all || self.game.winning_team().is_some()
    }
}

/// The positional fields of a replay.
struct Fields(Vec<Value>);

impl Fields {
    fn setup(&self) -> Result<Setup, ReplayError> {
        let version = self.read(0)?;
        if !(OLDEST_VERSION..=VERSION).contains(&version) {
            return Err(ReplayError::Version(version));
        }
        for (index, name) in UNSUPPORTED {
            if !self.list::<Value>(index)?.is_empty() {
                return Err(ReplayError::Unsupported(name));
            }
        }
        let cities = |tiles_idx, armies_idx| -> Result<Vec<City>, ReplayError> {
            let tiles: Vec<usize> = self.list(tiles_idx)?;
            let armies: Vec<i32> = self.list(armies_idx)?;
            if tiles.len() != armies.len() {
                return Err(ReplayError::Field {
                    index: armies_idx,
                    source: serde::de::Error::custom(
                        "tile list and army list have different lengths",
                    ),
                });
            }
            Ok(tiles
                .into_iter()
                .zip(armies)
                .map(|(tile, army)| City { tile, army })
                .collect())
        };
        let generals: Vec<usize> = self.read(8)?;
        let teams = match self.read::<Option<Vec<u8>>>(12)? {
            Some(teams) => teams,
            None => (1..).take(generals.len()).collect(),
        };
        let options: Vec<Value> = self.list(20)?;
        let setup = Setup {
            grid: Grid {
                width: self.read(2)?,
                height: self.read(3)?,
            },
            generals,
            teams,
            mountains: self.read(9)?,
            cities: cities(6, 7)?,
            neutrals: cities(14, 15)?,
            speed: options.first().and_then(Value::as_f64).unwrap_or(1.0),
        };
        setup.validate()?;

        Ok(setup)
    }

    fn read<T: DeserializeOwned>(&self, index: usize) -> Result<T, ReplayError> {
        let value = self.0.get(index).unwrap_or(&Value::Null);
        T::deserialize(value).map_err(|source| ReplayError::Field { index, source })
    }

    /// Reads a list that older versions leave out.
    fn list<T: DeserializeOwned>(&self, index: usize) -> Result<Vec<T>, ReplayError> {
        Ok(self.read::<Option<_>>(index)?.unwrap_or_default())
    }
}
