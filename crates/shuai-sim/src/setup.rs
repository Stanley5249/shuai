use std::fmt;
use std::str::FromStr;

use thiserror::Error;

use crate::grid::Grid;

/// The most players a game can have, as on the live server.
pub const MAX_PLAYERS: usize = 16;

/// A neutral city and its starting army.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct City {
    /// Where the city is.
    pub tile: usize,
    /// Its starting army.
    pub army: i32,
}

/// The map and players a game starts with.
///
/// Its text form has one line per row and one word per tile: `.` is empty, `#` a
/// mountain, `40` a city with that army, `n40` a neutral army without a city, and the
/// letters from `A` are the generals of each player. The text leaves out teams and
/// speed, so reading it puts every player on its own team at speed 1.
///
/// ```
/// use shuai_sim::prelude::*;
///
/// let setup: Setup = "A . 40\n. # B".parse()?;
/// assert_eq!(setup.generals, [0, 5]);
/// assert_eq!(setup.to_string(), " A  . 40\n .  #  B\n");
/// # Ok::<(), SetupError>(())
/// ```
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Setup {
    /// The map's dimensions.
    pub grid: Grid,
    /// Each player's general.
    pub generals: Vec<usize>,
    /// Each player's team. Players with equal numbers are allies.
    pub teams: Vec<u8>,
    /// Impassable tiles.
    pub mountains: Vec<usize>,
    /// Neutral cities.
    pub cities: Vec<City>,
    /// Neutral armies that are not cities.
    pub neutrals: Vec<City>,
    /// Game speed, which sets how many turns a surrendered player's land stays.
    pub speed: f64,
}

/// A map or player list that no game can start from.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SetupError {
    /// The map has no tiles.
    #[error("the map has no tiles")]
    EmptyMap,
    /// The player count is outside 2 to 16, or the teams do not match it.
    #[error("a game needs 2 to 16 generals with a team each, not {players} with {teams}")]
    Players {
        /// The number of generals.
        players: usize,
        /// The number of team entries.
        teams: usize,
    },
    /// Nobody has an opponent.
    #[error("a game needs at least two teams")]
    OneTeam,
    /// The speed is not a positive number.
    #[error("the game speed must be positive")]
    Speed,
    /// Two pieces share a tile, or a tile is outside the map.
    #[error("tile {0} is outside the map or used twice")]
    Tile(usize),
    /// A city or neutral tile has a negative army.
    #[error("tile army {0} cannot be negative")]
    Army(i32),
    /// A row of a text map has more or fewer tiles than the first one.
    #[error("row {0} of the map does not have as many tiles as the first")]
    Row(usize),
    /// A word of a text map names no tile.
    #[error("`{0}` is not a tile")]
    Word(String),
    /// A text map skips a letter or repeats one.
    #[error("the generals are not the letters from A on, each used once")]
    Generals,
}

/// Checks that these teams can play against each other.
///
/// # Errors
/// Returns an error unless there are 2 to 16 players on at least two teams.
pub fn check_teams(teams: &[u8]) -> Result<(), SetupError> {
    let players = teams.len();
    if !(2..=MAX_PLAYERS).contains(&players) {
        return Err(SetupError::Players {
            players,
            teams: players,
        });
    }
    if teams.iter().all(|team| *team == teams[0]) {
        return Err(SetupError::OneTeam);
    }
    Ok(())
}

impl Setup {
    /// Checks that a game can start from this setup.
    pub(crate) fn validate(&self) -> Result<(), SetupError> {
        let players = self.generals.len();
        if self.grid.size() == 0 {
            return Err(SetupError::EmptyMap);
        }
        if self.teams.len() != players {
            return Err(SetupError::Players {
                players,
                teams: self.teams.len(),
            });
        }
        check_teams(&self.teams)?;
        if !(self.speed > 0.0 && self.speed.is_finite()) {
            return Err(SetupError::Speed);
        }
        let mut used = vec![false; self.grid.size()];
        for city in self.cities.iter().chain(&self.neutrals) {
            if city.army < 0 {
                return Err(SetupError::Army(city.army));
            }
        }
        let armies = self.cities.iter().chain(&self.neutrals);
        for tile in (self.generals.iter().chain(&self.mountains).copied())
            .chain(armies.map(|city| city.tile))
        {
            match used.get_mut(tile) {
                Some(used @ false) => *used = true,
                _ => return Err(SetupError::Tile(tile)),
            }
        }
        Ok(())
    }
}

impl FromStr for Setup {
    type Err = SetupError;

    fn from_str(text: &str) -> Result<Self, SetupError> {
        let rows: Vec<Vec<&str>> = (text.lines())
            .map(|line| line.split_whitespace().collect())
            .filter(|row: &Vec<_>| !row.is_empty())
            .collect();
        let width = rows.first().ok_or(SetupError::EmptyMap)?.len();
        if let Some(row) = rows.iter().position(|row| row.len() != width) {
            return Err(SetupError::Row(row + 1));
        }
        let mut generals = Vec::new();
        let mut mountains = Vec::new();
        let mut cities = Vec::new();
        let mut neutrals = Vec::new();
        for (tile, word) in rows.iter().flatten().enumerate() {
            let army = |digits: &str| {
                let army = digits.parse().ok().filter(|army| *army >= 0);
                army.ok_or_else(|| SetupError::Word((*word).to_owned()))
            };
            match word.as_bytes() {
                b"." => {}
                b"#" => mountains.push(tile),
                &[letter @ b'A'..=b'P'] => generals.push((letter, tile)),
                [b'n', ..] => neutrals.push(City {
                    tile,
                    army: army(&word[1..])?,
                }),
                _ => cities.push(City {
                    tile,
                    army: army(word)?,
                }),
            }
        }
        generals.sort_unstable();
        if !(generals.iter().zip(b'A'..)).all(|(general, letter)| general.0 == letter) {
            return Err(SetupError::Generals);
        }
        let setup = Self {
            grid: Grid {
                width,
                height: rows.len(),
            },
            teams: (1..).take(generals.len()).collect(),
            generals: generals.into_iter().map(|(_, tile)| tile).collect(),
            mountains,
            cities,
            neutrals,
            speed: 1.0,
        };
        setup.validate()?;
        Ok(setup)
    }
}

impl fmt::Display for Setup {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut words = vec![".".to_owned(); self.grid.size()];
        for &tile in &self.mountains {
            "#".clone_into(&mut words[tile]);
        }
        for city in &self.cities {
            words[city.tile] = city.army.to_string();
        }
        for neutral in &self.neutrals {
            words[neutral.tile] = format!("n{}", neutral.army);
        }
        for (letter, &tile) in ('A'..).zip(&self.generals) {
            words[tile] = letter.to_string();
        }
        let width = words.iter().map(String::len).max().unwrap_or(0);
        for row in words.chunks(self.grid.width.max(1)) {
            let row: Vec<_> = row.iter().map(|word| format!("{word:>width$}")).collect();
            writeln!(formatter, "{}", row.join(" "))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{City, Setup, SetupError, check_teams};
    use crate::game::Game;
    use crate::generate::random_map;

    #[test]
    fn a_generated_map_survives_its_text_form() {
        let teams: Vec<u8> = (1..=16).collect();
        let mut setup = random_map(&teams, 5);
        // The text does not tell the order of the cities.
        setup.cities.sort_unstable_by_key(|city| city.tile);
        let tile = setup.mountains.pop().unwrap();
        setup.neutrals.push(City { tile, army: 105 });
        assert_eq!(setup.to_string().parse(), Ok(setup));
    }

    #[test]
    fn text_that_is_not_a_map_says_what_is_wrong() {
        for (text, error) in [
            (" \n", SetupError::EmptyMap),
            ("A B\n.", SetupError::Row(2)),
            ("A B ?", SetupError::Word("?".to_owned())),
            ("A B -4", SetupError::Word("-4".to_owned())),
            ("A C", SetupError::Generals),
            ("A B A", SetupError::Generals),
            (
                "A .",
                SetupError::Players {
                    players: 1,
                    teams: 1,
                },
            ),
        ] {
            assert_eq!(text.parse::<Setup>(), Err(error), "{text}");
        }
    }
    #[test]
    fn a_setup_that_cannot_start_a_game_says_why() {
        let players = |players, teams| SetupError::Players { players, teams };
        for (change, error) in [
            (|setup| setup.grid.width = 0, SetupError::EmptyMap),
            (|setup| setup.teams = vec![1; 3], players(2, 3)),
            (|setup| setup.teams = vec![1; 2], SetupError::OneTeam),
            (|setup| setup.speed = 0.0, SetupError::Speed),
            (|setup| setup.speed = f64::INFINITY, SetupError::Speed),
            (|setup| setup.mountains = vec![2, 2], SetupError::Tile(2)),
            (|setup| setup.mountains = vec![4], SetupError::Tile(4)),
        ] as [(fn(&mut Setup), _); 7]
        {
            let mut setup: Setup = "A B 0 n0".parse().unwrap();
            assert_eq!(Game::new(&setup).unwrap().player_count(), 2);
            change(&mut setup);
            assert_eq!(Game::new(&setup).err(), Some(error));
        }
        let teams: Vec<u8> = (0..17).collect();
        assert_eq!(check_teams(&teams[..16]), Ok(()));
        assert_eq!(check_teams(&teams), Err(players(17, 17)));
    }
}
