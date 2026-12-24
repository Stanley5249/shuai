use thiserror::Error;

use crate::grid::Grid;

/// The most players a game can have, as on the live server.
pub const MAX_PLAYERS: usize = 16;

/// A neutral city and its starting army.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct City {
    /// Where the city is.
    pub tile: usize,
    /// Its starting army.
    pub army: i32,
}

/// The map and players a game starts with.
#[derive(Debug, Clone, PartialEq)]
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
    /// The player count is outside 2 to [`MAX_PLAYERS`], or the teams do not match it.
    #[error("{players} generals and {teams} teams do not make a game")]
    Players {
        /// The number of generals.
        players: usize,
        /// The number of team entries.
        teams: usize,
    },
    /// The speed is not a positive number.
    #[error("the game speed must be positive")]
    Speed,
    /// Two pieces share a tile, or a tile is outside the map.
    #[error("tile {0} is outside the map or used twice")]
    Tile(usize),
}

impl Setup {
    /// Checks that a game can start from this setup.
    pub(crate) fn validate(&self) -> Result<(), SetupError> {
        let players = self.generals.len();
        if self.grid.size() == 0 {
            return Err(SetupError::EmptyMap);
        }
        if !(2..=MAX_PLAYERS).contains(&players) || self.teams.len() != players {
            return Err(SetupError::Players {
                players,
                teams: self.teams.len(),
            });
        }
        if !(self.speed > 0.0 && self.speed.is_finite()) {
            return Err(SetupError::Speed);
        }
        let mut used = vec![false; self.grid.size()];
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
