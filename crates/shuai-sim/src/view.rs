use std::cmp::Reverse;

use crate::game::Game;
use crate::grid::Grid;

/// What a tile holds, as far as the observer knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Terrain {
    /// A tile nobody owns, which may be a city.
    Empty,
    /// An impassable tile.
    Mountain,
    /// A tile out of sight.
    Fog,
    /// A mountain or city out of sight.
    FogObstacle,
    /// A tile owned by this player.
    Player(u8),
}

impl Terrain {
    /// Returns the number the server sends for this terrain.
    #[must_use]
    pub fn code(self) -> i64 {
        match self {
            Self::Empty => -1,
            Self::Mountain => -2,
            Self::Fog => -3,
            Self::FogObstacle => -4,
            Self::Player(player) => i64::from(player),
        }
    }
}

/// One player's line on the leaderboard, which everyone can see.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Score {
    /// Whose score it is.
    pub player: usize,
    /// The player's whole army.
    pub army: i64,
    /// How many tiles the player owns.
    pub land: u32,
    /// Whether the player surrendered or lost its general.
    pub dead: bool,
    /// Whether the player took a general.
    pub has_kill: bool,
    /// How much of the time before a surrendered player's land is released has passed.
    pub release_progress: Option<f64>,
}

/// What one player knows after a turn.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct View {
    /// Whose view it is.
    pub player: usize,
    /// The map's dimensions.
    pub grid: Grid,
    /// How many turns have passed.
    pub turn: u32,
    /// The army on each tile, or 0 out of sight.
    pub armies: Vec<i32>,
    /// What each tile holds.
    pub terrain: Vec<Terrain>,
    /// The cities in sight.
    pub cities: Vec<usize>,
    /// Each player's general, if it is in sight.
    pub generals: Vec<Option<usize>>,
    /// The leaderboard, best player first.
    pub scores: Vec<Score>,
    /// How far the game has taken attacks from this player's queue.
    pub attack_index: i64,
}

impl View {
    /// Returns whether the viewer owns a tile.
    #[must_use]
    pub fn is_mine(&self, tile: usize) -> bool {
        self.owner(tile) == Some(self.player)
    }

    /// Returns who is seen owning a tile.
    #[must_use]
    pub fn owner(&self, tile: usize) -> Option<usize> {
        match self.terrain[tile] {
            Terrain::Player(player) => Some(usize::from(player)),
            _ => None,
        }
    }
}

impl Game {
    /// Returns what a player sees, or the whole map if `reveal` is set.
    ///
    /// # Panics
    /// Panics if there is no such player.
    #[must_use]
    pub fn view(&self, player: usize, reveal: bool) -> View {
        let mut out = View {
            player,
            grid: self.grid,
            turn: self.turn,
            armies: Vec::with_capacity(self.armies.len()),
            terrain: Vec::with_capacity(self.terrain.len()),
            cities: Vec::new(),
            generals: Vec::with_capacity(self.players.len()),
            scores: Vec::with_capacity(self.players.len()),
            attack_index: self.players[player].attack_index,
        };
        self.view_into(player, reveal, &mut out);
        out
    }

    /// Writes what a player sees into `out`, reusing its buffers.
    ///
    /// # Panics
    /// Panics if there is no such player.
    pub fn view_into(&self, player: usize, reveal: bool, out: &mut View) {
        let sees = |tile: usize| reveal || self.visible[tile] & 1 << player != 0;
        out.player = player;
        out.grid = self.grid;
        out.turn = self.turn;
        out.attack_index = self.players[player].attack_index;
        out.terrain.clear();
        out.terrain.extend(
            self.terrain
                .iter()
                .enumerate()
                .map(|(tile, &terrain)| match terrain {
                    terrain if sees(tile) => terrain,
                    Terrain::Mountain => Terrain::FogObstacle,
                    _ => Terrain::Fog,
                }),
        );
        for &city in &self.cities {
            if out.terrain[city] == Terrain::Fog && !self.is_unnoticed(city, player) {
                out.terrain[city] = Terrain::FogObstacle;
            }
        }
        out.armies.clear();
        out.armies.extend(
            self.armies
                .iter()
                .enumerate()
                .map(|(tile, &army)| if sees(tile) { army } else { 0 }),
        );
        out.cities.clear();
        out.cities
            .extend(self.cities.iter().copied().filter(|&city| sees(city)));
        out.generals.clear();
        out.generals.extend(
            self.players
                .iter()
                .map(|p| p.general.filter(|&general| sees(general))),
        );
        self.scores_into(&mut out.scores);
    }

    /// Returns the leaderboard, best player first.
    #[must_use]
    pub fn scores(&self) -> Vec<Score> {
        let mut scores = Vec::with_capacity(self.players.len());
        self.scores_into(&mut scores);
        scores
    }

    /// Writes the leaderboard into `scores`, reusing its allocation.
    pub(crate) fn scores_into(&self, scores: &mut Vec<Score>) {
        scores.clear();
        let mut totals = [(0_i64, 0_u32); crate::setup::MAX_PLAYERS];
        for (terrain, &army) in self.terrain.iter().zip(&self.armies) {
            if let Terrain::Player(player) = *terrain {
                let total = &mut totals[usize::from(player)];
                total.0 += i64::from(army);
                total.1 += 1;
            }
        }
        for (index, player) in self.players.iter().enumerate() {
            let (army, land) = totals[index];
            scores.push(Score {
                player: index,
                army,
                land,
                dead: player.dead,
                has_kill: player.has_kill,
                release_progress: player
                    .surrender
                    .filter(|_| land > 0)
                    .map(|(start, end)| progress(start, end, self.turn)),
            });
        }
        scores.sort_by_key(|score| {
            let died = self.deaths.iter().position(|&dead| dead == score.player);
            // The army and land of the dead do not rank them, only how long they lasted.
            let size = died.map_or((score.army, score.land), |_| (0, 0));
            (
                !score.has_kill,
                died.map(Reverse),
                Reverse(size),
                score.player,
            )
        });
    }

    /// Returns whether a fallen general became this city without the player seeing it.
    fn is_unnoticed(&self, city: usize, player: usize) -> bool {
        (self.players.iter()).any(|other| {
            other.general.is_none() && other.home == city && other.home_seen & 1 << player == 0
        })
    }
}

/// Returns how far `turn` is from `start` to `end`, rounded to a hundredth in `[0.0, 1.0]`.
fn progress(start: u32, end: u32, turn: u32) -> f64 {
    if end <= start {
        return 1.0;
    }
    let elapsed = turn.saturating_sub(start).min(end - start);
    (100.0 * f64::from(elapsed) / f64::from(end - start)).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::progress;

    #[test]
    fn release_progress_stays_in_unit_interval_even_for_zero_duration() {
        assert!((progress(10, 10, 10) - 1.0).abs() < 1e-9);
        assert!((progress(20, 10, 20) - 1.0).abs() < 1e-9);
        assert!((progress(10, 60, 35) - 0.5).abs() < 1e-9);
        assert!((progress(10, 60, 10) - 0.0).abs() < 1e-9);
    }
}
