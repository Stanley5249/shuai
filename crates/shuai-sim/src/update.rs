//! The `game_update` payloads a server sends to a player.

use serde::Serialize;

use crate::game::Game;
use crate::view::{Score, Terrain};

/// One `game_update`, with the server's field names.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GameUpdate {
    /// How many turns have passed.
    pub turn: u32,
    /// How far the game has taken attacks from this player's queue.
    #[serde(rename = "attackIndex")]
    pub attack_index: i64,
    /// Each player's general, or `-1` out of sight.
    pub generals: Vec<i64>,
    /// The change of `[width, height, armies.., terrain.., tunnel limits..]`.
    pub map_diff: Vec<i64>,
    /// The change of the cities in sight.
    pub cities_diff: Vec<i64>,
    /// The change of the deserts, which stay empty.
    pub deserts_diff: Vec<i64>,
    /// The leaderboard, best player first.
    pub scores: Vec<ScoreUpdate>,
    /// Which players see each tile, sent once the whole map is shown.
    #[serde(rename = "rawVisible", skip_serializing_if = "Option::is_none")]
    pub raw_visible: Option<Vec<u32>>,
}

/// One leaderboard line of a [`GameUpdate`].
#[derive(Debug, Clone, PartialEq, Serialize)]
#[expect(missing_docs, reason = "the fields are those of `Score`")]
pub struct ScoreUpdate {
    pub i: usize,
    pub color: usize,
    pub total: i64,
    pub tiles: u32,
    pub dead: bool,
    pub has_kill: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub neutralize_in: Option<f64>,
}

impl From<Score> for ScoreUpdate {
    fn from(score: Score) -> Self {
        Self {
            i: score.player,
            color: score.player,
            total: score.army,
            tiles: score.land,
            dead: score.dead,
            has_kill: score.has_kill,
            neutralize_in: score.release_progress,
        }
    }
}

/// Builds the updates of one player or spectator, each relative to the one before.
#[derive(Debug, Clone, Default)]
pub struct Updates {
    map: Option<Vec<i64>>,
    cities: Option<Vec<i64>>,
    deserts: Option<Vec<i64>>,
}

impl Updates {
    /// Returns the next update for a player.
    ///
    /// It shows the whole map to dead players, as private rooms do, and to everyone once
    /// the game is won.
    ///
    /// # Panics
    /// Panics if there is no such player.
    pub fn next(&mut self, game: &Game, player: usize) -> GameUpdate {
        let reveal = game.is_dead(player) || game.winning_team().is_some();
        self.advance(game, player, reveal)
    }

    /// Returns the next update for a spectator, who sees the whole map.
    pub fn next_revealed(&mut self, game: &Game) -> GameUpdate {
        self.advance(game, 0, true)
    }

    fn advance(&mut self, game: &Game, player: usize, reveal: bool) -> GameUpdate {
        let view = game.view(player, reveal);
        let mut map = Vec::with_capacity(2 + 3 * view.grid.size());
        map.extend([number(view.grid.width), number(view.grid.height)]);
        map.extend(view.armies.iter().copied().map(i64::from));
        map.extend(view.terrain.iter().copied().map(Terrain::code));
        map.extend(std::iter::repeat_n(0, view.grid.size()));
        GameUpdate {
            turn: view.turn,
            attack_index: view.attack_index,
            generals: (view.generals.iter())
                .map(|general| general.map_or(-1, number))
                .collect(),
            map_diff: advance(&mut self.map, map),
            cities_diff: advance(
                &mut self.cities,
                view.cities.into_iter().map(number).collect(),
            ),
            deserts_diff: advance(&mut self.deserts, Vec::new()),
            scores: view.scores.into_iter().map(ScoreUpdate::from).collect(),
            raw_visible: reveal.then(|| game.visible.clone()),
        }
    }
}

/// Replaces the previous list and returns its difference to the new one.
fn advance(previous: &mut Option<Vec<i64>>, next: Vec<i64>) -> Vec<i64> {
    let diff = diff(previous.as_deref(), &next);
    *previous = Some(next);
    diff
}

/// Alternates the length of an unchanged run with a changed run and its values.
fn diff(old: Option<&[i64]>, new: &[i64]) -> Vec<i64> {
    let Some(old) = old.filter(|old| old.len() == new.len()) else {
        let mut whole = vec![0, number(new.len())];
        whole.extend(new);
        return whole;
    };
    let run = |from: usize, changed: bool| {
        (old[from..].iter().zip(&new[from..]))
            .take_while(|(old, new)| (old != new) == changed)
            .count()
    };
    let mut diff = Vec::new();
    let mut position = 0;
    loop {
        let same = run(position, false);
        diff.push(number(same));
        position += same;
        if position == new.len() {
            return diff;
        }
        let changed = run(position, true);
        diff.push(number(changed));
        diff.extend(&new[position..position + changed]);
        position += changed;
        if position == new.len() {
            return diff;
        }
    }
}

fn number(value: usize) -> i64 {
    i64::try_from(value).expect("map sizes fit in i64")
}
