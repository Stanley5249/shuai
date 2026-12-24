//! Plans an opening from authoritative game state.

use shuai_client::constants::INDEX_SPECTATOR;
use shuai_client::server::event::GameStartData;
use shuai_sim::opening::{Opening, plan_opening};
use shuai_sim::prelude::Grid;
use thiserror::Error;

use crate::game::{GameState, Map, Terrain};

/// Why this match cannot use a planned opening.
#[derive(Debug, Error, PartialEq, Eq)]
pub(crate) enum UnsupportedGame {
    /// Chess-clock turns advance by different rules.
    #[error("chess-clock games advance turns by different rules")]
    ChessClock,
    /// A spectator cannot move.
    #[error("spectators cannot move")]
    Spectator,
    /// The update does not show the local player's general.
    #[error("the update does not show the local general")]
    GeneralNotVisible,
    /// Obstacles surround the local player's general.
    #[error("the general cannot reach any land")]
    Enclosed,
}

/// Rejects games whose rules neither a planned opening nor the fighter covers.
///
/// # Errors
/// Returns the unsupported property of the game.
pub(crate) fn check_supported(start: &GameStartData) -> Result<(), UnsupportedGame> {
    if start.player_index == INDEX_SPECTATOR {
        return Err(UnsupportedGame::Spectator);
    }
    if start.chess_clock.is_some() || start.chess_clock_config.is_some() {
        return Err(UnsupportedGame::ChessClock);
    }
    Ok(())
}

/// How many steps the planner may take to prove that nothing beats its plan. Nearly every
/// map needs less than 0.2 seconds, and the hardest ones about two, which is four turns.
/// One map in 4,000 needs more. Then the plan is still good, but not proved.
const STEPS: usize = 30_000_000;

/// Plans the opening from the first observed map.
///
/// # Errors
/// Returns an error if the general is hidden or enclosed.
pub(super) fn plan(state: &GameState) -> Result<Opening, UnsupportedGame> {
    let start = state.metadata().ok_or(UnsupportedGame::GeneralNotVisible)?;
    let observation = state
        .observation()
        .ok_or(UnsupportedGame::GeneralNotVisible)?;
    let general = usize::try_from(start.player_index)
        .ok()
        .and_then(|player| observation.generals.get(player))
        .and_then(|&general| usize::try_from(general).ok())
        .ok_or(UnsupportedGame::GeneralNotVisible)?;
    let map = state.map().ok_or(UnsupportedGame::GeneralNotVisible)?;
    let armies = map.view().armies;
    let grid = Grid {
        width: armies.width(),
        height: armies.height(),
    };
    let opening = plan_opening(
        grid,
        general,
        &passable_tiles(state, start, map),
        None,
        STEPS,
    );
    if opening.moves.is_empty() {
        return Err(UnsupportedGame::Enclosed);
    }
    Ok(opening)
}

/// Marks the unobstructed tiles that nobody owns. That excludes cities, swamps,
/// mountains, fog obstacles and players' tiles. It also excludes tunnels, because they
/// cap incoming armies, which a planned opening does not model.
fn passable_tiles(state: &GameState, start: &GameStartData, map: &Map) -> Vec<bool> {
    let view = map.view();
    let width = view.armies.width();
    let mut passable: Vec<bool> = (0..width * view.armies.height())
        .map(|tile| {
            matches!(
                map.terrain(tile / width, tile % width),
                Some(Terrain::Empty | Terrain::Fog)
            )
        })
        .collect();
    let tunnels = (view.tunnel_limits.into_iter())
        .flat_map(|limits| limits.as_slice().iter().enumerate())
        .filter(|&(_, &limit)| limit != 0)
        .map(|(tile, _)| tile);
    let blocked = (state.cities().iter())
        .chain(start.swamps.iter().flatten())
        .filter_map(|&tile| usize::try_from(tile).ok())
        .chain(tunnels);
    for tile in blocked {
        passable[tile] = false;
    }
    passable
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::test_support::game_start_data;

    fn state(terrain: &[i64], cities: &[i64], start: serde_json::Value) -> GameState {
        let size = terrain.len();
        let mut raw = vec![3, 2];
        raw.extend(std::iter::repeat_n(0, size));
        raw.extend_from_slice(terrain);
        let mut map_diff = vec![0, i64::try_from(raw.len()).unwrap()];
        map_diff.extend(raw);
        let mut cities_diff = vec![0, i64::try_from(cities.len()).unwrap()];
        cities_diff.extend_from_slice(cities);
        let mut game = GameState::default();
        game.start(Box::new(serde_json::from_value(start).unwrap()))
            .unwrap();
        game.update(
            serde_json::from_value(json!({
                "turn": 1, "scores": [], "attackIndex": 0, "generals": [0, -1],
                "map_diff": map_diff, "cities_diff": cities_diff,
                "pings": null, "chessClock": null,
            }))
            .unwrap(),
        )
        .unwrap();
        game
    }

    fn passable(state: &GameState) -> Vec<usize> {
        let tiles = passable_tiles(state, state.metadata().unwrap(), state.map().unwrap());
        (0..tiles.len()).filter(|&tile| tiles[tile]).collect()
    }

    #[test]
    fn land_excludes_obstacles_cities_swamps_and_players() {
        // Row 0: general, fog, mountain. Row 1: fog obstacle, empty, enemy.
        let game = state(&[0, -3, -2, -4, -1, 1], &[], game_start_data());
        assert_eq!(passable(&game), [1, 4]);

        let game = state(&[0, -3, -3, -3, -3, -3], &[4], game_start_data());
        assert_eq!(passable(&game), [1, 2, 3, 5]);

        let mut swamps = game_start_data();
        swamps["swamps"] = json!([1]);
        let game = state(&[0, -3, -3, -3, -3, -3], &[], swamps);
        assert_eq!(passable(&game), [2, 3, 4, 5]);
    }

    #[test]
    fn land_excludes_tunnels_seen_or_under_fog() {
        let mut game = GameState::default();
        game.start(Box::new(serde_json::from_value(game_start_data()).unwrap()))
            .unwrap();
        let mut map_diff = vec![0, 20, 3, 2];
        map_diff.extend([1, 0, 0, 0, 0, 0]);
        map_diff.extend([0, -3, -3, -3, -3, -3]);
        map_diff.extend([0, 2, 0, 0, -1, 0]);
        game.update(
            serde_json::from_value(json!({
                "turn": 1, "scores": [], "attackIndex": 0, "generals": [0, -1],
                "map_diff": map_diff, "cities_diff": [0, 0],
                "pings": null, "chessClock": null,
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(passable(&game), [2, 3, 5]);
    }

    #[test]
    fn chess_clock_and_spectator_games_are_unsupported() {
        let mut clock = game_start_data();
        clock["chessClockConfig"] = json!({
            "clockIncrement": 1.0, "startingClock": 1.0, "decayBufferMs": 1.0,
            "dontLimitMoveSpeed": false,
        });
        let clock: GameStartData = serde_json::from_value(clock).unwrap();
        assert_eq!(check_supported(&clock), Err(UnsupportedGame::ChessClock));

        let mut spectator = game_start_data();
        spectator["playerIndex"] = json!(-1);
        let spectator: GameStartData = serde_json::from_value(spectator).unwrap();
        assert_eq!(check_supported(&spectator), Err(UnsupportedGame::Spectator));

        let normal: GameStartData = serde_json::from_value(game_start_data()).unwrap();
        assert_eq!(check_supported(&normal), Ok(()));
    }
}
