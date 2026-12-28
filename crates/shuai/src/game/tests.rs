use std::collections::{HashMap, HashSet, VecDeque};

use serde_json::{Value, json};
use shuai_client::prelude::*;
use shuai_client::server::event::{ChessClockState, GameStartData, GameUpdateData, TilePingData};
use sioc::prelude::DynEvent;

use super::*;
use shuai_sim::prelude::{Grid, connected_mountains};

fn start() -> Box<GameStartData> {
    Box::new(
        serde_json::from_value(json!({
            "playerIndex": 0, "chat_room": "offline", "usernames": ["a", "b"],
            "game_type": "custom", "options": {}
        }))
        .unwrap(),
    )
}

fn update(map_diff: Vec<i64>, cities_diff: Vec<i64>) -> GameUpdateData {
    serde_json::from_value(json!({
        "turn": 1, "scores": [{"total": 3, "tiles": 1, "i": 0, "color": 0, "has_kill": false}],
        "attackIndex": -1, "generals": [-1, 0], "map_diff": Value::from(map_diff),
        "cities_diff": Value::from(cities_diff)
    }))
    .unwrap()
}

fn snapshot() -> Vec<i64> {
    vec![3, 2, 0, 1, 2, 3, 4, 5, -1, -2, -3, -4, 0, 1]
}

fn replace(raw: &[i64]) -> Vec<i64> {
    let mut result = vec![0, i64::try_from(raw.len()).unwrap()];
    result.extend_from_slice(raw);
    result
}

#[test]
fn rectangular_views_borrow_one_buffer_and_round_trip() {
    let map = Map::try_from(snapshot()).unwrap();
    let view = map.view();
    assert_eq!(view.armies[4], 4);
    assert_eq!(view.armies[(1, 1)], 4);
    assert_eq!(view.armies.row(1), Some(&[3, 4, 5][..]));
    assert_eq!(
        view.armies.rows().collect::<Vec<_>>(),
        [&[0, 1, 2][..], &[3, 4, 5][..]]
    );
    assert_eq!(view.terrain[(1, 0)], -4);
    assert_eq!(
        map.terrain(1, 1),
        Some(Terrain::Player(PlayerId::try_from(0).unwrap()))
    );
    assert_eq!(view.armies.get(0, 3), None);
    assert_eq!(view.armies.get(2, 0), None);
    assert_eq!(view.armies.row(2), None);
    let json = serde_json::to_string(&map).unwrap();
    assert_eq!(serde_json::from_str::<Map>(&json).unwrap(), map);
}

#[test]
fn controlled_mutation_and_numeric_contract() {
    let mut map = Map::try_from(snapshot()).unwrap();
    map.set_army(0, 1, MAX_SAFE_INTEGER).unwrap();
    assert_eq!(map.view().armies[(0, 1)], MAX_SAFE_INTEGER);
    map.set_army(2, 0, 1).unwrap_err();
    map.set_army(0, 1, MAX_SAFE_INTEGER + 1).unwrap_err();
    map.set_army(0, 1, -1).unwrap_err();
    map.set_terrain(0, 3, Terrain::Empty).unwrap_err();
    map.set_terrain(1, 2, Terrain::Fog).unwrap();
    assert_eq!(map.terrain(1, 2), Some(Terrain::Fog));
    PlayerId::try_from(-1).unwrap_err();
    serde_json::from_str::<PlayerId>("-1").unwrap_err();
    for code in -4..=2 {
        assert_eq!(i64::from(Terrain::try_from(code).unwrap()), code);
    }
    Terrain::try_from(-5).unwrap_err();
    Terrain::try_from(i64::from(i32::MAX) + 1).unwrap_err();
    for invalid in [
        vec![],
        vec![0, 1],
        vec![1, 0],
        vec![1, 1, 0],
        vec![1, 1, -1, -1],
        vec![1, 1, 0, -5],
        vec![i64::MAX, 2],
    ] {
        Map::try_from(invalid).unwrap_err();
    }
    for raw in [
        "[1.0,1,0,-1]",
        "[1,1,0.5,-1]",
        "[1,1,\"0\",-1]",
        "[1,1,9223372036854775808,-1]",
    ] {
        serde_json::from_str::<Map>(raw).unwrap_err();
    }
}

#[test]
fn checked_diff_grammar_handles_growth_shrink_and_terminal_runs() {
    for (old, diff, expected) in [
        (vec![], vec![], vec![]),
        (vec![1, 2, 3], vec![3], vec![1, 2, 3]),
        (vec![1, 2, 3], vec![1], vec![1]),
        (vec![1, 2, 3], vec![1, 1, 9, 1], vec![1, 9, 3]),
        (vec![1], vec![1, 2, 8, 9], vec![1, 8, 9]),
        (vec![1, 2], vec![0, 0, 2, 0], vec![1, 2]),
    ] {
        assert_eq!(diff::patch(&old, &diff).unwrap(), expected);
    }
    for malformed in [
        vec![-1],
        vec![4],
        vec![0, -1],
        vec![0, 2, 1],
        vec![MAX_SAFE_INTEGER + 1],
        vec![0, MAX_SAFE_INTEGER],
    ] {
        diff::patch(&[1, 2, 3], &malformed).unwrap_err();
    }
}

#[test]
fn state_is_atomic_and_resets() {
    let mut state = GameState::default();
    state
        .update(update(replace(&snapshot()), vec![]))
        .unwrap_err();
    state.start(start()).unwrap();
    assert!(state.map().is_none());
    let mut initial = update(replace(&snapshot()), vec![0, 2, 0, 5]);
    initial.deserts_diff = Some(vec![0, 1, 4]);
    state.update(initial).unwrap();
    let mut changed = update(vec![2, 1, 8, 11], vec![1]);
    changed.turn = 2;
    state.update(changed).unwrap();
    assert_eq!(state.map().unwrap().view().armies[0], 8);
    assert_eq!(state.cities(), [0]);
    let previous = state.map().unwrap().as_slice().to_vec();
    let mut invalid = update(vec![2, 1, 9, 11], vec![0, 1, 6]);
    invalid.turn = 3;
    let error = state.update(invalid).unwrap_err();
    assert_eq!((error.turn, error.field), (3, "cities_diff"));
    assert_eq!(state.map().unwrap().as_slice(), previous);
    assert_eq!(state.cities(), [0]);
    assert_eq!(state.observation().unwrap().turn, 2);
    let mut invalid = update(vec![14], vec![1]);
    invalid.scores[0].total = -2;
    state.update(invalid).unwrap_err();
    assert_eq!(state.map().unwrap().as_slice(), previous);
    state.start(start()).unwrap();
    assert!(state.map().is_none());
    assert!(state.observation().is_none());
    assert_eq!(state.cities(), &[] as &[i64]);
    assert_eq!(state.deserts(), None);
    state
        .update(update(replace(&[1, 1, 0, -1]), vec![]))
        .unwrap();
    assert_eq!(state.map().unwrap().as_slice(), [1, 1, 0, -1]);
}

#[test]
fn fractional_observations_and_hidden_scores_remain_atomic() {
    let mut state = GameState::default();
    state.start(start()).unwrap();
    let mut initial = update(replace(&snapshot()), vec![]);
    initial.attack_index = None;
    initial.scores[0].total = -1;
    initial.scores[0].tiles = -1;
    initial.scores[0].neutralize_in = Some(0.25);
    initial.stars = Some(vec![Some(12.5), None]);
    initial.uncertainties = Some(vec![Some(0.125), None]);
    initial.pings = Some(vec![TilePingData {
        tile_index: 0,
        player_color: 0,
        player_index: Some(0),
    }]);
    initial.chess_clock = Some(ChessClockState {
        player_clocks: vec![29.5],
        running_players: vec![0],
        decay_starts_at: None,
    });
    state.update(initial).unwrap();
    assert_eq!(
        state.observation().unwrap().stars,
        Some(vec![Some(12.5), None])
    );
    assert!(state.observation().unwrap().attack_index.is_none());
    assert_eq!(
        state.observation().unwrap().pings.as_ref().unwrap()[0].tile_index,
        0
    );
    for case in 0..4 {
        let mut invalid = update(vec![14], vec![]);
        match case {
            0 => invalid.stars = Some(vec![Some(12.5), Some(f64::NAN)]),
            1 => {
                invalid.pings = Some(vec![TilePingData {
                    tile_index: 6,
                    player_color: 0,
                    player_index: Some(0),
                }]);
            }
            2 => {
                invalid.chess_clock = Some(ChessClockState {
                    player_clocks: vec![f64::INFINITY],
                    running_players: vec![0],
                    decay_starts_at: None,
                });
            }
            _ => {
                invalid.chess_clock = Some(ChessClockState {
                    player_clocks: vec![1.0],
                    running_players: vec![-1],
                    decay_starts_at: None,
                });
            }
        }
        state.update(invalid).unwrap_err();
        assert_eq!(
            state.observation().unwrap().stars,
            Some(vec![Some(12.5), None])
        );
    }
}

#[test]
fn header_changes_optional_fields_and_desert_patches() {
    let mut state = GameState::default();
    let mut metadata = start();
    metadata.deserts = Some(vec![0]);
    state.start(metadata).unwrap();
    let mut first = update(replace(&snapshot()), vec![]);
    first.deserts_diff = Some(vec![1, 1, 5]);
    first.stars = Some(vec![Some(9_007_199_254_740_991.0)]);
    first.alt_stars = Some(vec![None, Some(Value::Bool(true))]);
    state.update(first).unwrap();
    assert_eq!(state.deserts(), Some(&[0, 5][..]));
    assert!(state.observation().unwrap().stars.is_some());
    state.update(update(vec![14], vec![])).unwrap();
    assert!(state.observation().unwrap().stars.is_none());
    assert_eq!(state.deserts(), Some(&[0, 5][..]));
    let mut shrink = update(replace(&[1, 1, 0, -1]), vec![]);
    shrink.deserts_diff = Some(vec![1]);
    state.update(shrink).unwrap();
    assert_eq!(state.deserts(), Some(&[0][..]));
    assert_eq!(state.map().unwrap().view().armies.width(), 1);
}

#[test]
fn an_update_checks_the_positions_that_came_before_the_map_size() {
    let mut state = GameState::default();
    let mut metadata = start();
    metadata.swamps = Some(vec![-1]);
    state.start(metadata).unwrap_err();
    let mut metadata = start();
    metadata.swamps = Some(vec![6]);
    state.start(metadata).unwrap();
    let error = state.update(update(replace(&snapshot()), vec![]));
    assert!(error.unwrap_err().to_string().contains("game_start"));
}

#[test]
fn every_rejected_update_preserves_all_committed_fields() {
    let mut state = GameState::default();
    state.start(start()).unwrap();
    let mut initial = update(replace(&snapshot()), vec![0, 1, 2]);
    initial.stars = Some(vec![Some(-9_007_199_254_740_991.0)]);
    initial.deserts_diff = Some(vec![0, 1, 4]);
    state.update(initial).unwrap();
    for case in 0..12 {
        let mut event = update(vec![2, 1, 9, 11], vec![1]);
        event.turn = 2;
        match case {
            0 => event.turn = MAX_SAFE_INTEGER + 1,
            1 => event.generals = vec![-2],
            2 => event.generals = vec![6],
            3 => event.attack_index = Some(-2),
            4 => event.raw_visible = Some(vec![MAX_SAFE_INTEGER + 1]),
            5 => event.scores[0].i = -1,
            6 => event.scores[0].neutralize_in = Some(-1.0),
            7 => event.deserts_diff = Some(vec![0, 1, 6]),
            8 => event.map_diff = vec![0, 2, 1, 1],
            9 => event.scores[0].tiles = -2,
            10 => {
                event.pings = Some(vec![TilePingData {
                    tile_index: 0,
                    player_color: 0,
                    player_index: Some(-1),
                }]);
            }
            _ => event.map_diff = vec![0, 14, 3, 2, 0, 1, 2, 3, 4, 5, -1, -2, -3, -4, 0, -5],
        }
        state.update(event).unwrap_err();
        assert_eq!(state.map().unwrap().as_slice(), snapshot());
        assert_eq!(state.cities(), [2]);
        assert_eq!(state.deserts(), Some(&[4][..]));
        assert_eq!(state.observation().unwrap().turn, 1);
        assert_eq!(
            state.observation().unwrap().stars,
            Some(vec![Some(-9_007_199_254_740_991.0)])
        );
    }
    let mut invalid_metadata = start();
    invalid_metadata.player_index = -2;
    state.start(invalid_metadata).unwrap_err();
    assert_eq!(state.map().unwrap().as_slice(), snapshot());
}

#[test]
fn initial_clock_metadata_is_validated_before_reset() {
    let mut metadata = start();
    metadata.chess_clock = Some(
        serde_json::from_value(json!({
            "playerClocks": [10.25, 20.5], "runningPlayers": [0],
            "decayStartsAt": 1_700_000_000_000.5
        }))
        .unwrap(),
    );
    metadata.chess_clock_config = Some(
        serde_json::from_value(json!({
            "clockIncrement": 2.5, "startingClock": 10.25,
            "decayBufferMs": 250.5, "dontLimitMoveSpeed": true
        }))
        .unwrap(),
    );
    let baseline = serde_json::to_value(&metadata).unwrap();
    let mut state = GameState::default();
    state.start(metadata).unwrap();
    state.update(update(replace(&snapshot()), vec![])).unwrap();
    assert_eq!(serde_json::to_value(state.metadata()).unwrap(), baseline);

    for case in 0..6 {
        let mut invalid: Box<GameStartData> = serde_json::from_value(baseline.clone()).unwrap();
        match case {
            0 => invalid.chess_clock.as_mut().unwrap().player_clocks[0] = f64::NAN,
            1 => invalid.chess_clock.as_mut().unwrap().decay_starts_at = Some(f64::INFINITY),
            2 => invalid.chess_clock.as_mut().unwrap().running_players = vec![-1],
            3 => invalid.chess_clock_config.as_mut().unwrap().clock_increment = f64::INFINITY,
            4 => invalid.chess_clock_config.as_mut().unwrap().starting_clock = f64::NEG_INFINITY,
            _ => invalid.chess_clock_config.as_mut().unwrap().decay_buffer_ms = f64::NAN,
        }
        state.start(invalid).unwrap_err();
        assert_eq!(serde_json::to_value(state.metadata()).unwrap(), baseline);
        assert_eq!(state.map().unwrap().as_slice(), snapshot());
        assert_eq!(state.observation().unwrap().turn, 1);
    }
}

#[test]
fn spectator_metadata_starts_a_game() {
    let mut state = GameState::default();
    let mut metadata = start();
    metadata.player_index = shuai_client::constants::INDEX_SPECTATOR;
    state.start(metadata).unwrap();
    state.update(update(replace(&snapshot()), vec![])).unwrap();
    assert_eq!(state.metadata().unwrap().player_index, -1);
    assert_eq!(state.map().unwrap().as_slice(), snapshot());
}

fn random_connected_map(width: usize, height: usize, seed: u64) -> Result<Map, Error> {
    let mut raw = vec![0; super::map::map_length(width, height)?];
    let grid = Grid { width, height };
    let mountains = connected_mountains(grid, seed).ok_or(Error("invalid grid"))?;
    raw[0] = i64::try_from(width).unwrap();
    raw[1] = i64::try_from(height).unwrap();
    let terrain = &mut raw[2 + grid.size()..];
    terrain.fill(-1);
    for tile in mountains {
        terrain[tile] = -2;
    }
    Map::try_from(raw)
}

#[test]
fn seeded_generation_preserves_connected_nonempty_grid() {
    random_connected_map(0, 1, 0).unwrap_err();
    random_connected_map(usize::MAX, 2, 0).unwrap_err();
    assert_eq!(
        random_connected_map(1, 1, 0).unwrap().as_slice(),
        [1, 1, 0, -1]
    );
    assert_eq!(
        random_connected_map(2, 1, 0)
            .unwrap()
            .view()
            .terrain
            .as_slice(),
        [-1, -2]
    );
    for (width, height) in [(1, 8), (8, 1), (2, 3), (9, 5)] {
        for seed in 0..20 {
            let map = random_connected_map(width, height, seed).unwrap();
            assert_eq!(map, random_connected_map(width, height, seed).unwrap());
            let terrain = map.view().terrain;
            let passable: HashSet<_> = terrain
                .as_slice()
                .iter()
                .enumerate()
                .filter_map(|(i, &code)| (code == -1).then_some(i))
                .collect();
            assert!(!passable.is_empty());
            let mut queue = VecDeque::from([*passable.iter().next().unwrap()]);
            let mut visited = HashSet::new();
            while let Some(vertex) = queue.pop_front() {
                if !visited.insert(vertex) {
                    continue;
                }
                for next in [
                    vertex.checked_sub(width),
                    (vertex + width < width * height).then_some(vertex + width),
                    (vertex % width > 0).then(|| vertex - 1),
                    (vertex % width + 1 < width).then_some(vertex + 1),
                ]
                .into_iter()
                .flatten()
                {
                    if passable.contains(&next) {
                        queue.push_back(next);
                    }
                }
            }
            assert_eq!(visited, passable);
        }
    }
}

#[test]
fn tunnel_limits_are_a_separate_optional_segment() {
    let mut raw = snapshot();
    raw.extend([0, 0, 2, 0, -1, 0]);
    let map = Map::try_from(raw).unwrap();
    let view = map.view();
    assert_eq!(view.terrain.as_slice().len(), 6);
    assert_eq!(view.terrain[(1, 2)], 1);
    let limits = view.tunnel_limits.unwrap();
    assert_eq!(limits[2], 2);
    assert_eq!(limits[(1, 1)], -1);
    let smallest = Map::try_from(vec![1, 1, 0, -1, 0]).unwrap();
    assert!(smallest.view().tunnel_limits.is_some());
    assert!(
        Map::try_from(snapshot())
            .unwrap()
            .view()
            .tunnel_limits
            .is_none()
    );
}

#[test]
fn invalid_tunnel_limits_and_lengths_are_rejected() {
    let mut raw = snapshot();
    raw.extend([0, 0, -2, 0, 0, 0]);
    Map::try_from(raw).unwrap_err();
    let mut raw = snapshot();
    raw.extend([0, 0, 0]);
    Map::try_from(raw).unwrap_err();
}

/// Decodes every packet of a live trace, and rebuilds each client's state from it.
fn replay_live_trace(name: &str, trace: &str) {
    let mut games: HashMap<String, GameState> = HashMap::new();
    let mut updates = 0;
    for line in trace.lines() {
        let line: Value = serde_json::from_str(line).unwrap();
        let Some(packet) = line["entry"]
            .get("server_event")
            .or_else(|| line["entry"].get("in"))
        else {
            continue;
        };
        let client = line["client"].as_str().unwrap().to_owned();
        let event = match DynEvent::new(packet.to_string(), None).into() {
            GeneralsIoMessage::Event(event) => event,
            other => panic!("{name}: {packet} decoded as {other:?}"),
        };
        match event {
            GeneralsIoEvent::GameStart(event) => {
                let mut game = GameState::default();
                game.start(event.payload.data).unwrap();
                games.insert(client, game);
            }
            GeneralsIoEvent::GameUpdate(event) => {
                games
                    .get_mut(&client)
                    .unwrap()
                    .update(event.payload.data)
                    .unwrap();
                updates += 1;
            }
            _ => {}
        }
    }
    assert!(updates > 0, "{name} holds no game updates");
}

macro_rules! live_trace_tests {
    ($($name:ident,)*) => {
        #[test]
        fn live_traces_decode_and_rebuild_game_state() {
            $(replay_live_trace(
                stringify!($name),
                include_str!(concat!("fixtures/live/", stringify!($name), ".jsonl")),
            );)*
        }
    };
}

live_trace_tests! {
    clear,
    disconnect_after_game,
    early,
    fifo,
    gaps,
    invalid,
    leave_after_game,
    leave_during_game,
    rematch,
    rematch_late,
    speed,
    three,
    undo,
}
