//! Repeats games recorded on the live server and compares every update.

#![expect(
    clippy::unwrap_used,
    reason = "Clippy does not see that these helpers are tests"
)]

use std::collections::{HashMap, VecDeque};
use std::path::Path;

use serde_json::{Value, json};
use shuai_sim::prelude::*;

const CAPTURES: [&str; 13] = [
    "clear",
    "disconnect_after_game",
    "early",
    "fifo",
    "gaps",
    "invalid",
    "leave_after_game",
    "leave_during_game",
    "rematch",
    "rematch_late",
    "speed",
    "three",
    "undo",
];

fn replay(name: &str) -> Replay {
    let path = format!("tests/fixtures/{name}.gior");
    let file = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap();
    Replay::decode(&file).unwrap()
}

/// A simulated game and every update it has sent.
struct Simulation {
    game: Game,
    /// Who gives up and when. Captures log some clients late, so their order of commands
    /// does not tell.
    exits: VecDeque<(usize, u32)>,
    updates: Vec<Updates>,
    sent: Vec<Vec<Value>>,
}

impl Simulation {
    fn new(replay: &Replay) -> Self {
        let players = replay.setup.generals.len();
        Self {
            game: Game::new(&replay.setup).unwrap(),
            exits: replay.exits.clone().into(),
            updates: vec![Updates::default(); players],
            sent: vec![Vec::new(); players],
        }
    }

    fn send(&mut self) {
        for (player, updates) in self.updates.iter_mut().enumerate() {
            let update = updates.next(&self.game, player);
            self.sent[player].push(serde_json::to_value(update).unwrap());
        }
    }

    /// Plays up to the next update, which a turn or a surrender causes.
    fn advance(&mut self, leaves: bool) {
        match self
            .exits
            .pop_front_if(|&mut (_, turn)| turn == self.game.turn())
        {
            Some((player, _)) if leaves => {
                self.game.leave(player);
                self.game.tick();
            }
            Some((player, _)) => self.game.surrender(player),
            None => {
                self.game.tick();
            }
        }
        self.send();
    }

    fn command(&mut self, player: usize, name: &str, args: &Value) {
        match name {
            "attack" => {
                let (start, end, half, index) = serde_json::from_value(args.clone()).unwrap();
                self.game
                    .push_attack(player, Attack { start, end, half }, index);
            }
            "undo_move" => self.game.undo_attack(player),
            "clear_moves" => self.game.clear_attacks(player),
            "leave_game" | "surrender" | "rematch" => {}
            other => panic!("unexpected command {other}"),
        }
    }
}

/// Removes what depends on accounts and the lobby rather than on the rules.
fn rules_only(update: &Value) -> Value {
    let mut update = update.clone();
    let fields = update.as_object_mut().unwrap();
    for field in ["stars", "uncertainties", "alt_stars"] {
        fields.remove(field);
    }
    for score in fields["scores"].as_array_mut().unwrap() {
        score.as_object_mut().unwrap().remove("color");
        // JavaScript writes 0.0 as 0.
        if let Some(progress) = score.get_mut("neutralize_in") {
            *progress = progress.as_f64().into();
        }
    }
    update
}

fn assert_same_updates(name: &str) {
    let mut simulation = Simulation::new(&replay(name));
    let mut players = HashMap::new();
    let mut received = vec![0; simulation.sent.len()];
    let capture = format!("../shuai/src/game/fixtures/live/{name}.jsonl");
    let capture = Path::new(env!("CARGO_MANIFEST_DIR")).join(capture);
    for line in std::fs::read_to_string(capture).unwrap().lines() {
        let line: Value = serde_json::from_str(line).unwrap();
        let (client, entry) = (line["client"].as_str().unwrap(), &line["entry"]);
        let event = &entry["in"];
        if event[0] == "game_start" {
            let player = event[1]["playerIndex"].as_u64().unwrap();
            players.insert(client.to_owned(), usize::try_from(player).unwrap());
        }
        let Some(&player) = players.get(client) else {
            continue;
        };
        if let Some(command) = entry["out"].as_str() {
            simulation.command(player, command, &entry["args"]);
        }
        if event[0] == "game_update" {
            let position = received[player];
            received[player] += 1;
            if position == simulation.sent[player].len() {
                simulation.advance(name == "leave_during_game");
            }
            let expected = rules_only(&event[1]);
            let simulated = rules_only(&simulation.sent[player][position]);
            let fields = |update: &Value| -> Vec<String> {
                update.as_object().unwrap().keys().cloned().collect()
            };
            let place = format!("update {position} for player {player} in {name}");
            assert_eq!(fields(&expected), fields(&simulated), "{place}");
            for field in fields(&expected) {
                assert_eq!(expected[&field], simulated[&field], "{field} of {place}");
            }
        }
    }
    assert!(received.iter().sum::<usize>() > 0, "{name} has updates");
}

#[test]
fn updates_equal_the_ones_the_server_sent() {
    for name in CAPTURES {
        assert_same_updates(name);
    }
}

#[test]
fn replays_survive_a_round_trip_and_play_the_same_moves() {
    for name in CAPTURES.iter().chain(&["2v2", "ffa"]) {
        let replay = replay(name);
        assert_eq!(Replay::decode(&replay.encode()).unwrap(), replay);
        let game = replay.finish();
        assert_eq!(game.moves(), replay.moves, "{name}");
        assert_eq!(game.exits(), replay.exits, "{name}");
    }
}

#[test]
fn a_replay_keeps_the_colors_players_chose() {
    assert_eq!(replay("2v2").colors, [0, 7, 1, 10]);
}

/// The standings come from the site's own replay viewer.
#[test]
fn games_with_combat_end_with_the_recorded_standings() {
    let standings = |name| -> Vec<(usize, i64, u32)> {
        (replay(name).finish().scores().iter())
            .map(|score| (score.player, score.army, score.land))
            .collect()
    };
    assert_eq!(
        standings("2v2"),
        [(0, 189, 87), (1, 170, 81), (3, 0, 0), (2, 0, 0)]
    );
    // Two players take each other's general on one turn, and swap their land.
    assert_eq!(
        standings("general_swap"),
        [(0, 10, 5), (2, 28, 6), (1, 0, 0)]
    );
    assert_eq!(
        standings("ffa")[..3],
        [(3, 554, 161), (6, 296, 68), (7, 0, 0)]
    );
}

fn fields(file: &[u8]) -> Vec<Value> {
    let text = lz_str::decompress_from_uint8_array(file).unwrap();
    serde_json::from_str(&String::from_utf16(&text).unwrap()).unwrap()
}

/// The site's viewer reads the fields by their position.
#[test]
fn a_written_replay_has_the_fields_of_the_recorded_one() {
    // The older file leaves some fields out.
    for (name, left_out) in CAPTURES
        .map(|name| (name, None))
        .iter()
        .chain(&[("general_swap", Some(5))])
    {
        let path = format!("tests/fixtures/{name}.gior");
        let file = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap();
        let (recorded, written) = (fields(&file), fields(&replay(name).encode()));
        assert_eq!(recorded.len(), written.len());
        for (index, (recorded, written)) in recorded.iter().zip(&written).enumerate() {
            let place = format!("field {index} of {name}");
            match index {
                // The options, where the file may write 1.0 as 1.
                20 => {
                    let numbers = |options: &Value| -> Vec<Option<f64>> {
                        options
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(Value::as_f64)
                            .collect()
                    };
                    let (recorded, written) = (numbers(recorded), numbers(written));
                    assert_eq!(recorded, written[..recorded.len()], "{place}");
                }
                // A number for each player, which this crate does not read.
                25 => {}
                index if Some(index) == *left_out => {}
                _ => assert_eq!(recorded, written, "{place}"),
            }
        }
    }
}

#[test]
fn a_replay_that_cannot_be_played_says_why() {
    let change = |index: usize, value: Value| {
        let mut fields = fields(&replay("three").encode());
        fields[index] = value;
        let file = lz_str::compress_to_uint8_array(&json!(fields).to_string());
        Replay::decode(&file).map_err(|error| error.to_string())
    };
    // Files before version 18 name no colors.
    assert_eq!(change(18, json!(null)).unwrap().colors, [0, 1, 2]);
    change(0, json!(15)).unwrap();
    let error = |index, value| change(index, value).unwrap_err();
    for (index, name) in [
        (16, "swamps"),
        (21, "modifiers"),
        (22, "observatories"),
        (23, "lookouts"),
        (24, "deserts"),
        (28, "tunnels"),
        (34, "strongholds"),
    ] {
        assert!(error(index, json!([1])).contains(name));
    }
    for version in [14, 20] {
        assert!(error(0, json!(version)).contains("version"));
    }
    assert!(error(8, json!([0, 1, 1])).contains("tile 1"));
    assert!(error(10, json!([[3, 0, 1, 0, 0]])).contains("player 3"));
    assert!(error(11, json!([[3, 0]])).contains("player 3"));
}

#[test]
fn a_replay_ends_with_what_was_recorded_last() {
    let setup: Setup = "A . . B C D".parse().unwrap();
    let names = ["a", "b", "c", "d"].map(str::to_owned).to_vec();
    let mut game = Game::new(&setup).unwrap();
    for _ in 0..4 {
        game.tick();
    }
    let attack = Attack {
        start: 0,
        end: 1,
        half: false,
    };
    game.push_attack(0, attack, 1);
    game.tick();
    let record = |game: &Game| Replay::record(String::new(), names.clone(), setup.clone(), game);
    assert_eq!(record(&game).finish().turn(), 5);
    assert_eq!(record(&game).colors, [0, 1, 2, 3]);
    // A player who leaves gives the others one more turn, unlike one who surrenders.
    let duel: Setup = "A . . B".parse().unwrap();
    let mut left = Game::new(&duel).unwrap();
    for _ in 0..4 {
        left.tick();
    }
    left.leave(1);
    left.push_attack(0, attack, 1);
    left.tick();
    let duel = Replay::record(String::new(), names[..2].to_vec(), duel, &left);
    assert_eq!((duel.moves.len(), duel.finish().turn()), (1, 5));
    game.surrender(1);
    game.surrender(2);
    let replayed = record(&game).play();
    let ended = record(&game).finish();
    assert_eq!((replayed.game().turn(), ended.exits()), (0, game.exits()));
}
