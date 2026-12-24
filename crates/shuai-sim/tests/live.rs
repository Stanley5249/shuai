//! Repeats games recorded on the live server and compares every update.

use std::collections::{HashMap, VecDeque};
use std::path::Path;

use serde_json::Value;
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
                let attack = Attack {
                    start,
                    end,
                    half,
                    index,
                };
                self.game.push_attack(player, attack);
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
        let game = finished(&replay);
        assert_eq!(game.moves(), replay.moves, "{name}");
        assert_eq!(game.exits(), replay.exits, "{name}");
    }
}

/// The standings come from the site's own replay viewer.
#[test]
fn games_with_combat_end_with_the_recorded_standings() {
    let standings = |name| -> Vec<(usize, i64, u32)> {
        (finished(&replay(name)).scores().iter())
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

fn finished(replay: &Replay) -> Game {
    let mut playback = replay.play();
    while !playback.is_finished() {
        playback.tick();
    }
    playback.game().clone()
}
