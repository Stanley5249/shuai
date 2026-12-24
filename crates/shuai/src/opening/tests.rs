//! Runs the real planner and sioc client against the scripted server.

use std::collections::VecDeque;
use std::time::Duration;

use serde_json::{Value, json};
use sioc::prelude::*;
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use super::*;
use crate::session::{MatchContext, MatchError, QueueMode, Session, SurrenderOnce};
use crate::test_support::{CLIENT_DISCONNECT, FakeServer, game_start_data};

const WIDTH: usize = 6;
const GENERAL: usize = 0;
const SHORT: Duration = Duration::from_millis(100);
/// One simulated tick when the client sends nothing. Under parallel test load this
/// must stay well above scheduling delays, or a tick outruns the client's reply.
const REPLY_WAIT: Duration = Duration::from_millis(200);
const LONG: Duration = Duration::from_secs(60);

const CONFIG: OpeningConfig = OpeningConfig {
    game_over_timeout: LONG,
};

/// A server-side game following the bundled simulation's rules for one player's moves,
/// generation and index. Terrain can also be edited by a test.
struct Game {
    width: usize,
    terrain: Vec<i64>,
    armies: Vec<i64>,
    turn: i64,
    attack_index: i64,
    queue: VecDeque<Vec<Value>>,
}

impl Game {
    fn open_field(width: usize) -> Self {
        let mut terrain = vec![-3; width * width];
        terrain[GENERAL] = 0;
        let mut armies = vec![0; width * width];
        armies[GENERAL] = 1;
        Self {
            width,
            terrain,
            armies,
            turn: 1,
            attack_index: 0,
            queue: VecDeque::new(),
        }
    }

    /// The whole map replaces the previous one, which the diff format allows.
    fn update(&self) -> Value {
        let width = i64::try_from(self.width).unwrap();
        let mut raw = vec![width, width];
        raw.extend_from_slice(&self.armies);
        raw.extend_from_slice(&self.terrain);
        let mut map_diff = vec![0, i64::try_from(raw.len()).unwrap()];
        map_diff.extend(raw);
        json!(["game_update", {
            "turn": self.turn, "scores": [], "attackIndex": self.attack_index,
            "generals": [GENERAL, -1], "map_diff": map_diff, "cities_diff": [0, 0],
            "pings": null, "chessClock": null,
        }])
    }

    /// Plays ticks until the client surrenders. Returns every attack index, in order.
    async fn play_until_surrender(&mut self, server: &mut FakeServer) -> Vec<i64> {
        let mut indices = Vec::new();
        let deadline = Instant::now() + LONG;
        loop {
            assert!(Instant::now() < deadline, "the client should surrender");
            server.send(&self.update());
            let Some(command) = server.next_within(REPLY_WAIT).await else {
                self.tick();
                continue;
            };
            if command[0] == "surrender" {
                assert_eq!(
                    Some(&self.attack_index),
                    indices.last(),
                    "surrender must follow the last move's observation"
                );
                return indices;
            }
            assert_eq!(command[0], "attack");
            indices.push(command[4].as_i64().unwrap());
            self.queue.push_back(command);
            self.tick();
        }
    }

    /// Runs all but one army, and returns whether that is a valid move.
    fn run(&mut self, attack: &[Value]) -> bool {
        let from = usize::try_from(attack[1].as_u64().unwrap()).unwrap();
        let to = usize::try_from(attack[2].as_u64().unwrap()).unwrap();
        self.attack_index = attack[4].as_i64().unwrap();
        if self.terrain[from] != 0 || self.armies[from] < 2 {
            return false;
        }
        let moving = self.armies[from] - 1;
        self.armies[from] = 1;
        if self.terrain[to] == 0 {
            self.armies[to] += moving;
        } else if self.armies[to] >= moving {
            self.armies[to] -= moving;
        } else {
            self.armies[to] = moving - self.armies[to];
            self.terrain[to] = 0;
        }
        true
    }

    /// Runs the first valid attack in the queue. The general generates when the new turn
    /// is even.
    fn tick(&mut self) {
        while let Some(attack) = self.queue.pop_front() {
            if self.run(&attack) {
                break;
            }
        }
        self.turn += 1;
        if self.turn % 2 == 0 {
            self.armies[GENERAL] += 1;
        }
    }

    /// Ticks until the first two attacks arrive, and returns the first without running it.
    async fn tick_until_attack(&mut self, server: &mut FakeServer) -> Vec<Value> {
        let deadline = Instant::now() + LONG;
        loop {
            assert!(Instant::now() < deadline, "the client should attack");
            server.send(&self.update());
            if let Some(command) = server.next_within(REPLY_WAIT).await {
                assert_eq!(command[0], "attack");
                server.expect("attack").await;
                return command;
            }
            self.tick();
        }
    }
}

/// One `play_opening_with` call on a real connection.
struct Played {
    server: FakeServer,
    shutdown: CancellationToken,
    client: Client,
    run: JoinHandle<Result<(), MatchError>>,
}

impl Played {
    async fn start(config: OpeningConfig, start: Value) -> Self {
        let server = FakeServer::start().await;
        let (client, tx, mut rx) = server.connect();
        let shutdown = CancellationToken::new();
        let token = shutdown.clone();
        let start = Box::new(serde_json::from_value(start).unwrap());
        let run = tokio::spawn(async move {
            // Session reaches gameplay only after an acknowledged request, so the
            // connection is always established by now.
            assert!(matches!(rx.recv().await, Some(ServerPacket::Connect(_))));
            let surrender = SurrenderOnce::default();
            let result = play_opening_with(
                config,
                MatchContext {
                    start,
                    rx: &mut rx,
                    tx: &tx,
                    surrender: &surrender,
                    shutdown: &token,
                },
            )
            .await;
            tx.disconnect();
            result
        });
        Self {
            server,
            shutdown,
            client,
            run,
        }
    }

    /// Returns the result after requiring that only the disconnect followed.
    async fn result(self) -> Result<(), MatchError> {
        let result = tokio::time::timeout(LONG, self.run)
            .await
            .expect("play_opening should return")
            .unwrap();
        self.client.join().await;
        self.server.expect_only(&[CLIENT_DISCONNECT]).await;
        result
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn plan_executes_in_order_then_surrenders_and_awaits_game_over() {
    let mut played = Played::start(CONFIG, game_start_data()).await;
    let mut game = Game::open_field(WIDTH);
    let indices = game.play_until_surrender(&mut played.server).await;
    assert_eq!(indices.first(), Some(&1));
    assert!(
        indices.windows(2).all(|pair| pair[0] < pair[1]),
        "indices must only increase, so none repeats: {indices:?}"
    );
    assert!(game.terrain.iter().filter(|&&t| t == 0).count() > 1);

    // GameLost is not the terminal event, so play must still be running.
    played
        .server
        .send(&json!(["game_lost", {"surrender": true}]));
    tokio::time::sleep(SHORT).await;
    assert!(
        !played.run.is_finished(),
        "game_lost must not end the phase"
    );

    played.server.send(&json!(["game_over"]));
    played.result().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_locally_sent_move_waits_for_the_index() {
    let mut played = Played::start(CONFIG, game_start_data()).await;
    let mut game = Game::open_field(WIDTH);
    let attack = game.tick_until_attack(&mut played.server).await;

    // The destination looks captured, but the index has not reached the move. A
    // same-turn heartbeat must neither resubmit it nor advance the plan.
    let to = usize::try_from(attack[2].as_u64().unwrap()).unwrap();
    game.terrain[to] = 0;
    game.armies[to] = 1;
    for _ in 0..3 {
        played.server.send(&game.update());
    }
    assert_eq!(played.server.next_within(SHORT).await, None);

    played.shutdown.cancel();
    played.result().await.unwrap();
}

/// The updates queue up while the plan is made, so each is read before the attack that
/// the one before it led to is on its way.
#[tokio::test(flavor = "multi_thread")]
async fn a_burst_of_updates_loses_no_attack() {
    let mut played = Played::start(CONFIG, game_start_data()).await;
    let mut game = Game::open_field(WIDTH);
    for _ in 0..30 {
        for _ in 0..3 {
            played.server.send(&game.update());
        }
        game.tick();
    }
    for index in [1, 2] {
        assert_eq!(played.server.expect("attack").await[3], index);
    }
    played.shutdown.cancel();
    played.result().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn index_advance_without_ownership_abandons_without_replay() {
    let mut played = Played::start(CONFIG, game_start_data()).await;
    let mut game = Game::open_field(WIDTH);
    game.tick_until_attack(&mut played.server).await;
    game.attack_index = 1;
    game.turn += 1;
    played.server.send(&game.update());
    let result = played.result().await;
    assert!(matches!(result, Err(MatchError::Abandon(_))), "{result:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn stalled_index_abandons_without_replay() {
    let mut played = Played::start(CONFIG, game_start_data()).await;
    let mut game = Game::open_field(WIDTH);
    game.tick_until_attack(&mut played.server).await;
    game.turn += 30;
    played.server.send(&game.update());
    let result = played.result().await;
    assert!(matches!(result, Err(MatchError::Abandon(_))), "{result:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_during_execution_sends_no_further_attacks() {
    let mut played = Played::start(CONFIG, game_start_data()).await;
    let mut game = Game::open_field(WIDTH);
    game.tick_until_attack(&mut played.server).await;
    played.shutdown.cancel();
    played.result().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn game_over_during_execution_returns_without_surrender() {
    let mut played = Played::start(CONFIG, game_start_data()).await;
    let mut game = Game::open_field(WIDTH);
    game.tick_until_attack(&mut played.server).await;
    played.server.send(&json!(["game_over"]));
    played.result().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn game_lost_without_game_over_reports_eliminated() {
    let bounded = OpeningConfig {
        game_over_timeout: SHORT,
    };
    let mut played = Played::start(bounded, game_start_data()).await;
    let mut game = Game::open_field(WIDTH);
    game.tick_until_attack(&mut played.server).await;
    played.server.send(&json!(["game_lost", {"killer": 1}]));
    let result = played.result().await;
    assert!(
        matches!(result, Err(MatchError::Eliminated(_))),
        "{result:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_won_game_waits_for_game_over() {
    let mut played = Played::start(CONFIG, game_start_data()).await;
    let mut game = Game::open_field(WIDTH);
    game.tick_until_attack(&mut played.server).await;
    played.server.send(&json!(["game_won"]));
    tokio::time::sleep(SHORT).await;
    assert!(!played.run.is_finished(), "game_won must not end the phase");
    played.server.send(&json!(["game_over"]));
    played.result().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn game_won_without_game_over_is_fatal() {
    let bounded = OpeningConfig {
        game_over_timeout: SHORT,
    };
    let mut played = Played::start(bounded, game_start_data()).await;
    let mut game = Game::open_field(WIDTH);
    game.tick_until_attack(&mut played.server).await;
    played.server.send(&json!(["game_won"]));
    let result = played.result().await;
    assert!(matches!(result, Err(MatchError::Fatal(_))), "{result:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn surrender_without_any_answer_is_fatal() {
    let bounded = OpeningConfig {
        game_over_timeout: SHORT,
    };
    let mut played = Played::start(bounded, game_start_data()).await;
    let mut game = Game::open_field(WIDTH);
    game.play_until_surrender(&mut played.server).await;
    let result = played.result().await;
    assert!(matches!(result, Err(MatchError::Fatal(_))), "{result:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn enclosed_general_abandons_without_inventing_a_path() {
    let played = Played::start(CONFIG, game_start_data()).await;
    let mut game = Game::open_field(WIDTH);
    game.terrain[1] = -2;
    game.terrain[WIDTH] = -2;
    played.server.send(&game.update());
    let result = played.result().await;
    assert!(matches!(result, Err(MatchError::Abandon(_))), "{result:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn chess_clock_game_abandons_before_planning() {
    let mut start = game_start_data();
    start["chessClockConfig"] = json!({
        "clockIncrement": 1.0, "startingClock": 1.0, "decayBufferMs": 1.0,
        "dontLimitMoveSpeed": false,
    });
    let played = Played::start(CONFIG, start).await;
    let result = played.result().await;
    assert!(matches!(result, Err(MatchError::Abandon(_))), "{result:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn invalid_map_update_is_fatal() {
    let played = Played::start(CONFIG, game_start_data()).await;
    played.server.send(&json!(["game_update", {
        "turn": 1, "scores": [], "attackIndex": 0, "generals": [0, -1],
        "map_diff": [9, 9], "cities_diff": [0, 0], "pings": null, "chessClock": null,
    }]));
    let result = played.result().await;
    assert!(matches!(result, Err(MatchError::Fatal(_))), "{result:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn game_start_during_a_match_is_fatal() {
    let played = Played::start(CONFIG, game_start_data()).await;
    played
        .server
        .send(&json!(["game_start", game_start_data()]));
    let result = played.result().await;
    assert!(matches!(result, Err(MatchError::Fatal(_))), "{result:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn session_repeats_matches_with_fresh_state_and_indices() {
    let mut server = FakeServer::start().await;
    let shutdown = CancellationToken::new();
    let session = Session::connect(server.url.clone(), "user".to_owned(), shutdown.clone())
        .unwrap()
        .with_queue_mode(QueueMode::FixedPrivate("room".to_owned()));
    let run = tokio::spawn(
        session.run(async |context: MatchContext<'_>| play_opening_with(CONFIG, context).await),
    );
    server.expect("get_username").await;
    server.expect_private_join().await;
    for _ in 0..2 {
        server.send(&json!(["game_start", game_start_data()]));
        let mut game = Game::open_field(WIDTH);
        let indices = game.play_until_surrender(&mut server).await;
        assert_eq!(indices.first(), Some(&1), "each match restarts its indices");
        server.send(&json!(["game_lost", {"surrender": true}]));
        server.send(&json!(["game_over"]));
        server.expect_leave().await;
        server.expect_private_join().await;
    }
    shutdown.cancel();
    tokio::time::timeout(LONG, run)
        .await
        .expect("the session should stop")
        .unwrap()
        .unwrap();
    server.expect_only(&[CLIENT_DISCONNECT]).await;
}
