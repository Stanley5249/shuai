//! Clients that play over real sockets.

#![expect(
    clippy::unwrap_used,
    reason = "Clippy does not see that these helpers are tests"
)]

use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use shuai_server::{Config, Duel, Outcome, Server, Timing};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{WebSocketStream, client_async};

struct Local {
    url: String,
    folder: TempDir,
    task: JoinHandle<()>,
}

impl Drop for Local {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn serve(duel: Option<Duel>) -> Local {
    let folder = tempfile::tempdir().unwrap();
    let config = Config {
        replays: folder.path().to_owned(),
        site: folder.path().join("site"),
        seed: Some(7),
        timing: Timing {
            pre_game: Duration::from_millis(5),
            turn: Duration::from_millis(5),
        },
        duel,
    };
    let server = Server::bind(0, config).await.unwrap();
    let url = server.url().unwrap();
    let task = tokio::spawn(async { server.run().await.unwrap() });
    Local { url, folder, task }
}

/// Sends one HTTP request and returns the whole answer.
async fn request(url: &str, line: &str, body: &str) -> String {
    let host = url.strip_prefix("http://").unwrap();
    let mut stream = TcpStream::connect(host).await.unwrap();
    let head = format!("{line} HTTP/1.1\r\nHost: {host}\r\nConnection: close");
    let length = body.len();
    let request = format!("{head}\r\nContent-Length: {length}\r\n\r\n{body}");
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).await.unwrap();
    answer
}

struct Player {
    name: String,
    socket: WebSocketStream<TcpStream>,
}

impl Player {
    async fn connect(server: &Local, name: &str) -> Self {
        Self::open(server, name, "", "40").await
    }

    async fn open(server: &Local, name: &str, query: &str, hello: &str) -> Self {
        let host = server.url.strip_prefix("http://").unwrap();
        let url = format!("ws://{host}/socket.io/?EIO=4&transport=websocket{query}");
        let stream = TcpStream::connect(host).await.unwrap();
        let (socket, _) = client_async(url, stream).await.unwrap();
        let mut player = Self {
            name: name.to_owned(),
            socket,
        };
        player.send(hello).await;
        while !player.receive().await.starts_with("40{") {}
        let user = player.user();
        player.emit(json!(["set_username", user, name])).await;
        player
    }

    fn user(&self) -> String {
        format!("id of {}", self.name)
    }

    async fn send(&mut self, packet: &str) {
        self.socket.send(Message::text(packet)).await.unwrap();
    }

    async fn emit(&mut self, event: Value) {
        self.send(&format!("42{event}")).await;
    }

    async fn receive(&mut self) -> String {
        let frame = tokio::time::timeout(Duration::from_secs(10), self.socket.next()).await;
        let frame = frame.expect("the server should answer").unwrap().unwrap();
        frame.into_text().unwrap().to_string()
    }

    /// Takes the next event of a name that `matches`, skipping what came before it.
    async fn until(&mut self, name: &str, matches: impl Fn(&Value) -> bool) -> Value {
        loop {
            let packet = self.receive().await;
            let Some(event) = packet.strip_prefix("42") else {
                continue;
            };
            let mut event: Vec<Value> = serde_json::from_str(event).unwrap();
            event.push(Value::Null);
            if event[0] == name && matches(&event[1]) {
                return event.swap_remove(1);
            }
        }
    }

    async fn next(&mut self, name: &str) -> Value {
        self.until(name, |_| true).await
    }

    /// Joins a room, and votes to start it once `players` are there.
    async fn join(&mut self, room: &str, players: usize) {
        self.emit(json!(["join_private", room, self.user()])).await;
        let is_full = |update: &Value| update["numPlayers"] == players;
        self.until("queue_update", is_full).await;
        self.emit(json!(["set_force_start", room, true])).await;
    }
}

#[tokio::test]
async fn clients_play_while_another_watches_and_the_replay_stays() {
    let server = serve(None).await;
    let mut first = Player::connect(&server, "first").await;
    let mut second = Player::connect(&server, "second").await;
    let mut watcher = Player::connect(&server, "watcher").await;
    watcher.emit(json!(["watch_private", "room"])).await;
    watcher.emit(json!(["show_thoughts", true])).await;
    tokio::join!(first.join("room", 2), second.join("room", 2));

    first.next("pre_game_start").await;
    let start = first.next("game_start").await;
    let seat = usize::try_from(start["playerIndex"].as_u64().unwrap()).unwrap();
    assert_eq!(start["usernames"][seat], "first");
    assert_eq!(start["wants_thoughts"], true);
    assert_eq!(watcher.next("game_start").await["playerIndex"], -1);
    let update = watcher.next("game_update").await;
    assert!(
        update["generals"]
            .as_array()
            .unwrap()
            .iter()
            .all(|tile| *tile != -1)
    );

    // The queue advances past an impossible attack and reports its index.
    first.emit(json!(["attack", 99_999, 0, false, 7])).await;
    (first.until("game_update", |update| update["attackIndex"] == 7)).await;

    // Someone who comes late still sees the whole map.
    let mut late = Player::connect(&server, "late").await;
    late.emit(json!(["watch_private", "room"])).await;
    late.emit(json!(["show_thoughts", true])).await;
    late.next("game_start").await;
    assert_eq!(late.next("game_update").await["map_diff"][0], 0);
    first.emit(json!(["bot_thoughts", { "win": 0.5 }])).await;
    assert_eq!(late.next("bot_thoughts").await, seat);

    // A visitor watches a running game, and joins a room without one.
    let mut visitor = Player::connect(&server, "visitor").await;
    let user = visitor.user();
    visitor.emit(json!(["visit_private", "room", user])).await;
    assert_eq!(visitor.next("game_start").await["playerIndex"], -1);
    visitor.emit(json!(["visit_private", "empty", user])).await;
    let lobby = visitor.next("queue_update").await;
    assert_eq!(lobby["usernames"], json!(["visitor"]));

    second.emit(json!(["surrender"])).await;
    assert_eq!(second.next("game_lost").await, json!({ "surrender": true }));
    second.next("game_over").await;
    (first.until("game_update", |update| update["rawVisible"].is_array())).await;
    first.next("game_won").await;
    first.next("game_over").await;
    late.next("game_over").await;

    let id = start["replay_id"].as_str().unwrap();
    assert!(
        request(&server.url, "GET /api/replays", "")
            .await
            .contains(id)
    );
    let replay = request(&server.url, &format!("GET /api/replays/{id}"), "").await;
    assert!(replay.contains(r#""updates":[{"#), "{replay}");
    let thoughts = format!(r#""thoughts":[[{seat},{{"win":0.5}}]]"#);
    assert!(replay.contains(&thoughts), "{replay}");
    let refused = request(&server.url, "POST /api/replays", "nonsense").await;
    assert!(refused.starts_with("HTTP/1.1 422"), "{refused}");
}

#[tokio::test]
async fn a_client_that_opens_its_session_over_http_can_leave_a_game() {
    let server = serve(None).await;
    let polling = "/socket.io/?EIO=4&transport=polling";
    let open = request(&server.url, &format!("GET {polling}"), "").await;
    assert!(open.contains("0{") && open.contains(r#""upgrades":["websocket"]"#));
    request(&server.url, &format!("POST {polling}&sid=1"), "40").await;
    let mut leaver = Player::open(&server, "leaver", "&sid=1", "5").await;
    let mut stayer = Player::connect(&server, "stayer").await;
    tokio::join!(leaver.join("room", 2), stayer.join("room", 2));
    stayer.next("game_update").await;
    leaver.socket.close(None).await.unwrap();
    stayer.next("game_won").await;
    // The room opens again for the next game.
    stayer.join("room", 1).await;
}

/// Plays a duel whose first client leaves or surrenders.
async fn duel(is_reversed: bool, leaves: bool) -> (Value, Result<Outcome, String>) {
    let (result, outcome) = oneshot::channel();
    let server = serve(Some(Duel {
        room: "private".to_owned(),
        players: ["id of left".to_owned(), "id of right".to_owned()],
        setup: "A . # . B\n. . . . .".parse().unwrap(),
        max_turns: 1000,
        result,
    }))
    .await;
    assert!(
        request(&server.url, "GET /api/replays", "")
            .await
            .contains("404")
    );
    let mut left = Player::connect(&server, "left").await;
    let mut right = Player::connect(&server, "right").await;
    let mut stranger = Player::connect(&server, "stranger").await;
    stranger
        .emit(json!(["join_private", "private", "id"]))
        .await;
    {
        let (first, second) = if is_reversed {
            (&mut right, &mut left)
        } else {
            (&mut left, &mut right)
        };
        (first.emit(json!(["join_private", "private", first.user()]))).await;
        first.next("queue_update").await;
        second.join("private", 2).await;
        first
            .emit(json!(["set_force_start", "private", true]))
            .await;
    }
    let start = left.next("game_start").await;
    assert_eq!(start["playerIndex"], 0);
    assert_eq!(start["usernames"], json!(["Player 1", "Player 2"]));
    // A formal game neither asks for thoughts nor keeps them.
    assert_eq!(start["wants_thoughts"], false);
    left.emit(json!(["bot_thoughts", { "win": 0.5 }])).await;
    let update = left.next("game_update").await;
    // Not even a player may open a second connection to watch.
    for event in ["watch_private", "visit_private", "join_private"] {
        (stranger.emit(json!([event, "private", "id of left"]))).await;
    }
    stranger.emit(json!(["set_username", "id", "name"])).await;
    loop {
        let packet = stranger.receive().await;
        assert!(!packet.contains("game_"), "{packet}");
        if packet.contains("error_set_username") {
            break;
        }
    }
    if leaves {
        left.socket.close(None).await.unwrap();
    } else {
        left.emit(json!(["surrender"])).await;
    }
    let outcome = outcome.await.unwrap();
    if let Ok(outcome) = &outcome {
        let replay = server.folder.path().join(&outcome.replay);
        assert!(replay.with_extension("gior").is_file());
        assert!(!replay.with_extension("thoughts.jsonl").exists());
    }
    (update["map_diff"].clone(), outcome)
}

#[tokio::test]
async fn a_duel_keeps_its_seats_and_map_in_any_order() {
    let ((map, outcome), (same, _)) = tokio::join!(duel(false, false), duel(true, false));
    assert_eq!(outcome.unwrap().winner, Some(1));
    assert_eq!([&map[2], &map[3]], [5, 2]);
    assert_eq!(map, same);
}

#[tokio::test]
async fn a_client_that_leaves_a_duel_makes_it_invalid() {
    duel(false, true).await.1.unwrap_err();
}
