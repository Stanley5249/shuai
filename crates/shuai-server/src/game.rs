//! One game, from `pre_game_start` until it is over or deserted.

use std::path::Path;

use serde_json::{Value, json};
use shuai_sim::prelude::{Attack, Game, Replay, Setup, Updates};
use tokio::task::JoinHandle;

use crate::replays;
use crate::socket::{Client, ClientId, Event};

/// How many bytes of thoughts a game keeps. Two bots need about 3 MB for 1,000 turns, but a game
/// may never end.
const MAX_THOUGHTS: usize = 32 << 20;

/// How a duel ended.
#[derive(Debug)]
pub struct Outcome {
    /// The ID of the replay.
    pub replay: String,
    /// The seat that won, or `None` if time ran out.
    pub winner: Option<usize>,
    /// How many turns the game took.
    pub turns: u32,
    /// How many moves of each seat the game executed.
    pub moves: Vec<usize>,
}

/// A client that follows a game, as a player or a spectator.
struct Viewer {
    id: ClientId,
    client: Client,
    player: Option<usize>,
    updates: Updates,
    /// Whether the client asked for what bots think.
    wants_thoughts: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Starting,
    Playing,
    Over,
}

pub struct Match {
    /// The room that the players came from.
    pub room: String,
    id: String,
    setup: Setup,
    game: Game,
    usernames: Vec<String>,
    viewers: Vec<Viewer>,
    max_turns: u32,
    /// What the bots think, for the replay, or `None` if they should keep it to themselves.
    thoughts: Option<String>,
    phase: Phase,
    clock: JoinHandle<()>,
}

impl Match {
    /// Seats the players in order. `clock` runs until the match is dropped.
    pub fn new(
        room: String,
        setup: Setup,
        players: Vec<(ClientId, Client, String)>,
        max_turns: u32,
        wants_thoughts: bool,
        clock: JoinHandle<()>,
    ) -> Self {
        let mut usernames = Vec::new();
        let mut viewers = Vec::new();
        for (player, (id, client, username)) in players.into_iter().enumerate() {
            client.emit("pre_game_start", ());
            usernames.push(username);
            viewers.push(Viewer::new(id, client, Some(player)));
        }
        Self {
            room,
            id: format!("{:08x}", fastrand::u32(..)),
            game: Game::new(&setup).expect("a room only starts valid games"),
            setup,
            usernames,
            viewers,
            max_turns,
            thoughts: wants_thoughts.then(String::new),
            phase: Phase::Starting,
            clock,
        }
    }

    pub fn is_over(&self) -> bool {
        self.phase == Phase::Over
    }

    /// Describes a running game for the list on the page.
    pub fn summary(&self) -> Value {
        json!({
            "room": self.room,
            "usernames": self.usernames,
            "turns": self.game.turn(),
        })
    }

    /// Adds a spectator, who sees the whole map from now on.
    pub fn watch(&mut self, id: ClientId, client: Client) {
        let mut viewer = Viewer::new(id, client, None);
        if self.phase == Phase::Starting {
            viewer.client.emit("pre_game_start", ());
        } else {
            viewer.client.emit("game_start", [self.start(None)]);
            viewer.show(&self.game);
        }
        self.viewers.push(viewer);
    }

    /// Plays one turn, and starts the game first if it has not.
    pub fn tick(&mut self, folder: &Path) {
        if self.phase == Phase::Starting {
            for viewer in &self.viewers {
                (viewer.client).emit("game_start", [self.start(viewer.player)]);
            }
            self.phase = Phase::Playing;
        }
        for defeat in self.game.tick() {
            let reason = defeat
                .killer
                .map_or(json!({}), |killer| json!({ "killer": killer }));
            for viewer in &self.viewers {
                if viewer.player == Some(defeat.player) {
                    viewer.client.emit("game_lost", [&reason]);
                }
            }
        }
        self.show(folder);
    }

    /// Handles what a player or spectator sends.
    pub fn handle(&mut self, id: ClientId, event: &Event, folder: &Path) {
        let Some(viewer) = self.viewers.iter_mut().find(|viewer| viewer.id == id) else {
            return;
        };
        if event.name == "show_thoughts" {
            viewer.wants_thoughts = event.read(0).unwrap_or(false);
            return;
        }
        let Some(player) = viewer.player.filter(|_| self.phase == Phase::Playing) else {
            return;
        };
        match event.name.as_str() {
            "attack" => {
                if let (Some(start), Some(end), Some(half), Some(index)) =
                    (event.read(0), event.read(1), event.read(2), event.read(3))
                {
                    (self.game).push_attack(player, Attack { start, end, half }, index);
                }
            }
            "undo_move" => self.game.undo_attack(player),
            "clear_moves" => self.game.clear_attacks(player),
            "surrender" => {
                if self.game.is_dead(player) {
                    return;
                }
                self.game.surrender(player);
                viewer
                    .client
                    .emit("game_lost", [json!({ "surrender": true })]);
                self.show(folder);
            }
            "bot_thoughts" => {
                let (Some(record), Some(thoughts)) = (&mut self.thoughts, event.data.first())
                else {
                    return;
                };
                let seat = i64::try_from(player).expect("a room has few players");
                if record.len() < MAX_THOUGHTS {
                    record.push_str(&replays::thoughts_line(seat, thoughts));
                    if record.len() >= MAX_THOUGHTS {
                        tracing::warn!(id = self.id, "the replay keeps no more thoughts");
                    }
                }
                let thoughts = json!([player, thoughts]);
                for viewer in self.viewers.iter().filter(|viewer| viewer.wants_thoughts) {
                    viewer.client.emit("bot_thoughts", &thoughts);
                }
            }
            _ => {}
        }
    }

    /// Removes a client, which gives up a running game. Returns whether it was a player.
    pub fn leave(&mut self, id: ClientId, folder: &Path) -> bool {
        let Some(index) = self.viewers.iter().position(|viewer| viewer.id == id) else {
            return false;
        };
        let Some(player) = self.viewers.remove(index).player else {
            return false;
        };
        if self.phase == Phase::Over {
            return false;
        }
        self.game.leave(player);
        if self.viewers.iter().all(|viewer| viewer.player.is_none()) {
            self.finish(folder);
        }
        true
    }

    /// Returns the result of a game that is over.
    pub fn outcome(&self) -> Outcome {
        Outcome {
            replay: self.id.clone(),
            winner: (self.game.winning_team())
                .and_then(|winner| self.setup.teams.iter().position(|team| *team == winner)),
            turns: self.game.turn(),
            moves: (0..self.usernames.len())
                .map(|seat| {
                    self.game
                        .moves()
                        .iter()
                        .filter(|it| it.player == seat)
                        .count()
                })
                .collect(),
        }
    }

    fn start(&self, player: Option<usize>) -> Value {
        let players: Vec<_> = (0..self.usernames.len()).collect();
        json!({
            "playerIndex": player.map_or(json!(-1), |player| json!(player)),
            "playerColors": players,
            "replay_id": self.id,
            "chat_room": format!("game_{}", self.id),
            "usernames": self.usernames,
            "teams": self.setup.teams,
            "game_type": "custom",
            "options": {},
            "wants_thoughts": self.thoughts.is_some(),
        })
    }

    /// Sends everyone the current turn, and ends the game if it is decided.
    fn show(&mut self, folder: &Path) {
        let winner = self.game.winning_team();
        for viewer in &mut self.viewers {
            viewer.show(&self.game);
            if winner.is_some() && viewer.player.map(|player| self.setup.teams[player]) == winner {
                viewer.client.emit("game_won", [Value::Null, Value::Null]);
            }
        }
        if winner.is_some() || self.game.turn() >= self.max_turns {
            self.finish(folder);
        }
    }

    fn finish(&mut self, folder: &Path) {
        self.clock.abort();
        if self.phase == Phase::Playing {
            let replay = Replay::record(
                self.id.clone(),
                self.usernames.clone(),
                self.setup.clone(),
                &self.game,
            );
            let thoughts = self.thoughts.take().unwrap_or_default();
            let saved = replays::save(folder, &replay).and_then(|()| {
                if thoughts.is_empty() {
                    return Ok(());
                }
                replays::append_thoughts(folder, &self.id, &thoughts)
            });
            if let Err(error) = saved {
                tracing::error!(%error, id = self.id, "could not save the replay");
            }
        }
        self.phase = Phase::Over;
        for viewer in &self.viewers {
            viewer.client.emit("game_over", ());
        }
    }
}

impl Drop for Match {
    fn drop(&mut self) {
        self.clock.abort();
    }
}

impl Viewer {
    fn new(id: ClientId, client: Client, player: Option<usize>) -> Self {
        Self {
            id,
            client,
            player,
            updates: Updates::default(),
            wants_thoughts: false,
        }
    }

    fn show(&mut self, game: &Game) {
        let update = match self.player {
            Some(player) => self.updates.next(game, player),
            None => self.updates.next_revealed(game),
        };
        self.client.emit("game_update", [update]);
    }
}

#[cfg(test)]
mod tests {
    use shuai_sim::prelude::random_map;
    use tokio::sync::mpsc;

    use super::*;

    #[tokio::test]
    async fn a_game_that_never_ends_stops_keeping_thoughts() {
        let dir = tempfile::tempdir().unwrap();
        let players = [0, 1].map(|id| {
            let (tx, _) = mpsc::unbounded_channel();
            (id, Client::from_sender(tx), id.to_string())
        });
        let clock = tokio::spawn(async {});
        let setup = random_map(&[1, 2], 7);
        let mut game = Match::new("r".to_owned(), setup, players.into(), 100, true, clock);
        game.tick(dir.path());
        let thoughts = Event {
            name: "bot_thoughts".to_owned(),
            data: vec![json!("x".repeat(MAX_THOUGHTS / 2))],
            ack: None,
        };
        let mut sizes = Vec::new();
        for _ in 0..4 {
            game.handle(0, &thoughts, dir.path());
            sizes.push(game.thoughts.as_ref().unwrap().len());
        }
        assert!(sizes[0] < sizes[1]);
        assert_eq!(sizes[1], sizes[3]);
    }

    #[tokio::test]
    async fn duplicate_surrender_does_not_reemit_loss_or_update() {
        let dir = tempfile::tempdir().unwrap();
        let setup = random_map(&[1, 2, 3], 7);
        let (tx0, mut rx0) = mpsc::unbounded_channel();
        let (tx1, _rx1) = mpsc::unbounded_channel();
        let (tx2, _rx2) = mpsc::unbounded_channel();
        let players = vec![
            (0, Client::from_sender(tx0), "A".to_owned()),
            (1, Client::from_sender(tx1), "B".to_owned()),
            (2, Client::from_sender(tx2), "C".to_owned()),
        ];
        let clock = tokio::spawn(async {});
        let mut game = Match::new("r".to_owned(), setup, players, 100, true, clock);
        game.tick(dir.path());
        while rx0.try_recv().is_ok() {}

        let surrender = Event {
            name: "surrender".to_owned(),
            data: Vec::new(),
            ack: None,
        };
        game.handle(0, &surrender, dir.path());
        let mut first = Vec::new();
        while let Ok(pkt) = rx0.try_recv() {
            first.push(pkt);
        }
        assert!(first.iter().any(|p| p.contains("game_lost")));

        // Second surrender from the already-dead player must emit nothing.
        game.handle(0, &surrender, dir.path());
        rx0.try_recv().unwrap_err();
    }
}
