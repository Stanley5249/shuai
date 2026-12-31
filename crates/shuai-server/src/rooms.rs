//! The rooms where clients wait, and the games they start.

use std::collections::HashMap;

use serde_json::json;
use shuai_sim::prelude::random_map;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};

use crate::game::Match;
use crate::socket::{Client, ClientId, Event, Message};
use crate::{Config, Duel, Timing};

const MAX_PLAYERS: usize = 16;

/// Clients that wait for a game, in the order they joined.
#[derive(Default)]
struct Lobby {
    /// The players, with their names.
    members: Vec<(ClientId, String)>,
    /// The players who want to start.
    votes: Vec<ClientId>,
    watchers: Vec<ClientId>,
}

/// Where a client is, unless it has not joined anything.
enum Place {
    Lobby(String),
    Match(u64),
}

struct Rooms {
    config: Config,
    messages: UnboundedSender<Message>,
    clients: HashMap<ClientId, Client>,
    places: HashMap<ClientId, Place>,
    lobbies: HashMap<String, Lobby>,
    matches: HashMap<u64, Match>,
    next_match: u64,
    /// Names by user ID. They last as long as the server.
    usernames: HashMap<String, String>,
}

/// Handles messages one at a time until every sender is gone.
pub async fn run(
    config: Config,
    messages: UnboundedSender<Message>,
    mut inbox: UnboundedReceiver<Message>,
) {
    let mut rooms = Rooms {
        config,
        messages,
        clients: HashMap::new(),
        places: HashMap::new(),
        lobbies: HashMap::new(),
        matches: HashMap::new(),
        next_match: 0,
        usernames: HashMap::new(),
    };
    while let Some(message) = inbox.recv().await {
        rooms.handle(message);
    }
}

impl Rooms {
    fn handle(&mut self, message: Message) {
        match message {
            Message::Joined(id, client) => {
                self.clients.insert(id, client);
            }
            Message::Event(id, event) => self.answer(id, &event),
            Message::Left(id) => {
                self.leave(id);
                self.clients.remove(&id);
            }
            Message::Tick(number) => {
                if let Some(game) = self.matches.get_mut(&number) {
                    game.tick(&self.config.replays);
                    self.settle(number);
                }
            }
        }
    }

    fn answer(&mut self, id: ClientId, event: &Event) {
        if !self.clients.contains_key(&id) {
            return;
        }
        let text = |index| event.read::<String>(index);
        match event.name.as_str() {
            "get_username" => {
                if let (Some(user), Some(ack)) = (text(0), &event.ack) {
                    // Like the official server, this knows no name for a new account.
                    let username = match &self.config.duel {
                        Some(_) => Some(self.username(&user)),
                        None => self.usernames.get(&user).cloned(),
                    };
                    if let Some(client) = self.clients.get(&id) {
                        client.acknowledge(ack, &json!(username));
                    }
                }
            }
            "set_username" => {
                if let (Some(user), Some(username)) = (text(0), text(1)) {
                    self.usernames.insert(user, username);
                    if let Some(client) = self.clients.get(&id) {
                        client.emit("error_set_username", [""]);
                    }
                }
            }
            "join_private" => {
                if let (Some(room), Some(user)) = (text(0), text(1)) {
                    self.join(id, &room, &user);
                }
            }
            "visit_private" => {
                if let (Some(room), Some(user)) = (text(0), text(1)) {
                    self.visit(id, &room, &user);
                }
            }
            "watch_private" => {
                if let Some(room) = text(0) {
                    self.watch(id, &room);
                }
            }
            "set_force_start" => self.vote(id, event.read(1).unwrap_or(false)),
            "leave_game" | "cancel" => self.leave(id),
            _ => {
                if let Some(&Place::Match(number)) = self.places.get(&id)
                    && let Some(game) = self.matches.get_mut(&number)
                {
                    game.handle(id, event, &self.config.replays);
                    self.settle(number);
                }
            }
        }
    }

    fn username(&mut self, user: &str) -> String {
        if let Some(duel) = &self.config.duel {
            return seat(duel, user).map_or(String::new(), |seat| format!("Player {}", seat + 1));
        }
        let guest = format!("Guest {}", self.usernames.len() + 1);
        self.usernames
            .entry(user.to_owned())
            .or_insert(guest)
            .clone()
    }

    fn join(&mut self, id: ClientId, room: &str, user: &str) {
        self.leave(id);
        let username = self.username(user);
        let lobby = self.lobbies.entry(room.to_owned()).or_default();
        if lobby.members.len() == MAX_PLAYERS {
            return;
        }
        if let Some(duel) = &self.config.duel {
            let is_taken = lobby.members.iter().any(|(_, name)| *name == username);
            if room != duel.room || seat(duel, user).is_none() || is_taken {
                return;
            }
        }
        lobby.members.push((id, username));
        if self.config.duel.is_some() {
            lobby.members.sort_by(|(_, one), (_, other)| one.cmp(other));
        }
        self.places.insert(id, Place::Lobby(room.to_owned()));
        self.changed(room);
    }

    /// Lets a client watch the running game of a room, or else join the next one. A person who
    /// joined during a game would hold up its bots, which start the next one by themselves.
    fn visit(&mut self, id: ClientId, room: &str, user: &str) {
        self.leave(id);
        if !self.watch_running(id, room) {
            self.join(id, room, user);
        }
    }

    /// Lets a client watch the running game of a room, or else the next one.
    fn watch(&mut self, id: ClientId, room: &str) {
        self.leave(id);
        if self.config.duel.is_some() || self.watch_running(id, room) {
            return;
        }
        (self.lobbies.entry(room.to_owned()).or_default().watchers).push(id);
        self.places.insert(id, Place::Lobby(room.to_owned()));
        self.notify(room);
    }

    /// Returns `false` if the room has no running game.
    fn watch_running(&mut self, id: ClientId, room: &str) -> bool {
        if self.config.duel.is_some() {
            return false;
        }
        let running = (self.matches.iter_mut())
            .filter(|(_, game)| game.room == room && !game.is_over())
            .max_by_key(|(number, _)| **number);
        if let Some((&number, game)) = running
            && let Some(client) = self.clients.get(&id)
        {
            game.watch(id, client.clone());
            self.places.insert(id, Place::Match(number));
            return true;
        }
        false
    }

    fn vote(&mut self, id: ClientId, wanted: bool) {
        let Some(Place::Lobby(room)) = self.places.get(&id) else {
            return;
        };
        let room = room.clone();
        let Some(lobby) = self.lobbies.get_mut(&room) else {
            return;
        };
        lobby.votes.retain(|voter| *voter != id);
        if wanted && lobby.members.iter().any(|(member, _)| *member == id) {
            lobby.votes.push(id);
        }
        if lobby.members.len() >= 2 && lobby.votes.len() == lobby.members.len() {
            self.start(room);
        } else {
            self.notify(&room);
        }
    }

    fn start(&mut self, room: String) {
        let Some(lobby) = self.lobbies.remove(&room) else {
            return;
        };
        let players = (lobby.members.into_iter())
            .filter_map(|(id, username)| {
                self.clients
                    .get(&id)
                    .cloned()
                    .map(|client| (id, client, username))
            })
            .collect::<Vec<_>>();
        if players.len() < 2 {
            return;
        }
        let teams: Vec<u8> = (1..).take(players.len()).collect();
        let (setup, max_turns) = if let Some(duel) = &self.config.duel {
            (duel.setup.clone(), duel.max_turns)
        } else {
            let seed = (self.config.seed).unwrap_or_else(|| fastrand::u32(..).into());
            (random_map(&teams, seed), u32::MAX)
        };
        let number = self.next_match;
        self.next_match += 1;
        let clock = tokio::spawn(tick(self.messages.clone(), number, self.config.timing));
        for (id, ..) in &players {
            self.places.insert(*id, Place::Match(number));
        }
        let mut game = Match::new(
            room,
            setup,
            players,
            max_turns,
            // A formal game measures nothing but the moves.
            self.config.duel.is_none(),
            clock,
        );
        for id in lobby.watchers {
            if let Some(client) = self.clients.get(&id) {
                self.places.insert(id, Place::Match(number));
                game.watch(id, client.clone());
            }
        }
        self.matches.insert(number, game);
    }

    fn leave(&mut self, id: ClientId) {
        match self.places.remove(&id) {
            Some(Place::Lobby(room)) => {
                let Some(lobby) = self.lobbies.get_mut(&room) else {
                    return;
                };
                lobby.watchers.retain(|watcher| *watcher != id);
                let players = lobby.members.len();
                lobby.members.retain(|(member, _)| *member != id);
                if lobby.members.is_empty() && lobby.watchers.is_empty() {
                    self.lobbies.remove(&room);
                } else if lobby.members.len() < players {
                    self.changed(&room);
                }
            }
            Some(Place::Match(number)) => {
                let Some(game) = self.matches.get_mut(&number) else {
                    return;
                };
                if game.leave(id, &self.config.replays)
                    && let Some(duel) = self.config.duel.take()
                {
                    let _ = (duel.result).send(Err("a client left before the result".to_owned()));
                }
                self.settle(number);
            }
            None => {}
        }
    }

    /// Forgets a game that is over, and reports a duel.
    fn settle(&mut self, number: u64) {
        if self.matches.get(&number).is_some_and(Match::is_over)
            && let Some(game) = self.matches.remove(&number)
            && let Some(duel) = self.config.duel.take()
        {
            let _ = duel.result.send(Ok(game.outcome()));
        }
    }

    /// Clears the votes, as the official server does whenever a lobby changes.
    fn changed(&mut self, room: &str) {
        if let Some(lobby) = self.lobbies.get_mut(room) {
            lobby.votes.clear();
        }
        self.notify(room);
    }

    fn notify(&self, room: &str) {
        let Some(lobby) = self.lobbies.get(room) else {
            return;
        };
        let index = |id| lobby.members.iter().position(|(member, _)| *member == id);
        let players: Vec<_> = (0..lobby.members.len()).collect();
        let teams: Vec<_> = players.iter().map(|player| player + 1).collect();
        let votes: Vec<_> = lobby
            .votes
            .iter()
            .filter_map(|voter| index(*voter))
            .collect();
        let usernames: Vec<_> = lobby.members.iter().map(|(_, username)| username).collect();
        let everyone = lobby
            .members
            .iter()
            .map(|(id, _)| id)
            .chain(&lobby.watchers);
        for id in everyone {
            let update = json!({
                "isForcing": lobby.votes.contains(id),
                "lobbyIndex": index(*id),
                "numForce": votes,
                "numPlayers": players.len(),
                "options": {},
                "owner": 0,
                "playerColors": players,
                "playerIndices": players,
                "teams": teams,
                "usernames": usernames,
            });
            if let Some(client) = self.clients.get(id) {
                client.emit("queue_update", [update]);
            }
        }
    }
}

fn seat(duel: &Duel, user: &str) -> Option<usize> {
    duel.players.iter().position(|player| player == user)
}

/// Sends the turns of one game until its [`Match`] stops the task.
async fn tick(messages: UnboundedSender<Message>, number: u64, timing: Timing) {
    tokio::time::sleep(timing.pre_game).await;
    let mut clock = tokio::time::interval(timing.turn);
    loop {
        clock.tick().await;
        if messages.send(Message::Tick(number)).is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use tokio::sync::mpsc;

    use super::*;

    #[tokio::test]
    async fn ignores_pre_handshake_events_without_crashing_rooms_task() {
        let (messages, inbox) = mpsc::unbounded_channel();
        let config = Config {
            replays: PathBuf::from("/tmp/shuai-test-unused"),
            site: PathBuf::from("/tmp/shuai-test-unused"),
            seed: Some(1),
            timing: Timing::default(),
            duel: None,
        };
        let task = tokio::spawn(run(config, messages.clone(), inbox));
        // Send events for an unregistered client ID before Joined; must not panic.
        for name in [
            "get_username",
            "set_username",
            "join_private",
            "visit_private",
            "watch_private",
        ] {
            messages
                .send(Message::Event(
                    99,
                    Event {
                        name: name.to_owned(),
                        data: vec![json!("r"), json!("u")],
                        ack: Some("1".to_owned()),
                    },
                ))
                .unwrap();
        }
        // Now verify a legitimate client still gets answered after the rogue packets.
        let (tx, mut rx) = mpsc::unbounded_channel();
        messages
            .send(Message::Joined(1, Client::from_sender(tx)))
            .unwrap();
        messages
            .send(Message::Event(
                1,
                Event {
                    name: "set_username".to_owned(),
                    data: vec![json!("u1"), json!("Alice")],
                    ack: None,
                },
            ))
            .unwrap();
        let packet = rx.recv().await.expect("rooms task stayed alive");
        assert!(packet.contains("error_set_username"));
        task.abort();
    }
}
