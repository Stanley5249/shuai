//! The rooms where clients wait, and the games they start.

use std::collections::HashMap;
use std::time::Duration;

use crate::Config;
use crate::bots::Seated;
use crate::game::Match;
use crate::socket::{Client, ClientId, Event, Message};
use serde_json::json;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};

mod lobby;
mod matches;
mod seats;

const MAX_PLAYERS: usize = 16;
/// The seats that a person can give to a bot. Bots do not move in a larger game.
const SEATS: usize = 2;
/// How long seated bots wait for a person, who may only have loaded the page again.
const GRACE: Duration = Duration::from_secs(10);

/// Clients that wait for a game, in the order of their seats.
#[derive(Default)]
struct Lobby {
    members: Vec<Member>,
    /// The clients who want to start.
    votes: Vec<ClientId>,
    watchers: Vec<ClientId>,
}

struct Member {
    /// The connection, unless this is a bot that still loads.
    id: Option<ClientId>,
    user: String,
    username: String,
}

/// Where a client is, unless it has not joined anything.
enum Place {
    Lobby(String),
    Match { number: u64, room: String },
}

impl Place {
    fn room(&self) -> &str {
        match self {
            Self::Lobby(room) | Self::Match { room, .. } => room,
        }
    }
}

struct Rooms {
    config: Config,
    url: String,
    messages: UnboundedSender<Message>,
    clients: HashMap<ClientId, Client>,
    places: HashMap<ClientId, Place>,
    lobbies: HashMap<String, Lobby>,
    matches: HashMap<u64, Match>,
    next_match: u64,
    /// Names by user ID. They last as long as the server.
    usernames: HashMap<String, String>,
    /// The bots that people seated, by user ID.
    bots: HashMap<String, Seated>,
}

/// Handles messages one at a time until every sender is gone.
pub async fn run(
    config: Config,
    url: String,
    messages: UnboundedSender<Message>,
    mut inbox: UnboundedReceiver<Message>,
) {
    // The names of a duel say nothing about who plays.
    let usernames = (config.duel.iter())
        .flat_map(|duel| duel.players.iter().zip(1..))
        .map(|(user, seat)| (user.clone(), format!("Player {seat}")))
        .collect();
    let mut rooms = Rooms {
        config,
        url,
        messages,
        clients: HashMap::new(),
        places: HashMap::new(),
        lobbies: HashMap::new(),
        matches: HashMap::new(),
        next_match: 0,
        usernames,
        bots: HashMap::new(),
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
            Message::Stopped(user, result) => self.stopped(&user, result),
            Message::Deserted(room) => self.clear(&room),
            Message::Games(sender) => {
                let running = self.matches.values().filter(|game| !game.is_over());
                let _ = sender.send(running.map(Match::summary).collect());
            }
        }
    }

    fn answer(&mut self, id: ClientId, event: &Event) {
        let is_admitted = (self.config.duel.as_ref()).is_none_or(|duel| duel.admits(event));
        if !self.clients.contains_key(&id) || !is_admitted {
            return;
        }
        let text = |index| event.read::<String>(index);
        match event.name.as_str() {
            "get_username" => {
                if let (Some(user), Some(ack)) = (text(0), &event.ack) {
                    // Like the official server, this knows no name for a new account.
                    let username = self.usernames.get(&user);
                    if let Some(client) = self.clients.get(&id) {
                        client.acknowledge(ack, &json!(username));
                    }
                }
            }
            "set_username" => {
                if let (Some(user), Some(username)) = (text(0), text(1)) {
                    if self.config.duel.is_none() {
                        self.usernames.insert(user, username);
                    }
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
            "give_seat" => {
                if let Some(seat) = event.read(0) {
                    self.give_seat(id, seat, text(1));
                }
            }
            "take_seat" => {
                if let (Some(seat), Some(user)) = (event.read(0), text(1)) {
                    self.take_seat(id, seat, &user);
                }
            }
            "set_force_start" => self.vote(id, event.read(1).unwrap_or(false)),
            "leave_game" | "cancel" => self.leave(id),
            _ => {
                if let Some(&Place::Match { number, .. }) = self.places.get(&id)
                    && let Some(game) = self.matches.get_mut(&number)
                {
                    game.handle(id, event, &self.config.replays);
                    self.settle(number);
                }
            }
        }
    }

    fn leave(&mut self, id: ClientId) {
        let place = self.places.remove(&id);
        if let Some(place) = &place
            && !self.is_bot(id)
            && self.bots.values().any(|bot| bot.room == place.room())
        {
            let (messages, room) = (self.messages.clone(), place.room().to_owned());
            tokio::spawn(async move {
                tokio::time::sleep(GRACE).await;
                let _ = messages.send(Message::Deserted(room));
            });
        }
        match place {
            Some(Place::Lobby(room)) => {
                let Some(lobby) = self.lobbies.get_mut(&room) else {
                    return;
                };
                lobby.watchers.retain(|watcher| *watcher != id);
                lobby.votes.retain(|voter| *voter != id);
                let players = lobby.members.len();
                lobby.members.retain(|member| member.id != Some(id));
                if lobby.members.is_empty() && lobby.watchers.is_empty() {
                    self.lobbies.remove(&room);
                } else if lobby.members.len() < players {
                    self.changed(&room);
                }
            }
            Some(Place::Match { number, .. }) => {
                let Some(game) = self.matches.get_mut(&number) else {
                    return;
                };
                if game.leave(id, &self.config.replays) {
                    self.report(Err("a client left before the result".to_owned()));
                }
                self.settle(number);
            }
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use tokio::sync::mpsc;

    use super::*;
    use crate::Timing;

    #[tokio::test]
    async fn ignores_pre_handshake_events_without_crashing_rooms_task() {
        let (messages, inbox) = mpsc::unbounded_channel();
        let config = Config {
            replays: PathBuf::from("/tmp/shuai-test-unused"),
            site: PathBuf::from("/tmp/shuai-test-unused"),
            seed: Some(1),
            timing: Timing::default(),
            bots: None,
            duel: None,
        };
        let task = tokio::spawn(run(config, String::new(), messages.clone(), inbox));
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
