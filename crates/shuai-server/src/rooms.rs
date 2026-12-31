//! The rooms where clients wait, and the games they start.

use std::collections::HashMap;
use std::time::Duration;

use serde_json::json;
use shuai_sim::prelude::random_map;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};

use crate::bots::{Seat, Seated};
use crate::game::{Match, Outcome};
use crate::socket::{Client, ClientId, Event, Message};
use crate::{Config, Timing};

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

    fn username(&mut self, user: &str) -> String {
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
        if let Some(bot) = self.bots.get_mut(user) {
            bot.client = Some(id);
            if let Some(member) = lobby.members.iter_mut().find(|it| it.user == user) {
                member.id = Some(id);
                self.places.insert(id, Place::Lobby(room.to_owned()));
                // The votes stay, so a person can press Start while the bot loads.
                self.notify(room);
                return;
            }
            if lobby.members.len() >= SEATS {
                // Others took the seats during the game.
                self.bots.remove(user);
                return;
            }
        }
        if lobby.members.len() == MAX_PLAYERS {
            return;
        }
        let is_duel = self.config.duel.is_some();
        if is_duel && lobby.members.iter().any(|it| it.username == username) {
            return;
        }
        let member = Member {
            id: Some(id),
            user: user.to_owned(),
            username,
        };
        let bot = (lobby.members.iter()).rposition(|it| self.bots.contains_key(&it.user));
        match bot {
            // A guest takes the place of a bot.
            Some(seat) if lobby.members.len() >= SEATS => {
                let bot = std::mem::replace(&mut lobby.members[seat], member);
                self.bots.remove(&bot.user);
            }
            // A bot is back sooner after a game, but a person keeps the first seat.
            Some(seat) if !self.bots.contains_key(user) => lobby.members.insert(seat, member),
            _ => lobby.members.push(member),
        }
        if is_duel {
            // The names are in the order of the seats.
            lobby
                .members
                .sort_by(|one, other| one.username.cmp(&other.username));
        }
        self.places.insert(id, Place::Lobby(room.to_owned()));
        self.changed(room);
    }

    /// Lets a client watch the running game of a room, or else join the next one. A person who
    /// joined during a game would hold up its bots, which start the next one by themselves.
    fn visit(&mut self, id: ClientId, room: &str, user: &str) {
        self.leave(id);
        if self.watch_running(id, room) {
            return;
        }
        let members = (self.lobbies.get(room)).map_or(&[][..], |lobby| &lobby.members);
        if members.len() >= SEATS && members.iter().all(|it| self.bots.contains_key(&it.user)) {
            self.watch(id, room);
            return;
        }
        let is_empty = !self.lobbies.contains_key(room);
        self.join(id, room, user);
        if is_empty && self.bots.values().all(|bot| bot.room != room) {
            let default = (self.config.bots.as_ref()).and_then(|bots| bots.names.first().cloned());
            if default.is_some() {
                self.give_seat(id, 1, default);
            }
        }
    }

    /// Gives a seat to a bot, or opens it without one. It must belong to a bot, to nobody or to
    /// the client, who then watches.
    fn give_seat(&mut self, id: ClientId, seat: usize, bot: Option<String>) {
        let Some(Place::Lobby(room)) = self.places.get(&id) else {
            return;
        };
        let room = room.clone();
        let offers = self
            .config
            .bots
            .as_ref()
            .map_or(&[][..], |bots| &bots.names);
        if seat >= SEATS || bot.as_ref().is_some_and(|bot| !offers.contains(bot)) {
            return;
        }
        let Some(lobby) = self.lobbies.get_mut(&room) else {
            return;
        };
        if let Some(member) = lobby.members.get(seat) {
            if member.id == Some(id) {
                lobby.watchers.push(id);
            } else if self.bots.remove(&member.user).is_none() {
                return;
            }
            lobby.members.remove(seat);
        }
        if let Some(member) = bot.and_then(|bot| self.start_bot(&room, bot))
            && let Some(lobby) = self.lobbies.get_mut(&room)
        {
            let seat = seat.min(lobby.members.len());
            lobby.members.insert(seat, member);
        }
        self.changed(&room);
    }

    /// Seats a client that watches, or moves a player. A bot in the seat leaves or moves.
    fn take_seat(&mut self, id: ClientId, seat: usize, user: &str) {
        let Some(Place::Lobby(room)) = self.places.get(&id) else {
            return;
        };
        let room = room.clone();
        let username = self.username(user);
        let Some(lobby) = self.lobbies.get_mut(&room) else {
            return;
        };
        let is_free =
            (lobby.members.get(seat)).is_none_or(|member| self.bots.contains_key(&member.user));
        if seat >= SEATS || !is_free {
            return;
        }
        if let Some(own) = lobby.members.iter().position(|it| it.id == Some(id)) {
            if seat < lobby.members.len() {
                lobby.members.swap(own, seat);
            }
        } else {
            lobby.watchers.retain(|watcher| *watcher != id);
            let member = Member {
                id: Some(id),
                user: user.to_owned(),
                username,
            };
            if seat < lobby.members.len() {
                let bot = std::mem::replace(&mut lobby.members[seat], member);
                self.bots.remove(&bot.user);
            } else {
                lobby.members.push(member);
            }
        }
        self.changed(&room);
    }

    /// Starts a bot, and returns the seat that waits for it.
    fn start_bot(&mut self, room: &str, name: String) -> Option<Member> {
        let user = format!("{:032x}", fastrand::u128(..));
        let playing = (self.config.bots.as_ref()?.play)(Seat {
            bot: name.clone(),
            url: self.url.clone(),
            room: room.to_owned(),
            user: user.clone(),
        });
        let (messages, key) = (self.messages.clone(), user.clone());
        let task = tokio::spawn(async move {
            let result = playing.await;
            let _ = messages.send(Message::Stopped(key, result));
        });
        let bot = Seated {
            room: room.to_owned(),
            client: None,
            task: task.abort_handle(),
        };
        self.bots.insert(user.clone(), bot);
        self.usernames.insert(user.clone(), name.clone());
        Some(Member {
            id: None,
            user,
            username: name,
        })
    }

    /// Frees the seat of a bot that ended by itself, and says why.
    fn stopped(&mut self, user: &str, result: Result<(), String>) {
        let Some(bot) = self.bots.remove(user) else {
            return;
        };
        if let Some(lobby) = self.lobbies.get_mut(&bot.room) {
            lobby.members.retain(|member| member.user != user);
        }
        self.changed(&bot.room);
        // The page shows the reason until the room changes again.
        if let Err(error) = result {
            tracing::warn!(error, "a seated bot stopped");
            let name = self.usernames.get(user);
            for (id, place) in &self.places {
                if place.room() == bot.room
                    && let Some(client) = self.clients.get(id)
                {
                    client.emit("bot_failed", (name, &error));
                }
            }
        }
    }

    fn is_bot(&self, id: ClientId) -> bool {
        self.bots.values().any(|bot| bot.client == Some(id))
    }

    /// Stops the bots of a room that no person is in.
    fn clear(&mut self, room: &str) {
        let has_person =
            (self.places.iter()).any(|(id, place)| place.room() == room && !self.is_bot(*id));
        if has_person {
            return;
        }
        self.bots.retain(|_, bot| bot.room != room);
        if let Some(lobby) = self.lobbies.get_mut(room) {
            // The others leave when their connections close.
            lobby.members.retain(|member| member.id.is_some());
            if lobby.members.is_empty() {
                self.lobbies.remove(room);
            }
        }
    }

    /// Lets a client watch the running game of a room, or else the next one.
    fn watch(&mut self, id: ClientId, room: &str) {
        self.leave(id);
        if self.watch_running(id, room) {
            return;
        }
        (self.lobbies.entry(room.to_owned()).or_default().watchers).push(id);
        self.places.insert(id, Place::Lobby(room.to_owned()));
        self.notify(room);
    }

    /// Returns `false` if the room has no running game.
    fn watch_running(&mut self, id: ClientId, room: &str) -> bool {
        let running = (self.matches.iter_mut())
            .filter(|(_, game)| game.room == room && !game.is_over())
            .max_by_key(|(number, _)| **number);
        if let Some((&number, game)) = running
            && let Some(client) = self.clients.get(&id)
        {
            game.watch(id, client.clone());
            let room = room.to_owned();
            self.places.insert(id, Place::Match { number, room });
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
        let members = &lobby.members;
        // Whoever watches seated bots starts them.
        let may_vote = members.iter().any(|it| it.id == Some(id))
            || members.iter().all(|it| self.bots.contains_key(&it.user));
        if wanted && may_vote {
            lobby.votes.push(id);
        }
        let is_ready = |it: &Member| it.id.is_some_and(|id| lobby.votes.contains(&id));
        let is_bot = |id| self.bots.values().any(|bot| bot.client == Some(id));
        if members.len() >= 2
            && members.iter().all(is_ready)
            && !lobby.votes.iter().all(|voter| is_bot(*voter))
        {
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
            .filter_map(|Member { id, username, .. }| {
                let id = id?;
                Some((id, self.clients.get(&id)?.clone(), username))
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
        let place = || Place::Match {
            number,
            room: room.clone(),
        };
        for (id, ..) in &players {
            self.places.insert(*id, place());
        }
        for id in &lobby.watchers {
            self.places.insert(*id, place());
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
                game.watch(id, client.clone());
            }
        }
        self.matches.insert(number, game);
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

    /// Forgets a game that is over.
    fn settle(&mut self, number: u64) {
        if self.matches.get(&number).is_some_and(Match::is_over)
            && let Some(game) = self.matches.remove(&number)
        {
            self.report(Ok(game.outcome()));
        }
    }

    /// Tells how a duel ended. Only the first result counts.
    fn report(&mut self, result: Result<Outcome, String>) {
        if let Some(duel) = self.config.duel.take() {
            let _ = duel.result.send(result);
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
        let index = |id| lobby.members.iter().position(|it| it.id == Some(id));
        let which = |is: &dyn Fn(&Member) -> bool| -> Vec<usize> {
            (0..lobby.members.len())
                .filter(|index| is(&lobby.members[*index]))
                .collect()
        };
        let bots = which(&|it| self.bots.contains_key(&it.user));
        let loading = which(&|it| it.id.is_none());
        let offers = self.config.bots.as_ref().map(|bots| &bots.names);
        let players: Vec<_> = (0..lobby.members.len()).collect();
        let teams: Vec<_> = players.iter().map(|player| player + 1).collect();
        let votes: Vec<_> = lobby
            .votes
            .iter()
            .filter_map(|voter| index(*voter))
            .collect();
        let usernames: Vec<_> = lobby.members.iter().map(|it| &it.username).collect();
        let players_here = lobby.members.iter().filter_map(|it| it.id.as_ref());
        let everyone = players_here.chain(&lobby.watchers);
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
                // The official server does not send the rest.
                "bots": bots,
                "loading": loading,
                "offers": offers,
            });
            if let Some(client) = self.clients.get(id) {
                client.emit("queue_update", [update]);
            }
        }
    }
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
