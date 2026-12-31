use super::{ClientId, Member, Message, Place, Rooms, SEATS, Seated};
use crate::bots::Seat;

impl Rooms {
    /// Gives a seat to a bot, or opens it without one. It must belong to a bot, to nobody or to
    /// the client, who then watches.
    pub(super) fn give_seat(&mut self, id: ClientId, seat: usize, bot: Option<String>) {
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
    pub(super) fn take_seat(&mut self, id: ClientId, seat: usize, user: &str) {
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
    pub(super) fn stopped(&mut self, user: &str, result: Result<(), String>) {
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

    pub(super) fn is_bot(&self, id: ClientId) -> bool {
        self.bots.values().any(|bot| bot.client == Some(id))
    }

    /// Stops the bots of a room that no person is in.
    pub(super) fn clear(&mut self, room: &str) {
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
}
