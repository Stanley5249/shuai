use super::{ClientId, MAX_PLAYERS, Member, Place, Rooms, SEATS, json};

impl Rooms {
    pub(super) fn username(&mut self, user: &str) -> String {
        let guest = format!("Guest {}", self.usernames.len() + 1);
        self.usernames
            .entry(user.to_owned())
            .or_insert(guest)
            .clone()
    }

    pub(super) fn join(&mut self, id: ClientId, room: &str, user: &str) {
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
    pub(super) fn visit(&mut self, id: ClientId, room: &str, user: &str) {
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

    pub(super) fn vote(&mut self, id: ClientId, wanted: bool) {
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

    /// Clears the votes, as the official server does whenever a lobby changes.
    pub(super) fn changed(&mut self, room: &str) {
        if let Some(lobby) = self.lobbies.get_mut(room) {
            lobby.votes.clear();
        }
        self.notify(room);
    }

    pub(super) fn notify(&self, room: &str) {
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
