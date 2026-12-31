use crate::Timing;
use crate::game::Outcome;
use shuai_sim::prelude::random_map;

use super::{ClientId, Match, Member, Message, Place, Rooms, UnboundedSender};

impl Rooms {
    /// Lets a client watch the running game of a room, or else the next one.
    pub(super) fn watch(&mut self, id: ClientId, room: &str) {
        self.leave(id);
        if self.watch_running(id, room) {
            return;
        }
        (self.lobbies.entry(room.to_owned()).or_default().watchers).push(id);
        self.places.insert(id, Place::Lobby(room.to_owned()));
        self.notify(room);
    }

    /// Returns `false` if the room has no running game.
    pub(super) fn watch_running(&mut self, id: ClientId, room: &str) -> bool {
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

    pub(super) fn start(&mut self, room: String) {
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

    /// Forgets a game that is over.
    pub(super) fn settle(&mut self, number: u64) {
        if self.matches.get(&number).is_some_and(Match::is_over)
            && let Some(game) = self.matches.remove(&number)
        {
            self.report(Ok(game.outcome()));
        }
    }

    /// Tells how a duel ended. Only the first result counts.
    pub(super) fn report(&mut self, result: Result<Outcome, String>) {
        if let Some(duel) = self.config.duel.take() {
            let _ = duel.result.send(result);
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
