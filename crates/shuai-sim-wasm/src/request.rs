//! What JavaScript can ask for, and the games it runs.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use shuai_sim::bot;
use shuai_sim::prelude::*;

/// One request. Requests about a running game name it by the number `create` returned.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[expect(missing_docs, reason = "the fields are those of the simulator")]
pub enum Request {
    /// Starts a game on a random map. Returns its number.
    Create {
        teams: Vec<u8>,
        seed: u64,
        speed: f64,
        /// The bot that plays each player, or `null` for a remote player.
        bots: Vec<Option<String>>,
    },
    /// Appends to a player's attack queue.
    Attack {
        game: u32,
        player: usize,
        start: usize,
        end: usize,
        half: bool,
        index: i64,
    },
    /// Removes the newest attack.
    Undo { game: u32, player: usize },
    /// Empties the attack queue.
    Clear { game: u32, player: usize },
    /// Gives up, which can end the game at once.
    Surrender { game: u32, player: usize },
    /// Gives up by leaving, which lets the game play one more turn.
    Leave { game: u32, player: usize },
    /// Lets the bots decide and plays one turn. Returns who lost.
    Tick { game: u32 },
    /// Returns the next `game_update` of each player, then the spectators'.
    Updates { game: u32 },
    /// Returns the game as the bytes of a replay file.
    Record {
        game: u32,
        id: String,
        usernames: Vec<String>,
    },
    /// Forgets a game.
    Drop { game: u32 },
    /// Returns the players of a replay file, best first, and how long the game was.
    Summary { file: Vec<u8> },
    /// Returns every `game_update` a spectator of a replay file would receive.
    Replay { file: Vec<u8> },
    /// Returns the names of the bots.
    Bots,
}

/// A defeat, as `game_lost` reports it.
#[derive(Debug, Serialize)]
struct Defeat {
    player: usize,
    killer: Option<usize>,
}

struct Match {
    setup: Setup,
    game: Game,
    bots: Vec<Option<Bot<'static>>>,
    /// One per player, then one for the spectators.
    updates: Vec<Updates>,
}

/// The running games.
#[derive(Default)]
pub struct Host {
    games: HashMap<u32, Match>,
    created: u32,
}

impl Host {
    /// Handles one JSON request. The reply is `{"ok": value}` or `{"error": text}`.
    pub fn handle(&mut self, request: &[u8]) -> Vec<u8> {
        let reply = match serde_json::from_slice(request) {
            Ok(request) => self.answer(request),
            Err(error) => Err(error.to_string()),
        };
        let reply = match reply {
            Ok(value) => json!({ "ok": value }),
            Err(error) => json!({ "error": error }),
        };
        reply.to_string().into_bytes()
    }

    fn answer(&mut self, request: Request) -> Result<Value, String> {
        match request {
            Request::Create {
                teams,
                seed,
                speed,
                bots,
            } => return self.create(&teams, seed, speed, &bots),
            Request::Attack {
                game,
                player,
                start,
                end,
                half,
                index,
            } => {
                let attack = Attack { start, end, half };
                self.player(game, player)?
                    .push_attack(player, attack, index);
            }
            Request::Undo { game, player } => self.player(game, player)?.undo_attack(player),
            Request::Clear { game, player } => self.player(game, player)?.clear_attacks(player),
            Request::Surrender { game, player } => self.player(game, player)?.surrender(player),
            Request::Leave { game, player } => self.player(game, player)?.leave(player),
            Request::Tick { game } => return Ok(json!(self.game(game)?.tick())),
            Request::Updates { game } => {
                let Match { game, updates, .. } = self.game(game)?;
                let updates: Vec<_> = (updates.iter_mut().enumerate())
                    .map(|(viewer, updates)| {
                        updates.next(game, (viewer < game.player_count()).then_some(viewer))
                    })
                    .collect();
                return Ok(json!({ "updates": updates, "winning_team": game.winning_team() }));
            }
            Request::Record {
                game,
                id,
                usernames,
            } => {
                let Match { setup, game, .. } = self.game(game)?;
                return Ok(json!(
                    Replay::record(id, usernames, setup.clone(), game).encode()
                ));
            }
            Request::Drop { game } => {
                self.games.remove(&game);
            }
            Request::Summary { file } => return summary(&file),
            Request::Replay { file } => return replay(&file),
            Request::Bots => return Ok(json!(bot::NAMES)),
        }
        Ok(Value::Null)
    }

    fn create(
        &mut self,
        teams: &[u8],
        seed: u64,
        game_speed: f64,
        bots: &[Option<String>],
    ) -> Result<Value, String> {
        let players = teams.len();
        if !(2..=16).contains(&players) || teams.iter().all(|team| *team == teams[0]) {
            return Err("a game needs 2 to 16 players on at least two teams".to_owned());
        }
        if bots.len() != players {
            return Err("every player needs a bot or null".to_owned());
        }
        let bots = (bots.iter())
            .map(|name| match name {
                Some(name) => bot::create(name)
                    .map(Some)
                    .ok_or_else(|| format!("there is no bot named {name}")),
                None => Ok(None),
            })
            .collect::<Result<_, _>>()?;
        let setup = Setup {
            speed: game_speed,
            ..random_map(teams, seed)
        };
        let game = Game::new(&setup).map_err(|error| error.to_string())?;
        self.created += 1;
        self.games.insert(
            self.created,
            Match {
                setup,
                game,
                bots,
                updates: vec![Updates::default(); players + 1],
            },
        );
        Ok(json!(self.created))
    }

    fn game(&mut self, game: u32) -> Result<&mut Match, String> {
        (self.games.get_mut(&game)).ok_or_else(|| format!("there is no game {game}"))
    }

    fn player(&mut self, game: u32, player: usize) -> Result<&mut Game, String> {
        let game = &mut self.game(game)?.game;
        if player < game.player_count() {
            Ok(game)
        } else {
            Err(format!("there is no player {player}"))
        }
    }
}

impl Match {
    fn tick(&mut self) -> Vec<Defeat> {
        let turn = self.game.turn().into();
        for (player, bot) in self.bots.iter_mut().enumerate() {
            if let Some(bot) = bot
                && !self.game.is_dead(player)
                && let Some(attack) = bot(&self.game.view(player, false))
            {
                self.game.push_attack(player, attack, turn);
            }
        }
        (self.game.tick().into_iter())
            .map(|event| match event {
                Event::Captured { victim, killer } => Defeat {
                    player: victim,
                    killer: Some(killer),
                },
                Event::TimedOut { player } => Defeat {
                    player,
                    killer: None,
                },
            })
            .collect()
    }
}

fn summary(file: &[u8]) -> Result<Value, String> {
    let replay = Replay::decode(file).map_err(|error| error.to_string())?;
    let game = replay.finish();
    let ranking: Vec<_> = (game.scores().iter())
        .map(|score| replay.usernames[score.player].clone())
        .collect();
    Ok(json!({ "id": replay.id, "turns": game.turn(), "ranking": ranking }))
}

fn replay(file: &[u8]) -> Result<Value, String> {
    let replay = Replay::decode(file).map_err(|error| error.to_string())?;
    let mut playback = replay.play();
    let mut spectator = Updates::default();
    let mut updates = vec![spectator.next(playback.game(), None)];
    while !playback.is_finished() {
        playback.tick();
        updates.push(spectator.next(playback.game(), None));
    }
    Ok(json!({
        "id": replay.id,
        "usernames": replay.usernames,
        "teams": replay.setup.teams,
        "speed": replay.setup.speed,
        "updates": updates,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(host: &mut Host, request: &Value) -> Result<Value, Value> {
        let reply: Value =
            serde_json::from_slice(&host.handle(request.to_string().as_bytes())).unwrap();
        reply.get("ok").cloned().ok_or(reply["error"].clone())
    }

    #[test]
    fn a_game_between_a_bot_and_a_quitter_becomes_a_replay() {
        let mut host = Host::default();
        let mut ask = |request: Value| ask(&mut host, &request).unwrap();
        let game = ask(json!({
            "type": "create", "teams": [1, 2], "seed": 3, "speed": 1.0, "bots": ["expander", null],
        }));
        for _ in 0..60 {
            ask(json!({ "type": "tick", "game": game }));
        }
        ask(json!({ "type": "surrender", "game": game, "player": 1 }));
        let last = ask(json!({ "type": "updates", "game": game }));
        assert_eq!(last["winning_team"], 1);
        assert_eq!(last["updates"].as_array().unwrap().len(), 3);

        let file = ask(json!({
            "type": "record", "game": game, "id": "test", "usernames": ["bot", "quitter"],
        }));
        let replay = ask(json!({ "type": "replay", "file": file }));
        assert_eq!(replay["usernames"], json!(["bot", "quitter"]));
        let updates = replay["updates"].as_array().unwrap();
        assert_eq!(
            updates.last().unwrap()["scores"],
            last["updates"][2]["scores"]
        );
    }

    #[test]
    fn bad_requests_get_an_error_instead_of_a_panic() {
        let mut host = Host::default();
        for request in [
            json!({ "type": "tick", "game": 9 }),
            json!({ "type": "create", "teams": [1, 1], "seed": 0, "speed": 1, "bots": [null, null] }),
            json!({ "type": "create", "teams": [1, 2], "seed": 0, "speed": 1, "bots": ["?", null] }),
            json!({ "type": "replay", "file": [1, 2, 3] }),
            json!({ "type": "nonsense" }),
        ] {
            ask(&mut host, &request).unwrap_err();
        }
    }
}
