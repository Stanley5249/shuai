//! What JavaScript can ask of its sandbox.

use std::sync::Arc;

use serde::Deserialize;
use serde_json::{Value, json};
use shuai_net::{Network, Shuai, Thoughts};
use shuai_sim::prelude::*;
use shuai_sim::update::ScoreUpdate;

/// The best moves that `think` returns.
const LISTED_MOVES: usize = 5;

/// One request. All but `create`, `open` and `bots` need a game from one of the first two.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[expect(missing_docs, reason = "the fields are those of the simulator")]
pub enum Request {
    /// Starts a game. Returns its names, colors and map.
    Create {
        id: String,
        map: Map,
        players: Vec<Player>,
    },
    /// Opens the bytes of a replay file at turn 0. Returns the same as `create`.
    Open { file: Vec<u8> },
    /// Plays one turn. Returns who lost.
    Tick,
    /// Shows a turn that was played before.
    Seek { turn: u32 },
    /// Forgets the turns after the shown one.
    Branch,
    /// Lets a bot play a player, or commands if `bot` is `null`.
    Assign { player: usize, bot: Option<String> },
    /// Appends to a player's attack queue.
    Attack {
        player: usize,
        start: usize,
        end: usize,
        half: bool,
        #[serde(default)]
        index: i64,
    },
    /// Removes the newest attack.
    Undo { player: usize },
    /// Empties the attack queue.
    Clear { player: usize },
    /// Gives up, which can end the game at once.
    Surrender { player: usize },
    /// Gives up by leaving, which lets the game play one more turn.
    Leave { player: usize },
    /// Returns the shown turn as one player sees it, or in full without a `viewer`.
    View { viewer: Option<usize> },
    /// Returns the next `game_update` of each player, and the winning team.
    Updates,
    /// Returns the game as the bytes of a replay file.
    Record,
    /// Returns what the loaded network thinks of a player's position on the shown turn, or
    /// `null` without a network or in a game that it cannot play.
    Think { player: usize },
    /// Returns the names of the bots.
    Bots,
}

/// Where a map comes from.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Map {
    /// A random map, which the same teams and seed give again.
    Seed(u64),
    /// The text form of a [`Setup`].
    Text(String),
}

/// One player of a new game.
#[derive(Debug, Deserialize)]
#[expect(missing_docs, reason = "the fields are those of the simulator")]
pub struct Player {
    pub name: String,
    pub team: u8,
    /// The bot that plays, or `null` if commands do.
    pub bot: Option<String>,
}

/// Keeps a [`Shuai`] observer synced to the shown turn so `think` never replays from turn 0
/// on repeated queries or forward ticks.
struct ThoughtCache {
    player: usize,
    /// The turn that `bot` has observed up to (its observer has watched `0..turn`).
    turn: u32,
    bot: Shuai,
    thoughts: Option<Thoughts>,
}

/// The game of this module, once there is one.
#[derive(Default)]
pub struct Host {
    roster: Arc<Roster>,
    network: Option<Arc<Network>>,
    sandbox: Option<Sandbox>,
    thought_cache: Option<ThoughtCache>,
    /// One per player.
    updates: Vec<Updates>,
}

impl Host {
    /// Adds the bot `shuai` with the network in a safetensors file. Replies like
    /// [`Self::handle`]. A game keeps the bots that it started with.
    pub fn load_network(&mut self, file: &[u8]) -> Vec<u8> {
        let reply = match Network::decode(file) {
            Ok(network) => {
                let network = Arc::new(network);
                self.network = Some(Arc::clone(&network));
                let mut roster = Roster::default();
                Shuai::join(&mut roster, network);
                self.roster = Arc::new(roster);
                self.thought_cache = None;
                json!({ "ok": null })
            }
            Err(error) => json!({ "error": error.to_string() }),
        };
        reply.to_string().into_bytes()
    }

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
        let request = match request {
            Request::Create { id, map, players } => {
                return create(id, map, players, Arc::clone(&self.roster))
                    .map(|sandbox| self.show(sandbox));
            }
            Request::Open { file } => {
                if file.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
                    let sandbox = Sandbox::open_self_play(&file, Arc::clone(&self.roster))
                        .map_err(|error| error.to_string())?;
                    return Ok(self.show(sandbox));
                }
                let replay = Replay::decode(&file).map_err(|error| error.to_string())?;
                return Ok(self.show(Sandbox::open(&replay, Arc::clone(&self.roster))));
            }
            Request::Bots => return Ok(json!(self.roster.names().collect::<Vec<_>>())),
            request => request,
        };
        if let Request::Think { player } = request {
            let sandbox = self.sandbox.as_ref().ok_or("there is no game yet")?;
            return Ok(think(
                sandbox,
                self.network.as_ref(),
                &mut self.thought_cache,
                player,
            ));
        }
        if let Request::Updates = request {
            let sandbox = self.sandbox.as_ref().ok_or("there is no game yet")?;
            let game = sandbox.game();
            let updates: Vec<_> = (self.updates.iter_mut().enumerate())
                .map(|(player, updates)| updates.next(game, player))
                .collect();
            return Ok(json!({ "updates": updates, "winning_team": game.winning_team() }));
        }
        if let Request::Tick = request {
            let sandbox = self.sandbox.as_mut().ok_or("there is no game yet")?;
            return Ok(json!(tick_with_cache(sandbox, &mut self.thought_cache)));
        }
        if matches!(
            request,
            Request::Seek { .. } | Request::Branch | Request::Assign { .. }
        ) {
            self.thought_cache = None;
        }
        let sandbox = self.sandbox.as_mut().ok_or("there is no game yet")?;
        play(sandbox, request).map_err(|error| error.to_string())
    }

    fn show(&mut self, sandbox: Sandbox) -> Value {
        let start = sandbox.start();
        let shown = json!({
            "id": start.id,
            "usernames": start.usernames,
            "colors": start.colors,
            "map": start.setup.to_string(),
        });
        self.updates = vec![Updates::default(); start.usernames.len()];
        self.thought_cache = None;
        self.sandbox = Some(sandbox);
        shown
    }
}

fn tick_with_cache(sandbox: &mut Sandbox, cache: &mut Option<ThoughtCache>) -> Vec<Defeat> {
    let prev = cache.as_ref().and_then(|cached| {
        let turn = sandbox.game().turn();
        (cached.turn == turn && !sandbox.game().is_dead(cached.player)).then(|| {
            (
                cached.player,
                turn,
                sandbox.game().view(cached.player, false),
            )
        })
    });
    let defeats = sandbox.tick();
    let new_turn = sandbox.game().turn();
    match (cache.as_mut(), prev) {
        (Some(cached), Some((player, prev_turn, prev_view))) if new_turn == prev_turn + 1 => {
            let move_made = (sandbox.game().moves().iter().rev())
                .take_while(|step| step.turn >= prev_turn)
                .find(|step| step.turn == prev_turn && step.player == player)
                .map(|step| Attack {
                    start: step.start,
                    end: step.end,
                    half: step.half,
                });
            cached.bot.watch(&prev_view, move_made);
            cached.turn = new_turn;
            cached.thoughts = None;
        }
        _ => {
            *cache = None;
        }
    }
    defeats
}

fn create(
    id: String,
    map: Map,
    players: Vec<Player>,
    roster: Arc<Roster>,
) -> Result<Sandbox, String> {
    let teams: Vec<u8> = players.iter().map(|player| player.team).collect();
    let setup = match map {
        Map::Seed(seed) => check_teams(&teams).map(|()| random_map(&teams, seed)),
        Map::Text(text) => text.parse().map(|setup| Setup { teams, ..setup }),
    };
    let setup = setup.map_err(|error| error.to_string())?;
    let (names, bots) = (players.into_iter())
        .map(|player| (player.name, player.bot))
        .unzip();
    Sandbox::new(id, setup, names, bots, roster).map_err(|error| error.to_string())
}

fn play(sandbox: &mut Sandbox, request: Request) -> Result<Value, SandboxError> {
    match request {
        Request::Seek { turn } => sandbox.seek(turn),
        Request::Branch => sandbox.branch(),
        Request::Assign { player, bot } => sandbox.assign(player, bot)?,
        Request::Attack {
            player,
            start,
            end,
            half,
            index,
        } => {
            let attack = Attack { start, end, half };
            sandbox.command(player)?.push_attack(player, attack, index);
        }
        Request::Undo { player } => sandbox.command(player)?.undo_attack(player),
        Request::Clear { player } => sandbox.command(player)?.clear_attacks(player),
        Request::Surrender { player } => sandbox.command(player)?.surrender(player),
        Request::Leave { player } => sandbox.command(player)?.leave(player),
        Request::View { viewer } => return view(sandbox, viewer),
        Request::Record => return Ok(json!(sandbox.record().encode())),
        Request::Create { .. }
        | Request::Open { .. }
        | Request::Tick
        | Request::Updates
        | Request::Think { .. }
        | Request::Bots => {
            unreachable!("the host answers these itself")
        }
    }
    Ok(Value::Null)
}

fn think(
    sandbox: &Sandbox,
    network: Option<&Arc<Network>>,
    cache: &mut Option<ThoughtCache>,
    player: usize,
) -> Value {
    let game = sandbox.game();
    let Some(network) = network else {
        return Value::Null;
    };
    if player >= game.player_count() || game.is_dead(player) {
        return Value::Null;
    }
    let turn = game.turn();
    let needs_rebuild = cache
        .as_ref()
        .is_none_or(|cached| cached.player != player || cached.turn != turn);
    if needs_rebuild {
        let mut bot = Shuai::raw(Arc::clone(network));
        sandbox.show(player, &mut bot);
        *cache = Some(ThoughtCache {
            player,
            turn,
            bot,
            thoughts: None,
        });
    }
    let cached = cache.as_mut().expect("thought cache was just filled");
    if cached.thoughts.is_none() {
        // Evaluate on a clone so `cached.bot` stays strictly at `0..turn` until the next tick.
        let mut probe = cached.bot.clone();
        cached.thoughts = probe.think(&game.view(player, false));
    }
    let Some(Thoughts {
        win,
        general,
        moves,
    }) = &cached.thoughts
    else {
        return Value::Null;
    };
    let moves: Vec<_> = (moves.iter().take(LISTED_MOVES))
        .map(|(attack, chance)| json!({ "attack": attack, "chance": chance }))
        .collect();
    json!({ "win": win, "general": general, "moves": moves })
}

/// Returns a board without the diffs of the protocol, and what the lab shows around it.
fn view(sandbox: &Sandbox, viewer: Option<usize>) -> Result<Value, SandboxError> {
    let game = sandbox.game();
    if let Some(player) = viewer.filter(|player| *player >= game.player_count()) {
        return Err(SandboxError::NoPlayer(player));
    }
    let view = game.view(viewer.unwrap_or(0), viewer.is_none());
    let terrain: Vec<_> = view.terrain.iter().map(|terrain| terrain.code()).collect();
    let scores: Vec<_> = view.scores.into_iter().map(ScoreUpdate::from).collect();
    let queues: Vec<Vec<_>> = (0..game.player_count())
        .map(|player| game.queue(player).collect())
        .collect();
    Ok(json!({
        "width": view.grid.width,
        "height": view.grid.height,
        "armies": view.armies,
        "terrain": terrain,
        "cities": view.cities,
        "generals": view.generals,
        "scores": scores,
        "turn": view.turn,
        "end": sandbox.end(),
        "winning_team": game.winning_team(),
        "teams": sandbox.start().setup.teams,
        "players": sandbox.players(),
        "queues": queues,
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

    fn players(bots: &[Option<&str>]) -> Value {
        (bots.iter().zip(1..))
            .map(
                |(bot, team)| json!({ "name": format!("player {team}"), "team": team, "bot": bot }),
            )
            .collect()
    }

    #[test]
    fn a_text_map_is_played_recorded_and_opened_again() {
        let mut host = Host::default();
        assert_eq!(
            ask(&mut host, &json!({ "type": "bots" })).unwrap(),
            json!([])
        );
        let mut ask = |request: Value| ask(&mut host, &request).unwrap();
        let created = ask(json!({
            "type": "create", "id": "test", "map": { "text": "A . . . B\n. . 40 . ." },
            "players": players(&[None, None]),
        }));
        for _ in 0..4 {
            ask(json!({ "type": "tick" }));
        }
        ask(json!({ "type": "attack", "player": 0, "start": 0, "end": 1, "half": false }));
        let queued = ask(json!({ "type": "view", "viewer": 0 }));
        assert_eq!(
            queued["queues"][0],
            json!([{ "start": 0, "end": 1, "half": false }])
        );
        assert_eq!(queued["generals"], json!([0, null]));
        ask(json!({ "type": "tick" }));
        let updates = ask(json!({ "type": "updates" }));
        assert_eq!(updates["updates"].as_array().unwrap().len(), 2);
        ask(json!({ "type": "surrender", "player": 0 }));
        let last = ask(json!({ "type": "view", "viewer": null }));
        assert_eq!(last["winning_team"], 2);

        let file = ask(json!({ "type": "record" }));
        assert_eq!(ask(json!({ "type": "open", "file": file })), created);
        ask(json!({ "type": "seek", "turn": 5 }));
        let replayed = ask(json!({ "type": "view", "viewer": null }));
        for field in ["armies", "terrain", "scores", "winning_team", "end"] {
            assert_eq!(replayed[field], last[field], "{field}");
        }
    }

    #[test]
    fn self_play_preserves_trailing_waits_and_exports_standard_moves() {
        let mut host = Host::default();
        let setup: Setup = "A . . B".parse().unwrap();
        let mut data = json!({
            "game_id":"wait", "setup":setup, "end_tick":200, "winner":null, "move_count":0,
            "moves":[], "exits":[]
        });
        let open = |game: &Value| json!({"type":"open","file":serde_json::to_vec(game).unwrap()});
        ask(&mut host, &open(&data)).unwrap();
        for tick in [200, 0, 123, 500] {
            ask(&mut host, &json!({"type":"seek","turn":tick})).unwrap();
            let view = ask(&mut host, &json!({"type":"view","viewer":null})).unwrap();
            assert_eq!(view["end"], 200);
            assert_eq!(view["turn"], tick.min(200));
        }
        data["move_count"] = json!(1);
        ask(&mut host, &open(&data)).unwrap_err();
        data["moves"] = json!([{"player":0,"start":0,"end":1,"half":false,"turn":4}]);
        ask(&mut host, &open(&data)).unwrap();
        let file = ask(&mut host, &json!({"type":"record"})).unwrap();
        let bytes: Vec<u8> = serde_json::from_value(file).unwrap();
        let replay = Replay::decode(&bytes).unwrap();
        assert_eq!(replay.moves.len(), 1);
        assert_eq!(replay.finish().turn(), 5);
        data["winner"] = json!(1);
        ask(&mut host, &open(&data)).unwrap_err();
        data["winner"] = json!(null);
        data["moves"][0]["player"] = json!(42);
        ask(&mut host, &open(&data)).unwrap_err();
    }

    #[test]
    fn bad_requests_get_an_error_instead_of_a_panic() {
        let mut host = Host::default();
        ask(&mut host, &json!({ "type": "tick" })).unwrap_err();
        let map = json!({ "seed": 0 });
        let create = |map: &Value, players: Value| json!({ "type": "create", "id": "", "map": map, "players": players });
        let allies = json!([
            { "name": "a", "team": 1, "bot": null }, { "name": "b", "team": 1, "bot": null },
        ]);
        ask(&mut host, &create(&map, players(&[None, None]))).unwrap();
        for request in [
            create(&map, allies),
            create(&map, players(&[None, Some("?")])),
            create(&json!({ "text": "A . B" }), players(&[None, None, None])),
            json!({ "type": "view", "viewer": 2 }),
            json!({ "type": "undo", "player": 2 }),
            json!({ "type": "open", "file": [1, 2, 3] }),
            json!({ "type": "nonsense" }),
        ] {
            ask(&mut host, &request).unwrap_err();
        }
    }
}
