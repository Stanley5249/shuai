//! Plays whole matches for two with a [`Bot`] of the simulator.

use std::time::Duration;

use miette::{IntoDiagnostic, Report, miette};
use shuai_client::prelude::*;
use shuai_sim::prelude::{Bot, Grid, Score, Terrain, View};
use sioc::prelude::*;
use thiserror::Error;

use crate::game::GameState;
use crate::session::{MatchContext, MatchError, next_event};

const GAME_OVER_TIMEOUT: Duration = Duration::from_secs(10);
/// How many turns to wait for the server to take the last attack.
const MAX_WAIT: i64 = 4;

/// Why no bot can play this match.
#[derive(Debug, Error, PartialEq, Eq)]
enum UnsupportedGame {
    /// Chess-clock turns advance by different rules.
    #[error("chess-clock games advance turns by different rules")]
    ChessClock,
    /// A spectator cannot move.
    #[error("spectators cannot move")]
    Spectator,
}

/// Rejects matches with rules that the simulator does not have.
fn check_supported(start: &GameStartData) -> Result<(), UnsupportedGame> {
    if start.player_index == INDEX_SPECTATOR {
        return Err(UnsupportedGame::Spectator);
    }
    if start.chess_clock.is_some() || start.chess_clock_config.is_some() {
        return Err(UnsupportedGame::ChessClock);
    }
    Ok(())
}

/// How a match ended for the bot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ending {
    pub won: bool,
    /// The last turn that the bot saw.
    pub turn: u32,
}

/// Plays one match with a new bot until `game_over`, or until `shutdown` is requested. Returns
/// `None` if nobody won before that.
///
/// It treats swamps and tunnels as normal land, which only costs armies.
///
/// # Errors
/// Returns [`MatchError::Abandon`] if the match is not a normal game for two,
/// [`MatchError::Eliminated`] if `game_over` does not follow a loss, and
/// [`MatchError::Fatal`] if the state or the connection cannot be trusted.
pub async fn play_whole_match(
    context: MatchContext<'_>,
    bot: Box<dyn Bot>,
) -> Result<Option<Ending>, MatchError> {
    let MatchContext {
        start,
        rx,
        tx,
        shutdown,
        ..
    } = context;
    (shutdown.run_until_cancelled(play(start, rx, tx, bot)).await).unwrap_or(Ok(None))
}

async fn play(
    start: Box<GameStartData>,
    rx: &mut SocketReceiver,
    tx: &GeneralsIoSender,
    mut bot: Box<dyn Bot>,
) -> Result<Option<Ending>, MatchError> {
    check_supported(&start).map_err(|error| MatchError::Abandon(Report::from_err(error)))?;
    if start.usernames.len() != 2 {
        return Err(MatchError::Abandon(miette!(
            "the bot plays against one opponent"
        )));
    }
    let mut game = GameState::default();
    game.start(start).into_diagnostic()?;
    let mut last_turn = -1;
    let mut last_attack = -1;
    let mut submitted = 0;
    loop {
        match next_event(rx).await? {
            GeneralsIoEvent::GameUpdate(Event { payload, .. }) => {
                game.update(payload.data).into_diagnostic()?;
            }
            GeneralsIoEvent::GameOver(_) => return Ok(None),
            event @ (GeneralsIoEvent::GameWon(_) | GeneralsIoEvent::GameLost(_)) => {
                tracing::info!(turn = last_turn, result = event.name(), "match decided");
                let ending = tokio::time::timeout(GAME_OVER_TIMEOUT, game_over(rx)).await;
                let won = matches!(event, GeneralsIoEvent::GameWon(_));
                ending.unwrap_or_else(|_| {
                    let report = miette!("the match end was not confirmed in time");
                    Err(if won {
                        MatchError::Fatal(report)
                    } else {
                        MatchError::Eliminated(report)
                    })
                })?;
                let turn = u32::try_from(last_turn).unwrap_or(0);
                return Ok(Some(Ending { won, turn }));
            }
            _ => continue,
        }
        let Some(view) = view(&game) else { continue };
        let turn = i64::from(view.turn);
        // After a missed tick, the queue still holds the last attack. Another one would
        // keep every later attack a tick late.
        let is_queued = view.attack_index < i64::from(submitted);
        if turn == last_turn {
            continue;
        }
        if is_queued && turn - last_attack <= MAX_WAIT {
            last_turn = turn;
            bot.watch(&view, None);
            continue;
        }
        last_turn = turn;
        // A decision can take a second, such as the one that plans the fighter's opening.
        let attack;
        (bot, attack) = tokio::task::spawn_blocking(move || {
            let attack = bot.decide(&view);
            (bot, attack)
        })
        .await
        .into_diagnostic()?;
        if let Some(attack) = attack {
            submitted += 1;
            last_attack = turn;
            let tile = |tile| i32::try_from(tile).expect("map tiles fit the wire type");
            tx.attack(tile(attack.start), tile(attack.end), attack.half, submitted)
                .await
                .into_diagnostic()?;
            tracing::debug!(turn, ?attack, submitted, "submitted attack");
        }
    }
}

async fn game_over(rx: &mut SocketReceiver) -> Result<(), MatchError> {
    while !matches!(next_event(rx).await?, GeneralsIoEvent::GameOver(_)) {}
    Ok(())
}

/// Returns what the simulator's bots read, or `None` before the first update.
fn view(game: &GameState) -> Option<View> {
    let observation = game.observation()?;
    let map = game.map()?.view();
    let position = |&tile: &i64| usize::try_from(tile).ok();
    Some(View {
        player: usize::try_from(game.metadata()?.player_index).ok()?,
        grid: Grid {
            width: map.armies.width(),
            height: map.armies.height(),
        },
        turn: u32::try_from(observation.turn).ok()?,
        armies: (map.armies.as_slice().iter())
            .map(|&army| i32::try_from(army).unwrap_or(i32::MAX))
            .collect(),
        terrain: (map.terrain.as_slice().iter())
            .map(|&code| match code {
                -1 => Terrain::Empty,
                -2 => Terrain::Mountain,
                -3 => Terrain::Fog,
                -4 => Terrain::FogObstacle,
                player => Terrain::Player(u8::try_from(player).unwrap_or(u8::MAX)),
            })
            .collect(),
        cities: game.cities().iter().filter_map(position).collect(),
        generals: observation.generals.iter().map(position).collect(),
        scores: (observation.scores.iter())
            .map(|score| Score {
                player: usize::try_from(score.i).unwrap_or(usize::MAX),
                army: score.total,
                land: u32::try_from(score.tiles).unwrap_or(0),
                dead: score.dead,
                has_kill: score.has_kill,
                release_progress: score.neutralize_in,
            })
            .collect(),
        attack_index: observation.attack_index.unwrap_or(0),
    })
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};
    use shuai_sim::prelude::{Attack, Game, Updates, random_map};
    use tokio_util::sync::CancellationToken;

    use super::*;
    use crate::session::SurrenderOnce;
    use crate::test_support::{FakeServer, game_start_data};

    fn mover(view: &View) -> Option<Attack> {
        let me = Terrain::Player(u8::try_from(view.player).unwrap());
        (0..view.grid.size())
            .filter(|&tile| view.terrain[tile] == me && view.armies[tile] > 1)
            .max_by_key(|&tile| view.armies[tile])
            .and_then(|start| {
                view.grid
                    .neighbors(start)
                    .find(|&end| {
                        !matches!(
                            view.terrain[end],
                            Terrain::Mountain | Terrain::Fog | Terrain::FogObstacle
                        )
                    })
                    .map(|end| Attack {
                        start,
                        end,
                        half: false,
                    })
            })
    }

    #[test]
    fn chess_clock_and_spectator_games_are_unsupported() {
        let check = |key: &str, value: Value| {
            let mut start = game_start_data();
            start[key] = value;
            check_supported(&serde_json::from_value(start).unwrap())
        };
        let clock = json!({
            "clockIncrement": 1.0, "startingClock": 1.0, "decayBufferMs": 1.0,
            "dontLimitMoveSpeed": false,
        });
        assert_eq!(
            check("chessClockConfig", clock),
            Err(UnsupportedGame::ChessClock)
        );
        assert_eq!(
            check("playerIndex", json!(-1)),
            Err(UnsupportedGame::Spectator)
        );
        assert_eq!(check("playerIndex", json!(0)), Ok(()));
    }

    /// A 2x2 map, with a general on tile 0 that has armies to move.
    fn update(turn: usize, attack_index: usize) -> Value {
        json!(["game_update", {
            "turn": turn, "scores": [], "attackIndex": attack_index, "generals": [0, -1],
            "map_diff": [0, 10, 2, 2, 9, 0, 0, 0, 0, -1, -1, -1],
            "cities_diff": [0, 0], "pings": null, "chessClock": null,
        }])
    }

    #[tokio::test]
    async fn a_bot_attacks_once_per_turn_unless_its_last_attack_is_still_queued() {
        let mut server = FakeServer::start().await;
        let (_client, tx, mut rx) = server.connect();
        assert!(matches!(rx.recv().await, Some(ServerPacket::Connect(_))));
        let surrender = SurrenderOnce::default();
        let shutdown = CancellationToken::new();
        let context = MatchContext {
            start: Box::new(serde_json::from_value(game_start_data()).unwrap()),
            rx: &mut rx,
            tx: &tx,
            surrender: &surrender,
            shutdown: &shutdown,
        };
        let script = async {
            server.send(&update(60, 0));
            assert_eq!(server.expect("attack").await[3], 1);
            // The same turn again, a tick that missed the attack, then one that took it.
            for (turn, attack_index) in [(60, 1), (61, 0), (62, 1)] {
                server.send(&update(turn, attack_index));
            }
            assert_eq!(server.expect("attack").await[3], 2);
            server.send(&json!(["game_won"]));
            server.send(&json!(["game_over"]));
        };
        let (result, ()) = tokio::join!(play_whole_match(context, Box::new(mover)), script);
        result.unwrap();
        tx.leave_game().await.unwrap();
        server.expect("leave_game").await;
    }

    /// The simulator sends its games like the server does.
    #[test]
    fn a_bot_sees_what_the_simulator_shows() {
        let mut game = Game::new(&random_map(&[0, 1], 1)).unwrap();
        let mut bots = [0, 1].map(|_| Box::new(mover) as Box<dyn Bot>);
        let mut updates = Updates::default();
        let mut state = GameState::default();
        (state.start(Box::new(serde_json::from_value(game_start_data()).unwrap()))).unwrap();
        for turn in 0..150 {
            if turn == 140 {
                game.leave(1);
            }
            let update = serde_json::to_value(updates.next(&game, 0)).unwrap();
            state
                .update(serde_json::from_value(update).unwrap())
                .unwrap();
            let is_over = game.winning_team().is_some();
            assert_eq!(view(&state), Some(game.view(0, is_over)));
            for (player, bot) in bots.iter_mut().enumerate() {
                if let Some(attack) = bot.decide(&game.view(player, false)) {
                    game.push_attack(player, attack, turn);
                }
            }
            game.tick();
        }
    }

    #[tokio::test]
    async fn a_bot_only_plays_normal_games_for_two() {
        let server = FakeServer::start().await;
        let (_client, tx, mut rx) = server.connect();
        for (field, value) in [
            ("usernames", json!(["a", "b", "c"])),
            (
                "chessClockConfig",
                json!({
                    "clockIncrement": 1.0, "startingClock": 1.0, "decayBufferMs": 1.0,
                    "dontLimitMoveSpeed": false,
                }),
            ),
        ] {
            let mut start = game_start_data();
            start[field] = value;
            let start = Box::new(serde_json::from_value(start).unwrap());
            let played = play(start, &mut rx, &tx, Box::new(mover)).await;
            assert!(matches!(played, Err(MatchError::Abandon(_))), "{field}");
        }
    }
}
