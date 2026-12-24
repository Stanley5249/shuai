//! Plays whole matches for two with the simulator's [`Fighter`].

use std::time::Duration;

use miette::{IntoDiagnostic, Report, miette};
use shuai_client::prelude::*;
use shuai_sim::bot::Fighter;
use shuai_sim::prelude::{Grid, Score, Terrain, View};
use sioc::prelude::*;

use crate::game::GameState;
use crate::opening::check_supported;
use crate::session::{MatchContext, MatchError, next_event};

const GAME_OVER_TIMEOUT: Duration = Duration::from_secs(10);
/// How many turns to wait for the server to take the last attack.
const MAX_WAIT: i64 = 4;

/// Plays one match until `game_over`, or until `shutdown` is requested.
///
/// It treats swamps and tunnels as normal land, which only costs armies.
///
/// # Errors
/// Returns [`MatchError::Abandon`] if the match is not a normal game for two,
/// [`MatchError::Eliminated`] if `game_over` does not follow a loss, and
/// [`MatchError::Fatal`] if the state or the connection cannot be trusted.
pub async fn play_fighter(context: MatchContext<'_>) -> Result<(), MatchError> {
    let MatchContext {
        start,
        rx,
        tx,
        shutdown,
        ..
    } = context;
    (shutdown.run_until_cancelled(play(start, rx, tx)).await).unwrap_or(Ok(()))
}

async fn play(
    start: Box<GameStartData>,
    rx: &mut SocketReceiver,
    tx: &GeneralsIoSender,
) -> Result<(), MatchError> {
    check_supported(&start).map_err(|error| MatchError::Abandon(Report::from_err(error)))?;
    if start.usernames.len() != 2 {
        return Err(MatchError::Abandon(miette!(
            "the fighter plays against one opponent"
        )));
    }
    let mut game = GameState::default();
    game.start(start).into_diagnostic()?;
    let mut fighter = Fighter::default();
    let mut last_turn = -1;
    let mut submitted = 0;
    loop {
        match next_event(rx).await? {
            GeneralsIoEvent::GameUpdate(Event { payload, .. }) => {
                game.update(payload.data).into_diagnostic()?;
            }
            GeneralsIoEvent::GameOver(_) => return Ok(()),
            event @ (GeneralsIoEvent::GameWon(_) | GeneralsIoEvent::GameLost(_)) => {
                tracing::info!(turn = last_turn, result = event.name(), "match decided");
                let ending = tokio::time::timeout(GAME_OVER_TIMEOUT, game_over(rx)).await;
                return ending.unwrap_or_else(|_| {
                    let report = miette!("the match end was not confirmed in time");
                    Err(match event {
                        GeneralsIoEvent::GameLost(_) => MatchError::Eliminated(report),
                        _ => MatchError::Fatal(report),
                    })
                });
            }
            _ => continue,
        }
        let Some(view) = view(&game) else { continue };
        let turn = i64::from(view.turn);
        // After a missed tick, the queue still holds the last attack. Another one would
        // keep every later attack a tick late.
        let is_queued = view.attack_index < i64::from(submitted);
        if turn == last_turn || is_queued && turn - last_turn <= MAX_WAIT {
            continue;
        }
        last_turn = turn;
        // The first decision plans the opening, which can take half a second.
        let attack;
        (fighter, attack) = tokio::task::spawn_blocking(move || {
            let attack = fighter.decide(&view);
            (fighter, attack)
        })
        .await
        .into_diagnostic()?;
        if let Some(attack) = attack {
            submitted += 1;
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
    use tokio_util::sync::CancellationToken;

    use super::*;
    use crate::session::SurrenderOnce;
    use crate::test_support::{FakeServer, game_start_data};

    /// A 2x2 map, with a general on tile 0 that has armies to move.
    fn update(turn: usize, attack_index: usize) -> Value {
        json!(["game_update", {
            "turn": turn, "scores": [], "attackIndex": attack_index, "generals": [0, -1],
            "map_diff": [0, 10, 2, 2, 9, 0, 0, 0, 0, -1, -1, -1],
            "cities_diff": [0, 0], "pings": null, "chessClock": null,
        }])
    }

    #[tokio::test]
    async fn a_fighter_attacks_once_per_turn_unless_its_last_attack_is_still_queued() {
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
        let (result, ()) = tokio::join!(play_fighter(context), script);
        result.unwrap();
        tx.leave_game().await.unwrap();
        server.expect("leave_game").await;
    }
}
