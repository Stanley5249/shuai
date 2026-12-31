//! Plays whole matches for two with a [`Bot`] of the simulator.

use std::time::{Duration, Instant};

use miette::{IntoDiagnostic, Report, miette};
use shuai_client::prelude::*;
use shuai_sim::prelude::{Bot, Grid, Score, Terrain, View};
use sioc::prelude::*;
use thiserror::Error;

use crate::game::GameState;
use crate::session::{MatchContext, MatchError, next_event, try_next_event};

const GAME_OVER_TIMEOUT: Duration = Duration::from_secs(10);
/// Default tick period for standard 1x generals.io games (500 ms).
const DEFAULT_TICK_PERIOD: Duration = Duration::from_millis(500);
/// Reserve margin for transport + server processing before a decision counts as a deadline miss.
const DEADLINE_SAFETY_MARGIN: Duration = Duration::from_millis(120);
/// How many turns to wait for the server to take the last attack before treating it as rejected.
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
fn check_supported(start: &GameStart) -> Result<(), UnsupportedGame> {
    if start.player_index == INDEX_SPECTATOR {
        return Err(UnsupportedGame::Spectator);
    }
    if start.chess_clock.is_some() || start.chess_clock_config.is_some() {
        return Err(UnsupportedGame::ChessClock);
    }
    Ok(())
}

/// Distinct live-execution counters separating voluntary passes, queue waits, stale updates,
/// rejected/unconfirmed moves, and actual decision deadline misses.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionStats {
    pub updates_received: u32,
    pub stale_updates_dropped: u32,
    pub decisions_made: u32,
    pub submitted_attacks: u32,
    pub voluntary_passes: u32,
    pub pending_skips: u32,
    pub rejected_or_unconfirmed: u32,
    pub deadline_misses: u32,
    pub max_decide_ms: u32,
}

/// How a match ended for the bot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ending {
    pub won: bool,
    /// The last turn that the bot saw.
    pub turn: u32,
    pub stats: ExecutionStats,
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

#[expect(
    clippy::too_many_lines,
    reason = "keeps the live match event loop and telemetry together"
)]
async fn play(
    start: Box<GameStart>,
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
    let mut last_turn = -1_i64;
    let mut last_attack = -1_i64;
    let mut last_attack_index = 0_i64;
    let mut submitted = 0_i64;
    let mut stats = ExecutionStats::default();
    let mut last_update_at: Option<Instant> = None;
    let mut tick_period = DEFAULT_TICK_PERIOD;
    let mut knows_stars = false;

    let finish = |won: bool, last_turn: i64, stats: ExecutionStats| -> Ending {
        tracing::info!(
            turn = last_turn,
            won,
            updates = stats.updates_received,
            stale_dropped = stats.stale_updates_dropped,
            decisions = stats.decisions_made,
            submitted = stats.submitted_attacks,
            passes = stats.voluntary_passes,
            pending_skips = stats.pending_skips,
            rejected = stats.rejected_or_unconfirmed,
            deadline_misses = stats.deadline_misses,
            max_decide_ms = stats.max_decide_ms,
            "live execution summary"
        );
        Ending {
            won,
            turn: u32::try_from(last_turn).unwrap_or(0),
            stats,
        }
    };

    loop {
        let event = next_event(rx).await?;
        let mut decided_event = None;
        match event {
            GeneralsIoEvent::GameUpdate(Event { payload, .. }) => {
                let now = Instant::now();
                if let Some(prev) = last_update_at {
                    let delta = now.saturating_duration_since(prev);
                    if delta >= Duration::from_millis(80) && delta <= Duration::from_secs(2) {
                        let blended = (tick_period.as_millis() * 3 + delta.as_millis()) / 4;
                        tick_period = Duration::from_millis(u64::try_from(blended).unwrap_or(500));
                    }
                }
                last_update_at = Some(now);
                if !knows_stars && let Some(stars) = &payload.stars {
                    tracing::info!(?stars, "players rated");
                    knows_stars = true;
                }
                game.update(payload).into_diagnostic()?;
                stats.updates_received += 1;
                if let Some(idx) = game.observation().and_then(|o| o.attack_index) {
                    last_attack_index = idx;
                }
            }
            GeneralsIoEvent::GameOver(_) => return Ok(None),
            event @ (GeneralsIoEvent::GameWon(_) | GeneralsIoEvent::GameLost(_)) => {
                decided_event = Some(event);
            }
            _ => continue,
        }

        // Drain any additional buffered updates so we never waste compute on stale turns.
        if decided_event.is_none() {
            while let Some(buffered) = try_next_event(rx)? {
                match buffered {
                    GeneralsIoEvent::GameUpdate(Event { payload, .. }) => {
                        game.update(payload).into_diagnostic()?;
                        stats.updates_received += 1;
                        stats.stale_updates_dropped += 1;
                        if let Some(idx) = game.observation().and_then(|o| o.attack_index) {
                            last_attack_index = idx;
                        }
                    }
                    GeneralsIoEvent::GameOver(_) => return Ok(None),
                    event @ (GeneralsIoEvent::GameWon(_) | GeneralsIoEvent::GameLost(_)) => {
                        decided_event = Some(event);
                        break;
                    }
                    _ => {}
                }
            }
        }

        if let Some(event) = decided_event {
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
            return Ok(Some(finish(won, last_turn, stats)));
        }

        let Some(view) = view(&game, last_attack_index) else {
            continue;
        };
        let turn = i64::from(view.turn);
        if turn <= last_turn {
            continue;
        }
        let is_queued = view.attack_index < submitted;
        if is_queued {
            if turn - last_attack <= MAX_WAIT {
                last_turn = turn;
                stats.pending_skips += 1;
                bot = tokio::task::spawn_blocking(move || {
                    bot.watch(&view, None);
                    bot
                })
                .await
                .into_diagnostic()?;
                continue;
            }
            // The server never acknowledged the previous attack within MAX_WAIT turns; treat it
            // as rejected/dropped and resynchronize cleanly so we do not stall.
            stats.rejected_or_unconfirmed += 1;
            tracing::warn!(
                turn,
                submitted,
                ack = view.attack_index,
                "attack unconfirmed past MAX_WAIT; resuming decisions"
            );
        }
        last_turn = turn;
        let decide_started = Instant::now();
        let attack;
        (bot, attack) = tokio::task::spawn_blocking(move || {
            let attack = bot.decide(&view);
            (bot, attack)
        })
        .await
        .into_diagnostic()?;
        let decide_elapsed = decide_started.elapsed();
        let decide_ms = u32::try_from(decide_elapsed.as_millis()).unwrap_or(u32::MAX);
        stats.decisions_made += 1;
        stats.max_decide_ms = stats.max_decide_ms.max(decide_ms);
        let safe_budget = tick_period.saturating_sub(DEADLINE_SAFETY_MARGIN);
        if decide_elapsed > safe_budget {
            stats.deadline_misses += 1;
            tracing::warn!(
                turn,
                decide_ms,
                budget_ms = safe_budget.as_millis(),
                "decision exceeded safe tick deadline"
            );
        }
        if let Some(attack) = attack {
            submitted += 1;
            last_attack = turn;
            stats.submitted_attacks += 1;
            let tile = |tile| i32::try_from(tile).expect("map tiles fit the wire type");
            tx.attack(
                tile(attack.start),
                tile(attack.end),
                attack.half,
                i32::try_from(submitted).expect("attack index fits i32"),
            )
            .await
            .into_diagnostic()?;
            tracing::debug!(turn, ?attack, submitted, decide_ms, "submitted attack");
        } else {
            stats.voluntary_passes += 1;
            tracing::debug!(turn, decide_ms, "voluntary pass");
        }
    }
}

async fn game_over(rx: &mut SocketReceiver) -> Result<(), MatchError> {
    while !matches!(next_event(rx).await?, GeneralsIoEvent::GameOver(_)) {}
    Ok(())
}

/// Returns what the simulator's bots read, or `None` before the first update.
fn view(game: &GameState, last_attack_index: i64) -> Option<View> {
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
        attack_index: observation.attack_index.unwrap_or(last_attack_index),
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
            let ack = state
                .observation()
                .and_then(|o| o.attack_index)
                .unwrap_or(0);
            assert_eq!(view(&state, ack), Some(game.view(0, is_over)));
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

    fn update_opt(turn: usize, attack_index: Option<usize>) -> Value {
        json!(["game_update", {
            "turn": turn, "scores": [], "attackIndex": attack_index, "generals": [0, -1],
            "map_diff": [0, 10, 2, 2, 9, 0, 0, 0, 0, -1, -1, -1],
            "cities_diff": [0, 0], "pings": null, "chessClock": null,
        }])
    }

    #[tokio::test]
    async fn preserves_attack_index_across_null_updates_drains_stale_and_classifies_outcomes() {
        struct ScriptedBot {
            entered: Option<tokio::sync::oneshot::Sender<()>>,
            release: std::sync::mpsc::Receiver<()>,
            watched: tokio::sync::mpsc::UnboundedSender<u32>,
        }
        impl Bot for ScriptedBot {
            fn decide(&mut self, view: &View) -> Option<Attack> {
                if view.turn == 61 {
                    return None; // Voluntary pass
                }
                if view.turn == 62 {
                    if let Some(tx) = self.entered.take() {
                        let _ = tx.send(());
                    }
                    let _ = self.release.recv();
                }
                mover(view)
            }

            fn watch(&mut self, view: &View, _played: Option<Attack>) {
                let _ = self.watched.send(view.turn);
            }
        }

        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let (watched_tx, mut watched_rx) = tokio::sync::mpsc::unbounded_channel::<u32>();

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
        let bot = ScriptedBot {
            entered: Some(entered_tx),
            release: release_rx,
            watched: watched_tx,
        };
        let script = async {
            // Turn 60: normal attack 1.
            server.send(&update_opt(60, Some(0)));
            assert_eq!(server.expect("attack").await[3], 1);
            // Turn 61: acked (1) -> bot voluntarily passes (no attack sent).
            server.send(&update_opt(61, Some(1)));
            tokio::time::sleep(Duration::from_millis(20)).await;
            // Turn 62: partial update with attackIndex=null must NOT trigger a pending skip!
            server.send(&update_opt(62, None));
            // Wait deterministically until decide(62) is active, then enqueue 63 (stale) + 64 (fresh).
            entered_rx.await.unwrap();
            server.send(&update_opt(63, Some(2)));
            server.send(&update_opt(64, Some(2)));
            tokio::time::sleep(Duration::from_millis(20)).await;
            release_tx.send(()).unwrap();
            assert_eq!(server.expect("attack").await[3], 2);
            // Bot drains turn 63 as stale and decides on turn 64 -> attack 3!
            assert_eq!(server.expect("attack").await[3], 3);
            // Keep attack 3 unconfirmed for 4 turns (each watched deterministically), then 5th resyncs!
            for turn in 65..=68 {
                server.send(&update_opt(turn, Some(2)));
                assert_eq!(watched_rx.recv().await, Some(u32::try_from(turn).unwrap()));
            }
            server.send(&update_opt(69, Some(2)));
            assert_eq!(server.expect("attack").await[3], 4);
            server.send(&json!(["game_won"]));
            server.send(&json!(["game_over"]));
        };
        let (result, ()) = tokio::join!(play_whole_match(context, Box::new(bot)), script);
        let ending = result.unwrap().unwrap();
        assert!(ending.won);
        assert_eq!(ending.stats.submitted_attacks, 4);
        assert_eq!(ending.stats.voluntary_passes, 1);
        assert_eq!(ending.stats.stale_updates_dropped, 1);
        assert_eq!(ending.stats.pending_skips, 4);
        assert_eq!(ending.stats.rejected_or_unconfirmed, 1);
        tx.leave_game().await.unwrap();
        server.expect("leave_game").await;
    }

    #[tokio::test]
    async fn recovers_to_one_tick_cadence_under_realistic_rtt_after_latency_spike() {
        struct TimedBot;
        impl Bot for TimedBot {
            fn decide(&mut self, view: &View) -> Option<Attack> {
                // Fast (< budget) on every turn except turn 63 which spikes over a tick.
                let ms = if view.turn == 63 { 120 } else { 20 };
                std::thread::sleep(Duration::from_millis(ms));
                mover(view)
            }
        }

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
            // 100 ms tick period (5x faster wall-clock equivalent of 500 ms prod clock):
            // turns 60..=62 finish well before next tick -> 0 skips;
            // turn 63 spikes to 120 ms -> arrives after turn 64 tick -> 1 pending skip on 64;
            // turns 65..=68 immediately recover to 0 skips (no 2-tick lockstep!).
            let mut ack = 0_usize;
            for turn in 60..=68 {
                server.send(&update(turn, ack));
                if turn == 63 {
                    // Tick 64 fires before turn 63's slow attack arrives.
                    tokio::time::sleep(Duration::from_millis(90)).await;
                    continue;
                }
                if turn == 64 {
                    // Turn 63's late attack arrives right after tick 64 fired.
                    let idx = usize::try_from(server.expect("attack").await[3].as_u64().unwrap())
                        .unwrap();
                    ack = idx;
                    tokio::time::sleep(Duration::from_millis(30)).await;
                    continue;
                }
                let idx =
                    usize::try_from(server.expect("attack").await[3].as_u64().unwrap()).unwrap();
                ack = idx;
            }
            server.send(&json!(["game_won"]));
            server.send(&json!(["game_over"]));
        };
        let (result, ()) = tokio::join!(play_whole_match(context, Box::new(TimedBot)), script);
        let ending = result.unwrap().unwrap();
        assert_eq!(ending.stats.pending_skips, 1);
        assert_eq!(ending.stats.submitted_attacks, 8);
        tx.leave_game().await.unwrap();
        server.expect("leave_game").await;
    }
}
