//! The match-scoped event and deadline loop.

use std::future::{Future, pending};
use std::pin::Pin;
use std::time::Duration;

use miette::{IntoDiagnostic, Report, WrapErr, miette};
use shuai_client::prelude::*;
use sioc::prelude::*;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::instrument;

use super::execution::{Deviation, Execution, Progress, Step, Tile, WaitReason};
use super::plan::{check_supported, plan};
use crate::game::{GameState, PlayerId, Terrain};
use crate::session::{MatchContext, MatchError, SurrenderOnce, next_event};

const GAME_OVER_TIMEOUT: Duration = Duration::from_secs(10);
const REACTION_TARGET: Duration = Duration::from_millis(300);

/// The time limits of one Opening match.
#[derive(Debug, Clone, Copy)]
pub struct OpeningConfig {
    /// How long to wait for `game_over` once the match should be ending.
    pub game_over_timeout: Duration,
}

impl Default for OpeningConfig {
    fn default() -> Self {
        Self {
            game_over_timeout: GAME_OVER_TIMEOUT,
        }
    }
}

/// Where one match's opening stands.
enum Stage {
    /// No map has arrived, so there is nothing to plan.
    AwaitingMap,
    /// The plan is being submitted and reconciled.
    Executing(Execution),
    /// No more attacks. Reading until `game_over`, up to the deadline.
    AwaitingGameOver { deadline: Instant },
}

impl Stage {
    fn name(&self) -> &'static str {
        match self {
            Self::AwaitingMap => "awaiting_map",
            Self::Executing(_) => "executing",
            Self::AwaitingGameOver { .. } => "awaiting_game_over",
        }
    }
}

/// The one local send that may be in progress, so backpressure cannot stop event reads.
struct PendingSend<'a> {
    send: Pin<Box<dyn Future<Output = sioc::error::Result<()>> + Send + 'a>>,
    /// When the update behind an attack arrived, and when the attack was decided.
    attack_timing: Option<(Instant, Instant)>,
}

/// Plays one match with the default limits. See [`play_opening_with`].
///
/// # Errors
/// See [`play_opening_with`].
pub async fn play_opening(context: MatchContext<'_>) -> Result<(), MatchError> {
    play_opening_with(OpeningConfig::default(), context).await
}

/// Plans, executes and surrenders the opening of one match.
///
/// Returns `Ok(())` after `game_over`, or when `shutdown` is requested.
///
/// # Errors
/// Returns a classified [`MatchError`] when the opening cannot continue.
#[instrument(skip_all)]
pub async fn play_opening_with(
    config: OpeningConfig,
    context: MatchContext<'_>,
) -> Result<(), MatchError> {
    let MatchContext {
        start,
        rx,
        tx,
        surrender,
        shutdown,
    } = context;
    let mut run = OpeningRun {
        config,
        rx,
        tx,
        surrender,
        shutdown,
        stage: Stage::AwaitingMap,
        reactions: Reactions::default(),
        last_wait: None,
    };
    let result = run.drive(start).await;
    run.log(&result);
    result
}

/// One match's opening. Its state outlives [`OpeningRun::drive`], so that
/// [`OpeningRun::log`] reports the match however that returned.
struct OpeningRun<'a> {
    config: OpeningConfig,
    rx: &'a mut SocketReceiver,
    tx: &'a GeneralsIoSender,
    surrender: &'a SurrenderOnce,
    shutdown: &'a CancellationToken,
    stage: Stage,
    reactions: Reactions,
    /// The reason last logged, so a wait is reported when it begins.
    last_wait: Option<WaitReason>,
}

impl<'a> OpeningRun<'a> {
    async fn drive(&mut self, start: Box<GameStartData>) -> Result<(), MatchError> {
        check_supported(&start).map_err(abandon)?;
        let mut game = GameState::default();
        game.start(start)
            .into_diagnostic()
            .map_err(MatchError::Fatal)?;
        let mut pending_send: Option<PendingSend<'a>> = None;
        // What the next decision reacts to: the latest update, or a plan being accepted.
        let mut decision_trigger = Instant::now();
        let mut eliminated = false;
        loop {
            let game_over_deadline = match &self.stage {
                Stage::AwaitingGameOver { deadline } => Some(*deadline),
                _ => None,
            };
            tokio::select! {
                biased;
                () = self.shutdown.cancelled() => {
                    tracing::info!("stopping the opening for shutdown");
                    return Ok(());
                }
                event = next_event(self.rx) => match event? {
                    GeneralsIoEvent::GameOver(_) => return Ok(()),
                    GeneralsIoEvent::GameUpdate(Event { payload, .. }) => {
                        decision_trigger = Instant::now();
                        game
                            .update(payload.data)
                            .into_diagnostic()
                            .map_err(MatchError::Fatal)?;
                        tracing::trace!(
                            turn = current_turn(&game),
                            attack_index = game.observation().and_then(|o| o.attack_index),
                            "applied update"
                        );
                        if matches!(self.stage, Stage::AwaitingMap) {
                            let execution;
                            (game, execution) = plan_execution(game).await?;
                            self.stage = Stage::Executing(execution);
                            decision_trigger = Instant::now();
                        }
                        self.observe(&game)?;
                    }
                    GeneralsIoEvent::GameLost(Event { payload, .. }) => {
                        tracing::info!(?payload.data, "local player eliminated");
                        eliminated = true;
                        end_opening(&mut self.stage, &mut pending_send, self.config);
                    }
                    GeneralsIoEvent::GameWon(_) => {
                        tracing::info!("local player won");
                        end_opening(&mut self.stage, &mut pending_send, self.config);
                    }
                    GeneralsIoEvent::GameStart(_) => {
                        return Err(MatchError::Fatal(miette!("game_start during an active match")));
                    }
                    _ => {}
                },
                result = send_finished(&mut pending_send) => {
                    result.into_diagnostic().map_err(MatchError::Fatal)?;
                    let finished = pending_send.take().expect("only a pending send finishes");
                    if let Some((received, decided)) = finished.attack_timing {
                        self.reactions.record(decided - received, received.elapsed());
                    }
                }
                () = sleep_until_deadline(game_over_deadline) => {
                    return Err(if eliminated {
                        MatchError::Eliminated(miette!("game_over did not follow game_lost"))
                    } else {
                        MatchError::Fatal(miette!("the match end was not confirmed in time"))
                    });
                }
            }
            if pending_send.is_none() {
                pending_send = self.next_send(&game, decision_trigger)?;
            }
        }
    }

    /// Settles the moves that the latest update shows as run.
    fn observe(&mut self, game: &GameState) -> Result<(), MatchError> {
        let (Stage::Executing(execution), Some(progress)) = (&mut self.stage, progress(game))
        else {
            return Ok(());
        };
        let turn = progress.turn;
        let ticks_late = (execution.observe(&progress))
            .map_err(|deviation| deviated(execution, turn, deviation))?;
        if let Some(ticks_late) = ticks_late {
            tracing::debug!(turn, ticks_late, "move ran");
            self.reactions.most_ticks_late = self.reactions.most_ticks_late.max(ticks_late);
        }
        Ok(())
    }

    /// Asks the plan what the latest update allows, and returns the send it requires.
    fn next_send(
        &mut self,
        game: &GameState,
        decision_trigger: Instant,
    ) -> Result<Option<PendingSend<'a>>, MatchError> {
        let Stage::Executing(execution) = &mut self.stage else {
            return Ok(None);
        };
        let Some(progress) = progress(game) else {
            return Ok(None);
        };
        let turn = progress.turn;
        let step = execution.next_step(&progress);
        match step {
            Step::Wait(reason) => {
                if self.last_wait != Some(reason) {
                    tracing::debug!(turn, ?reason, "plan waiting");
                    self.last_wait = Some(reason);
                }
                Ok(None)
            }
            Step::Attack(attack) => {
                self.last_wait = None;
                tracing::debug!(
                    turn,
                    attack.from,
                    attack.to,
                    attack.attack_index,
                    "submitting attack"
                );
                let from = i32::try_from(attack.from).expect("map tiles fit the wire type");
                let to = i32::try_from(attack.to).expect("map tiles fit the wire type");
                Ok(Some(PendingSend {
                    send: Box::pin(self.tx.attack(from, to, attack.half, attack.attack_index)),
                    attack_timing: Some((decision_trigger, Instant::now())),
                }))
            }
            Step::Complete => {
                tracing::info!(turn, "opening completed, surrendering");
                self.stage = Stage::AwaitingGameOver {
                    deadline: Instant::now() + self.config.game_over_timeout,
                };
                Ok(Some(PendingSend {
                    send: Box::pin(self.surrender.send(self.tx)),
                    attack_timing: None,
                }))
            }
            Step::Deviated(deviation) => Err(deviated(execution, turn, deviation)),
        }
    }

    fn log(&self, result: &Result<(), MatchError>) {
        let outcome = match result {
            Ok(()) if self.shutdown.is_cancelled() => "shutdown",
            Ok(()) => "game_over",
            Err(MatchError::Abandon(_)) => "abandoned",
            Err(MatchError::Eliminated(_)) => "eliminated",
            Err(MatchError::Fatal(_)) => "fatal",
        };
        self.reactions.log(self.stage.name(), outcome);
    }
}

fn current_turn(game: &GameState) -> i64 {
    game.observation().map_or(0, |observation| observation.turn)
}

/// Reads what the plan needs from the latest update.
fn progress(game: &GameState) -> Option<Progress<impl Fn(usize) -> Tile>> {
    let observation = game.observation()?;
    let map = game.map()?;
    let player = PlayerId::try_from(game.metadata()?.player_index).ok()?;
    let armies = map.view().armies;
    let width = armies.width();
    Some(Progress {
        turn: observation.turn,
        attack_index: observation.attack_index,
        tile: move |tile: usize| Tile {
            owned: map.terrain(tile / width, tile % width) == Some(Terrain::Player(player)),
            army: armies[tile],
        },
    })
}

fn deviated(execution: &Execution, turn: i64, deviation: Deviation) -> MatchError {
    MatchError::Abandon(miette!(
        "plan deviated at turn {turn}, on {}: {deviation:?}",
        execution.current_move()
    ))
}

/// Stops further attacks, and starts the deadline for `game_over` unless
/// the opening's own surrender already started it. A blocked attack is dropped without
/// a retry, because it can no longer serve a match with a known result.
fn end_opening(
    stage: &mut Stage,
    pending_send: &mut Option<PendingSend<'_>>,
    config: OpeningConfig,
) {
    if matches!(stage, Stage::AwaitingGameOver { .. }) {
        return;
    }
    *pending_send = None;
    *stage = Stage::AwaitingGameOver {
        deadline: Instant::now() + config.game_over_timeout,
    };
}

async fn send_finished(pending_send: &mut Option<PendingSend<'_>>) -> sioc::error::Result<()> {
    match pending_send {
        Some(pending) => pending.send.as_mut().await,
        None => pending().await,
    }
}

async fn sleep_until_deadline(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => pending().await,
    }
}

/// Plans off the async threads and returns the state it borrowed. Events wait meanwhile.
/// A plan can move on turn 2, but it is nearly always ready before that turn, and
/// [`Execution`] copes with a late start.
async fn plan_execution(game: GameState) -> Result<(GameState, Execution), MatchError> {
    let started = Instant::now();
    let (game, opening) = tokio::task::spawn_blocking(move || {
        let opening = plan(&game);
        (game, opening)
    })
    .await
    .into_diagnostic()
    .wrap_err("the planner failed")
    .map_err(MatchError::Fatal)?;
    let opening = opening.map_err(abandon)?;
    tracing::info!(
        turn = current_turn(&game),
        captures = opening.captures,
        is_optimal = opening.is_optimal,
        elapsed = ?started.elapsed(),
        first_turn = opening.moves[0].turn,
        moves = opening.moves.len(),
        "opening planned"
    );
    Ok((game, Execution::new(&opening.moves)))
}

fn abandon(error: impl std::error::Error + Send + Sync + 'static) -> MatchError {
    MatchError::Abandon(Report::from_err(error))
}

/// Summarizes the attacks of one opening. A decision is when the bot chose and began
/// submitting, after the update or the accepted plan that allowed it. Acceptance is when
/// `sioc` took the packet, which can be later under backpressure. Neither says when the
/// server received or ran the move. `most_ticks_late` compares the ticks that ran the moves
/// with the plan, and includes waits for armies, so it is not a reaction delay.
#[derive(Debug, Default)]
struct Reactions {
    attacks: u32,
    missed_target: u32,
    slowest_decision: Duration,
    slowest_acceptance: Duration,
    most_ticks_late: i64,
}

impl Reactions {
    fn record(&mut self, decision: Duration, acceptance: Duration) {
        self.attacks += 1;
        self.slowest_decision = self.slowest_decision.max(decision);
        self.slowest_acceptance = self.slowest_acceptance.max(acceptance);
        if decision > REACTION_TARGET {
            self.missed_target += 1;
            tracing::warn!(?decision, "local decision missed its target");
        }
    }

    fn log(&self, stage: &str, outcome: &str) {
        tracing::info!(
            stage,
            outcome,
            attacks = self.attacks,
            missed_target = self.missed_target,
            slowest_decision = ?self.slowest_decision,
            slowest_acceptance = ?self.slowest_acceptance,
            most_ticks_late = self.most_ticks_late,
            "opening ended"
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::{Value, json};
    use shuai_sim::opening::OpeningMove;

    use super::*;
    use crate::test_support::{FakeServer, game_start_data};

    /// Longer than `REACTION_TARGET`, so measuring from the wrong event misses the target.
    const GAP: Duration = Duration::from_millis(400);
    const START_TURN: usize = 5;

    fn start_payload() -> Box<GameStartData> {
        Box::new(serde_json::from_value(game_start_data()).unwrap())
    }

    fn update(turn: usize) -> Value {
        // A 2x2 map, with a general on tile 0 that has armies to move.
        json!(["game_update", {
            "turn": turn, "scores": [], "attackIndex": 0, "generals": [0, -1],
            "map_diff": [0, 14, 2, 2, 3, 0, 0, 0, 0, -3, -3, -3, 0, 0, 0, 0],
            "cities_diff": [0, 0], "pings": null, "chessClock": null,
        }])
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_decision_is_timed_from_the_update_that_allows_it() {
        let mut server = FakeServer::start().await;
        let (_client, tx, mut rx) = server.connect();
        assert!(matches!(rx.recv().await, Some(ServerPacket::Connect(_))));
        let mut run = OpeningRun {
            config: OpeningConfig::default(),
            rx: &mut rx,
            tx: &tx,
            surrender: &SurrenderOnce::default(),
            shutdown: &CancellationToken::new(),
            stage: Stage::Executing(Execution::new(&[OpeningMove {
                turn: START_TURN,
                start: 0,
                end: 1,
                half: false,
            }])),
            reactions: Reactions::default(),
            last_wait: None,
        };
        let script = async {
            server.send(&update(START_TURN - 1));
            tokio::time::sleep(GAP).await;
            server.send(&update(START_TURN));
            assert_eq!(server.expect_next_name().await, "attack");
            server.send(&json!(["game_over"]));
        };
        let (result, ()) = tokio::join!(run.drive(start_payload()), script);
        result.unwrap();
        assert_eq!(run.reactions.attacks, 1);
        assert_eq!(run.reactions.missed_target, 0, "{:?}", run.reactions);
    }

    /// A send that never finishes, as under backpressure, holding `token` until dropped.
    fn blocked_send(
        token: &Arc<()>,
        attack_timing: Option<(Instant, Instant)>,
    ) -> PendingSend<'static> {
        let token = Arc::clone(token);
        PendingSend {
            send: Box::pin(async move {
                pending::<()>().await;
                drop(token);
                Ok(())
            }),
            attack_timing,
        }
    }

    #[test]
    fn a_result_event_drops_a_blocked_attack_without_a_retry() {
        let token = Arc::new(());
        let now = Instant::now();
        let mut pending_send = Some(blocked_send(&token, Some((now, now))));
        let mut stage = Stage::Executing(Execution::new(&[]));
        end_opening(&mut stage, &mut pending_send, OpeningConfig::default());
        assert!(pending_send.is_none());
        assert_eq!(
            Arc::strong_count(&token),
            1,
            "the blocked attack should be dropped"
        );
        assert!(matches!(stage, Stage::AwaitingGameOver { .. }));
    }

    #[test]
    fn a_result_event_keeps_a_surrender_that_is_being_sent() {
        let token = Arc::new(());
        let deadline = Instant::now();
        let mut pending_send = Some(blocked_send(&token, None));
        let mut stage = Stage::AwaitingGameOver { deadline };
        end_opening(&mut stage, &mut pending_send, OpeningConfig::default());
        assert!(pending_send.is_some());
        assert!(matches!(
            stage,
            Stage::AwaitingGameOver { deadline: kept } if kept == deadline
        ));
    }
}
