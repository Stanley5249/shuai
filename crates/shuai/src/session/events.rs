use miette::{Diagnostic, IntoDiagnostic, Result};
use shuai_client::prelude::*;
use sioc::error::{CloseReason, TryRecvError};
use sioc::prelude::*;
use thiserror::Error;

/// The end of the connection, observed while waiting for an event.
#[derive(Debug, Error, Diagnostic)]
#[error("connection closed")]
#[diagnostic(code(shuai::session::connection_closed))]
pub struct SessionConnectionError(#[source] pub CloseReason);

/// Returns the next known event, applying the shared message policy.
///
/// Cancel safe: the only suspend point is the channel receive.
///
/// # Errors
/// Returns an error when the connection or the match state can no longer be trusted.
pub async fn next_event(rx: &mut SocketReceiver) -> Result<GeneralsIoEvent> {
    loop {
        if let Some(event) = handle_message(next_message(rx).await)? {
            tracing::trace!(event.name = event.name(), "received event");
            return Ok(event);
        }
    }
}

/// Returns the next already-buffered known event without waiting, applying the shared policy.
///
/// # Errors
/// Returns an error when the connection closed or a critical event was malformed.
///
/// # Panics
/// Panics if `sioc` ends the receiver without recording a close reason.
pub fn try_next_event(rx: &mut SocketReceiver) -> Result<Option<GeneralsIoEvent>> {
    loop {
        match rx.try_recv() {
            Ok(packet) => {
                if let Some(event) = handle_message(packet.into())? {
                    tracing::trace!(event.name = event.name(), "received buffered event");
                    return Ok(Some(event));
                }
            }
            Err(TryRecvError::Empty) => return Ok(None),
            Err(TryRecvError::Disconnected) => {
                let reason = rx
                    .close_reason()
                    .expect("sioc sets the reason before it ends the receiver");
                return Err(SessionConnectionError(reason.clone()).into());
            }
        }
    }
}

/// Discards every event already received, applying the shared message policy.
pub(super) fn discard_received_events(rx: &mut SocketReceiver) -> Result<()> {
    loop {
        match rx.try_recv() {
            Ok(message) => log_discarded(handle_message(message.into())?),
            Err(TryRecvError::Empty) => return Ok(()),
            Err(TryRecvError::Disconnected) => {
                let reason = rx
                    .close_reason()
                    .expect("sioc sets the reason before it ends the receiver");
                return Err(SessionConnectionError(reason.clone()).into());
            }
        }
    }
}

/// Records an event that arrived from a match Session has already left.
pub(super) fn log_discarded(event: Option<GeneralsIoEvent>) {
    match event {
        Some(GeneralsIoEvent::GameStart(_)) => {
            tracing::warn!("discarded a game start from the match that was left");
        }
        Some(event) => tracing::debug!(event.name = event.name(), "discarded event"),
        None => {}
    }
}

/// Decides what one message means for every phase.
///
/// Unknown events and malformed events without critical meaning are logged and
/// skipped. So are advisory events such as `moderation_warning` and `warn_popup`,
/// because none changes the connection or the match. Disconnects, server error events,
/// and malformed critical events are errors.
fn handle_message(message: GeneralsIoMessage) -> Result<Option<GeneralsIoEvent>> {
    match message {
        GeneralsIoMessage::Connected => {
            tracing::debug!("namespace connected");
            Ok(None)
        }
        GeneralsIoMessage::Event(
            event @ (GeneralsIoEvent::ModerationWarning(_)
            | GeneralsIoEvent::DisableStayParty(_)
            | GeneralsIoEvent::AfkWarning(_)),
        ) => {
            tracing::warn!(event.name = event.name(), "received advisory event");
            Ok(None)
        }
        GeneralsIoMessage::Event(GeneralsIoEvent::WarnPopup(Event { payload, .. })) => {
            tracing::warn!(message = payload.warn_message, "received server warning");
            Ok(None)
        }
        GeneralsIoMessage::Event(event) => event.into_result().map(Some).into_diagnostic(),
        GeneralsIoMessage::UnknownEvent { name, payload } => {
            tracing::warn!(event.name = %name, %payload, "received unknown event");
            Ok(None)
        }
        GeneralsIoMessage::MalformedEvent(error) if is_critical_event(&error.name) => {
            Err(error).into_diagnostic()
        }
        GeneralsIoMessage::MalformedEvent(error) => {
            tracing::warn!(event.name = %error.name, error = %error.source, "skipped malformed event");
            Ok(None)
        }
        GeneralsIoMessage::Closed(reason) => Err(SessionConnectionError(reason).into()),
    }
}

/// Reports whether skipping a malformed event would leave match state untrustworthy, or
/// hide a server rejection, whatever its payload said.
fn is_critical_event(name: &str) -> bool {
    [
        GameStart::NAME,
        GameUpdate::NAME,
        GameOver::NAME,
        GameLost::NAME,
        GameWon::NAME,
        ErrorSetUsername::NAME,
        ErrorUserId::NAME,
        ErrorQueueFull::NAME,
        ErrorBanned::NAME,
        ErrorKicked::NAME,
        GioError::NAME,
        ErrorJoinQueue::NAME,
        PartyJoinError::NAME,
    ]
    .contains(&name)
}

#[cfg(test)]
mod tests {
    use sioc::error::TerminalError;

    use super::*;

    fn admit(payload: &str) -> Result<Option<GeneralsIoEvent>> {
        handle_message(DynEvent::new(payload.to_owned(), None).into())
    }

    #[test]
    fn known_event_is_delivered() {
        assert!(matches!(
            admit(r#"["game_over"]"#),
            Ok(Some(GeneralsIoEvent::GameOver(_)))
        ));
    }

    #[test]
    fn unknown_advisory_and_unrelated_malformed_events_are_skipped() {
        for payload in [
            r#"["brand_new_event",1]"#,
            r#"["queue_update",7]"#,
            r#"["moderation_warning"]"#,
            r#"["disable_stay_party"]"#,
        ] {
            assert!(matches!(admit(payload), Ok(None)), "{payload}");
        }
    }

    #[test]
    fn malformed_match_events_and_server_errors_are_errors() {
        for payload in [
            r#"["game_start",{"playerIndex":"x"}]"#,
            r#"["game_update",{"turn":"x"}]"#,
            r#"["error_user_id"]"#,
            r#"["error_banned","banned"]"#,
            r#"["error_banned",{}]"#,
            r#"["party_join_error",{}]"#,
        ] {
            assert!(admit(payload).is_err(), "{payload}");
        }
    }

    #[test]
    fn connection_outcomes_keep_their_reason() {
        assert!(matches!(
            handle_message(GeneralsIoMessage::Connected),
            Ok(None)
        ));
        let closed = handle_message(GeneralsIoMessage::Closed(CloseReason::Connection(
            TerminalError::HeartbeatTimeout,
        )))
        .unwrap_err();
        assert!(matches!(
            closed.downcast_ref(),
            Some(SessionConnectionError(CloseReason::Connection(
                TerminalError::HeartbeatTimeout
            )))
        ));
    }
}
