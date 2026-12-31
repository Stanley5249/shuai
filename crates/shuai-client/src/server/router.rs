//! Server-to-client event router.

use crate::prelude::*;
use bytestring::ByteString;
use sioc::error::{CloseReason, EventError};
use sioc::prelude::*;
use thiserror::Error;

/// Dispatches a server-to-client event by name.
#[derive(Debug, EventRouter)]
pub enum GeneralsIoEvent {
    // Game state
    PreGameStart(Event<PreGameStart>),
    GameStart(Event<GameStart>),
    GameUpdate(Event<GameUpdate>),
    GameOver(Event<GameOver>),
    GameLost(Event<GameLost>),
    GameWon(Event<GameWon>),

    // Game mechanics
    DisableRematch(Event<DisableRematch>),
    RematchUpdate(Event<RematchUpdate>),
    AfkWarning(Event<AfkWarning>),
    WarnPopup(Event<WarnPopup>),
    PingTile(Event<PingTileOn>),

    // Queue and matchmaking
    QueueUpdate(Event<QueueUpdate>),
    TeamUpdate(Event<TeamUpdate>),
    BigTeamUpdate(Event<BigTeamUpdate>),
    TeamJoinedQueue(Event<TeamJoinedQueue>),
    RemovedFromQueue(Event<RemovedFromQueue>),
    QueueLeft(Event<QueueLeft>),
    QueueWaiting(Event<QueueWaiting>),
    QueueWaitingOver(Event<QueueWaitingOver>),
    PartyJoinedQueue(Event<PartyJoinedQueue>),

    // Chat
    RecvChatMessage(Event<RecvChatMessage>),
    ChatRedaction(Event<ChatRedaction>),
    ChatColorChange(Event<ChatColorChange>),
    QueueChatHistory(Event<QueueChatHistory>),
    PartyChatHistory(Event<PartyChatHistory>),
    MainMenuChatUserLeft(Event<MainMenuChatUserLeft>),

    // Connectivity
    PongServer(Event<PongServer>),
    PongWorker(Event<PongWorker>),

    // Party
    JoinedParty(Event<JoinedParty>),
    LeftParty(Event<LeftParty>),
    PartyUpdate(Event<PartyUpdate>),
    PartyUserLeft(Event<PartyUserLeft>),
    PartyInvite(Event<PartyInvite>),
    PartyInviteRequest(Event<PartyInviteRequest>),
    StayPartyUpdate(Event<StayPartyUpdate>),

    // Friends
    FriendOnline(Event<FriendOnline>),
    FriendOffline(Event<FriendOffline>),
    FriendAdded(Event<FriendAdded>),
    FriendRemoved(Event<FriendRemoved>),
    FriendRequestReceived(Event<FriendRequestReceived>),
    FriendPresence(Event<FriendPresence>),

    // Stats and leaderboards
    Stars(Event<Stars>),
    Rank(Event<Rank>),
    Teammates2v2(Event<Teammates2v2>),

    // Public customs
    PublicCustomsUpdate(Event<PublicCustomsUpdate>),

    // Server status and notifications
    Notify(Event<Notify>),
    ServerRestart(Event<ServerRestart>),
    ServerDown(Event<ServerDown>),

    // Errors
    ErrorSetUsername(Event<ErrorSetUsername>),
    ErrorUserId(Event<ErrorUserId>),
    ErrorQueueFull(Event<ErrorQueueFull>),
    ErrorBanned(Event<ErrorBanned>),
    ErrorKicked(Event<ErrorKicked>),
    GioError(Event<GioError>),
    ErrorJoinQueue(Event<ErrorJoinQueue>),
    ModerationWarning(Event<ModerationWarning>),
    PartyJoinError(Event<PartyJoinError>),
    DisableStayParty(Event<DisableStayParty>),
}

/// A server event that rejects an operation.
#[derive(Debug, Error)]
pub enum ServerError {
    #[error(transparent)]
    SetUsername(#[from] ErrorSetUsername),
    #[error(transparent)]
    UserId(#[from] ErrorUserId),
    #[error(transparent)]
    QueueFull(#[from] ErrorQueueFull),
    #[error(transparent)]
    Banned(#[from] ErrorBanned),
    #[error(transparent)]
    Kicked(#[from] ErrorKicked),
    #[error(transparent)]
    General(#[from] GioError),
    #[error(transparent)]
    JoinQueue(#[from] ErrorJoinQueue),
    #[error(transparent)]
    PartyJoin(#[from] PartyJoinError),
}

impl GeneralsIoEvent {
    /// Passes through events other than server rejections.
    ///
    /// An `error_set_username` without a message is the server's success answer, so it
    /// passes through too.
    ///
    /// # Errors
    ///
    /// Returns the rejection payload as [`ServerError`].
    pub fn into_result(self) -> Result<Self, ServerError> {
        match self {
            Self::ErrorSetUsername(e) if e.payload.message.as_deref().is_none_or(str::is_empty) => {
                Ok(Self::ErrorSetUsername(e))
            }
            Self::ErrorSetUsername(e) => Err(e.payload.into()),
            Self::ErrorUserId(e) => Err(e.payload.into()),
            Self::ErrorQueueFull(e) => Err(e.payload.into()),
            Self::ErrorBanned(e) => Err(e.payload.into()),
            Self::ErrorKicked(e) => Err(e.payload.into()),
            Self::GioError(e) => Err(e.payload.into()),
            Self::ErrorJoinQueue(e) => Err(e.payload.into()),
            Self::PartyJoinError(e) => Err(e.payload.into()),
            other => Ok(other),
        }
    }
}

/// A known event whose payload does not match its Rust schema.
#[derive(Debug, Error)]
#[error("malformed `{name}` event")]
pub struct MalformedEvent {
    /// The wire event name.
    pub name: String,
    /// The decoding failure.
    #[source]
    pub source: EventError,
}

/// One message from the receiver with connection and decoding outcomes kept distinct.
///
/// [`SocketReceiver::listen`] drops connection notifications and reports unknown names
/// as decoding errors, so lifecycle code reads this type instead.
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "a short-lived return value, matched at once, so boxing every event gains nothing"
)]
pub enum GeneralsIoMessage {
    /// The server confirmed the namespace connection.
    Connected,
    /// A known event with a valid payload.
    Event(GeneralsIoEvent),
    /// An event name absent from the audited inventory, kept as raw JSON.
    UnknownEvent {
        /// The wire event name.
        name: String,
        /// The complete JSON event array.
        payload: ByteString,
    },
    /// A known event, or a nameless packet, that failed to decode.
    MalformedEvent(MalformedEvent),
    /// The namespace ended, and why.
    Closed(CloseReason),
}

impl From<DynEvent> for GeneralsIoMessage {
    fn from(event: DynEvent) -> Self {
        let payload = event.payload.clone();
        match GeneralsIoEvent::try_from(event) {
            Ok(event) => Self::Event(event),
            Err(EventError::UnknownEvent(name)) => Self::UnknownEvent { name, payload },
            Err(source) => Self::MalformedEvent(MalformedEvent {
                name: source.event().unwrap_or_default().to_owned(),
                source,
            }),
        }
    }
}

/// Receives the next message from the connection.
///
/// Cancel safe: the only suspend point is the channel receive. The end of the
/// receiver is reported as [`GeneralsIoMessage::Closed`], which is terminal for the
/// connection.
///
/// # Panics
///
/// Panics if sioc ends the receiver without a reason, which would be a bug in sioc.
pub async fn next_message(rx: &mut SocketReceiver) -> GeneralsIoMessage {
    match rx.recv().await {
        Some(packet) => packet.into(),
        None => GeneralsIoMessage::Closed(
            rx.close_reason()
                .expect("sioc sets the reason before it ends the receiver")
                .clone(),
        ),
    }
}

impl From<ServerPacket> for GeneralsIoMessage {
    fn from(packet: ServerPacket) -> Self {
        match packet {
            ServerPacket::Connect(_) => Self::Connected,
            ServerPacket::Event(event) => event.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(payload: &str) -> GeneralsIoMessage {
        DynEvent::new(payload.to_owned(), None).into()
    }

    #[test]
    fn known_event_with_valid_payload_decodes() {
        assert!(matches!(
            decode(r#"["game_over"]"#),
            GeneralsIoMessage::Event(GeneralsIoEvent::GameOver(_))
        ));
    }

    #[test]
    fn unknown_name_keeps_its_raw_payload() {
        let GeneralsIoMessage::UnknownEvent { name, payload } = decode(r#"["brand_new",1]"#) else {
            panic!("expected an unknown event");
        };
        assert_eq!(name, "brand_new");
        assert_eq!(&*payload, r#"["brand_new",1]"#);
    }

    #[test]
    fn known_name_with_bad_payload_is_malformed_not_unknown() {
        let GeneralsIoMessage::MalformedEvent(error) = decode(r#"["game_update",{"turn":"x"}]"#)
        else {
            panic!("expected a malformed event");
        };
        assert_eq!(error.name, "game_update");
    }

    #[test]
    fn advisory_events_are_not_rejections() {
        decoded_event(r#"["moderation_warning"]"#)
            .into_result()
            .unwrap();
        decoded_event(r#"["disable_stay_party"]"#)
            .into_result()
            .unwrap();
    }

    fn decoded_event(payload: &str) -> GeneralsIoEvent {
        let GeneralsIoMessage::Event(event) = decode(payload) else {
            panic!("expected a known event");
        };
        event
    }

    #[test]
    fn empty_set_username_error_is_the_success_answer() {
        decoded_event(r#"["error_set_username",""]"#)
            .into_result()
            .unwrap();
        decoded_event(r#"["error_set_username",null]"#)
            .into_result()
            .unwrap();
    }

    #[test]
    fn set_username_error_with_a_message_is_an_error() {
        let error = decoded_event(r#"["error_set_username","taken"]"#)
            .into_result()
            .unwrap_err();
        assert_eq!(error.to_string(), "set username failed: taken");
        assert!(matches!(error, ServerError::SetUsername(_)));
    }

    #[test]
    fn a_ban_without_a_reason_still_identifies_the_rejection() {
        for payload in [r#"["error_banned",null]"#, r#"["error_banned",""]"#] {
            let error = decoded_event(payload).into_result().unwrap_err();
            assert_eq!(error.to_string(), "temporarily banned");
        }
    }

    #[test]
    fn nameless_packet_is_malformed() {
        assert!(matches!(
            decode("[]"),
            GeneralsIoMessage::MalformedEvent(MalformedEvent { name, .. }) if name.is_empty()
        ));
    }
}
