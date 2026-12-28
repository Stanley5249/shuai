//! Server-to-client event router.

use crate::prelude::*;
use bytestring::ByteString;
use sioc::error::{CloseReason, EventError};
use sioc::prelude::*;
use thiserror::Error;

/// Generates the router and the name table that separates unknown events from
/// malformed known events, from a single variant list.
macro_rules! define_event_router {
    ($($variant:ident($payload:ty),)*) => {
        /// Dispatches a server-to-client event by name.
        #[derive(Debug, EventRouter)]
        pub enum GeneralsIoEvent {
            $($variant(Event<$payload>),)*
        }

        const KNOWN_EVENT_NAMES: &[&str] = &[$(<$payload as EventType>::NAME,)*];
    };
}

define_event_router! {
    // Game state
    PreGameStart(PreGameStart),
    GameStart(GameStart),
    GameUpdate(GameUpdate),
    GameOver(GameOver),
    GameLost(GameLost),
    GameWon(GameWon),

    // Game mechanics
    DisableRematch(DisableRematch),
    RematchUpdate(RematchUpdate),
    AfkWarning(AfkWarning),
    WarnPopup(WarnPopup),
    PingTile(PingTileOn),

    // Queue and matchmaking
    QueueUpdate(QueueUpdate),
    TeamUpdate(TeamUpdate),
    BigTeamUpdate(BigTeamUpdate),
    TeamJoinedQueue(TeamJoinedQueue),
    RemovedFromQueue(RemovedFromQueue),
    QueueLeft(QueueLeft),
    QueueWaiting(QueueWaiting),
    QueueWaitingOver(QueueWaitingOver),
    PartyJoinedQueue(PartyJoinedQueue),

    // Chat
    RecvChatMessage(RecvChatMessage),
    ChatRedaction(ChatRedaction),
    ChatColorChange(ChatColorChange),
    QueueChatHistory(QueueChatHistory),
    PartyChatHistory(PartyChatHistory),
    MainMenuChatUserLeft(MainMenuChatUserLeft),

    // Connectivity
    PongServer(PongServer),
    PongWorker(PongWorker),

    // Party
    JoinedParty(JoinedParty),
    LeftParty(LeftParty),
    PartyUpdate(PartyUpdate),
    PartyUserLeft(PartyUserLeft),
    PartyInvite(PartyInvite),
    PartyInviteRequest(PartyInviteRequest),
    StayPartyUpdate(StayPartyUpdate),

    // Friends
    FriendOnline(FriendOnline),
    FriendOffline(FriendOffline),
    FriendAdded(FriendAdded),
    FriendRemoved(FriendRemoved),
    FriendRequestReceived(FriendRequestReceived),
    FriendPresence(FriendPresence),

    // Stats and leaderboards
    Stars(Stars),
    Rank(Rank),
    Teammates2v2(Teammates2v2),

    // Public customs
    PublicCustomsUpdate(PublicCustomsUpdate),

    // Server status and notifications
    Notify(Notify),
    ServerRestart(ServerRestart),
    ServerDown(ServerDown),

    // Errors
    ErrorSetUsername(ErrorSetUsername),
    ErrorUserId(ErrorUserId),
    ErrorQueueFull(ErrorQueueFull),
    ErrorBanned(ErrorBanned),
    ErrorKicked(ErrorKicked),
    GioError(GioError),
    ErrorJoinQueue(ErrorJoinQueue),
    ModerationWarning(ModerationWarning),
    PartyJoinError(PartyJoinError),
    DisableStayParty(DisableStayParty),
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
            Err(source) => match wire_event_name(&payload) {
                Some(name) if !KNOWN_EVENT_NAMES.contains(&name.as_str()) => {
                    Self::UnknownEvent { name, payload }
                }
                name => Self::MalformedEvent(MalformedEvent {
                    name: name.unwrap_or_default(),
                    source,
                }),
            },
        }
    }
}

fn wire_event_name(payload: &str) -> Option<String> {
    struct FirstString;

    impl<'de> serde::de::Visitor<'de> for FirstString {
        type Value = Option<String>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a JSON array starting with an event name string")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let first: Option<String> = seq.next_element().ok().flatten();
            // Drain remaining elements without building a Value DOM tree.
            while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
            Ok(first)
        }
    }

    let mut de = serde_json::Deserializer::from_str(payload);
    serde::Deserializer::deserialize_seq(&mut de, FirstString)
        .ok()
        .flatten()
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
