const RANDOM_ROOM_ID_LENGTH: usize = 4;

/// Which queue Session joins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueueMode {
    /// The room of a custom game, rejoined after every match, so its players can play again.
    Custom(String),
    /// The public 1v1 of generals.io, the one mode that offers rematches.
    OneVsOne,
}

/// Returns a room ID that nobody else is likely to use.
#[must_use]
pub fn random_room_id() -> String {
    std::iter::repeat_with(fastrand::alphanumeric)
        .take(RANDOM_ROOM_ID_LENGTH)
        .collect()
}
