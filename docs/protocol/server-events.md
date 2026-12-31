# Server events

See [source locations and status codes](evidence.md) for JS1. Rust types are in `crates/shuai-client/src/server/event.rs` and routed through `server/router.rs`. "Object" means the event has one object argument, and the Rust fields are its keys. A `data` field is an object argument beside others, or a whole map. "No interpreted slots" means the client ignores arguments; sioc still accepts additional slots. It is not a claim that every server packet has zero arguments.

| Event | Rust type and slots | Ack | JS1 call starts | Status |
| --- | --- | --- | --- | --- |
| `2v2_teammates` | `Teammates2v2` (`teammates`, `is_all_time`) | - | 90771 | C/I |
| `afk_warning` | `AfkWarning` (no interpreted slots) | - | 90141 | C/I |
| `big_team_update` | `BigTeamUpdate` (`num_players`) | - | 85821 | C/I |
| `chat_color_change` | `ChatColorChange` (`chat_room`, `changes`) | - | 87397 | C/I |
| `chat_message` | `RecvChatMessage` (`chat_room`, `data`) | - | 86295 | C/I |
| `chat_redaction` | `ChatRedaction` (`chat_room`, `data`) | - | 87323 | C/I |
| `disable_rematch` | `DisableRematch` (no interpreted slots) | - | 84809 | C/I |
| `disable_stay_party` | `DisableStayParty` (no interpreted slots) | - | 84885 | C/I |
| `error_banned` | `ErrorBanned` (`message`) | - | 91939 | C/I |
| `error_join_queue` | `ErrorJoinQueue` (`message`) | - | 91646 | C/I |
| `error_kicked` | `ErrorKicked` (`message`) | - | 92347 | C/I |
| `error_queue_full` | `ErrorQueueFull` (no interpreted slots) | - | 91547 | C/I |
| `error_set_username` | `ErrorSetUsername` (`message`) | - | 94387 | C/I |
| `error_user_id` | `ErrorUserId` (no interpreted slots) | - | 91284 | C/I |
| `friend_added` | `FriendAdded` (object) | - | 89222 | C/I |
| `friend_offline` | `FriendOffline` (object) | - | 89143 | C/I |
| `friend_online` | `FriendOnline` (object) | - | 89056 | C/I |
| `friend_presence` | `FriendPresence` (object) | - | 89491 | C/I |
| `friend_removed` | `FriendRemoved` (object) | - | 89316 | C/I |
| `friend_request_received` | `FriendRequestReceived` (object) | - | 89395 | C/I |
| `game_lost` | `GameLost` (object) | - | 90081 | C/I |
| `game_over` | `GameOver` (no interpreted slots) | - | 84756 | C/I |
| `game_start` | `GameStart` (object) | - | 83197 | C/I |
| `game_update` | `GameUpdate` (object) | - | 84623 | C/I |
| `game_won` | `GameWon` (no interpreted slots) | - | 90207 | C/I |
| `gio_error` | `GioError` (`message`) | - | 92580 | C/I |
| `joined_party` | `JoinedParty` (`party_id`, `is_host`) | - | 87954 | C/I |
| `left_party` | `LeftParty` (`party_id`) | - | 88059 | C/I |
| `main_menu_chat_user_left` | `MainMenuChatUserLeft` (`chat_room`, `username`) | - | 87863 | C/I |
| `moderation_warning` | `ModerationWarning` (no interpreted slots) | - | 91744 | C/I |
| `notify` | `Notify` (`title`, `body`) | - | 82964 | C/I |
| `party_chat_history` | `PartyChatHistory` (`party_id`, `messages`) | - | 88377 | C/I |
| `party_invite` | `PartyInvite` (object) | - | 89608 | C/I |
| `party_invite_request` | `PartyInviteRequest` (object) | - | 89866 | C/I |
| `party_join_error` | `PartyJoinError` (`message`) | - | 89753 | C/I |
| `party_joined_queue` | `PartyJoinedQueue` (`queue_id`, `is_waiting`) | - | 88762 | C/I |
| `party_update` | `PartyUpdate` (object) | - | 88181 | C/I |
| `party_user_left` | `PartyUserLeft` (`username`) | - | 88590 | C/I |
| `ping_tile` | `PingTileOn` (`tile_index`, `player_color`) | - | 85123 | C/I |
| `pong_server` | `PongServer` (no interpreted slots) | - | 79931, 85187 | C/I |
| `pong_worker` | `PongWorker` (`worker_ping_ms`) | - | 85349 | C/I |
| `pre_game_start` | `PreGameStart` (no interpreted slots) | - | 82989 | C/I |
| `public_customs_update` | `PublicCustomsUpdate` (`game`, `removed`) | - | 99204 | C/I |
| `queue_chat_history` | `QueueChatHistory` (`chat_room`, `messages`) | - | 87480 | C/I |
| `queue_left` | `QueueLeft` (no interpreted slots) | - | 86063 | C/I |
| `queue_update` | `QueueUpdate` (object) | - | 85588 | C/I |
| `queue_waiting` | `QueueWaiting` (no interpreted slots) | - | 88919 | C/I |
| `queue_waiting_over` | `QueueWaitingOver` (no interpreted slots) | - | 88985 | C/I |
| `rank` | `Rank` (`data`) | - | 91093 | C/I |
| `rematch_update` | `RematchUpdate` (`num_rematch`, `is_rematching`) | - | 84966 | C/I |
| `removed_from_queue` | `RemovedFromQueue` (`team_id`) | - | 85989 | C/I |
| `server_down` | `ServerDown` (`message`, `reboot_timestamp_ms`) | - | 90265 | C/I |
| `server_restart` | `ServerRestart` (no interpreted slots) | - | 92506 | C/I |
| `stars` | `Stars` (`data`) | - | 90899 | C/I |
| `stay_party_update` | `StayPartyUpdate` (`num_stay_party`, `is_staying`, `team_player_count`) | - | 85040 | C/I |
| `team_joined_queue` | `TeamJoinedQueue` (no interpreted slots) | - | 85905 | C/I |
| `team_update` | `TeamUpdate` (`num_players`) | - | 85744 | C/I |
| `warn_popup` | `WarnPopup` (`warn_message`, `ping_block_ms`, `popup_ms`) | - | 92436 | C/I |
