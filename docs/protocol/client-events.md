# Client events

See [source locations and status codes](evidence.md) for JS1. Rust paths in this section are under `crates/shuai-client/src/client/`. The type column lists Rust positional fields, not JSON object wrappers. Every row has a sender method in `socket.rs`; callback-bearing events retain their acknowledgement association. Individual producer domains are qualified in the [source traces](evidence.md#nested-shapes-and-source-traces).

| Event | Rust type and slots | Ack | JS1 call starts | Status |
| --- | --- | --- | --- | --- |
| `accept_friend_request` | `AcceptFriendRequest` (`username`) | `AcceptFriendRequestAck` | 101957 | C/I |
| `attack` | `Attack` (`from_index`, `to_index`, `is_50_percent`, `attack_index`) | - | 95218 | C/I |
| `block_social` | `BlockSocial` (`username`) | `GenericSuccessAck` | 102556 | C/I |
| `cancel` | `Cancel` (no interpreted slots) | - | 95820 | B |
| `cancel_friend_request` | `CancelFriendRequest` (`username`) | `GenericSuccessAck` | 102297 | C/I |
| `chat_message` | `EmitChatMessage` (`chat_room`, `text`, `prefix`) | - | 83549, 96541 | C/I |
| `check_moderation` | `CheckModeration` (`user_id`) | `CheckModerationAck` | 82524 | C/I |
| `clear_moves` | `ClearMoves` (no interpreted slots) | - | 97351 | B |
| `clear_notif` | `ClearNotif` (`user_id`, `notif_id`) | - | 99384 | C/I |
| `decline_friend_request` | `DeclineFriendRequest` (`username`) | `GenericSuccessAck` | 102150 | C/I |
| `game_over_state` | `GameOverState` (no interpreted slots) | - | 97038 | B |
| `get_2v2_teammates` | `Get2v2Teammates` (`user_id`, `all_time`) | - | 96923 | C/I |
| `get_notifs` | `GetNotifs` (`user_id`) | `GetNotifsAck` | 81893 | C/I |
| `get_season` | `GetSeason` (no interpreted slots) | `GetSeasonAck` | 98943 | B |
| `get_username` | `GetUsername` (`user_id`) | `GetUsernameAck` | 81422 | C/I |
| `invite_to_party` | `InviteToParty` (`username`) | `GenericSuccessAck` | 98616 | C/I |
| `is_supporter` | `IsSupporter` (`user_id`) | `IsSupporterAck` | 81610 | C/I |
| `join_1v1` | `Join1v1` (`user_id`, `force_flag`, `color`, `reserved`, `allow_bots`) | - | 92985 | C/I |
| `join_big_team` | `JoinBigTeam` (`team_id`, `user_id`, `force_flag`, `color`, `reserved`) | - | 97948 | C/I |
| `join_main_menu_chat` | `JoinMainMenuChat` (`user_id`) | - | 81250, 98143 | C/I |
| `join_party` | `JoinParty` (`party_id`, `user_id`) | - | 81864, 98455 | C/I |
| `join_private` | `JoinPrivate` (`room_id`, `user_id`, `force_flag`, `reserved`) | - | 93119 | C/I |
| `join_team` | `JoinTeam` (`team_id`, `user_id`, `force_flag`, `color`, `reserved`) | - | 93050, 97883 | C/I |
| `kick_from_custom` | `KickFromCustom` (`room_id`, `lobby_index`) | `CustomActionAck` | 94946 | C/I |
| `kick_from_party` | `KickFromParty` (`username`) | `GenericSuccessAck` | 98556 | C/I |
| `leaderboard` | `Leaderboard` (`leaderboard_id`, `user_id`) | `LeaderboardAck` | 96737 | C/I |
| `leave_game` | `LeaveGame` (no interpreted slots) | - | 93557 | B |
| `leave_main_menu_chat` | `LeaveMainMenuChat` (no interpreted slots) | - | 98328 | B |
| `leave_party` | `LeaveParty` (no interpreted slots) | - | 98504 | B |
| `leave_team` | `LeaveTeam` (`team_id`) | - | 98079 | C/I |
| `link_email` | `LinkEmail` (`user_id`, `email`, `token`) | - | 98831 | C/I |
| `listen_public_customs` | `ListenPublicCustoms` (no interpreted slots) | - | 99171 | B |
| `load_social_data` | `LoadSocialData` (`user_id`) | `LoadSocialDataAck` | 81991, 101114 | C/I |
| `main_menu_activity` | `MainMenuActivity` (no interpreted slots) | - | 98402 | B |
| `make_custom_private` | `MakeCustomPrivate` (`room_id`) | `CustomActionAck` | 94726 | C/I |
| `make_custom_public` | `MakeCustomPublic` (`room_id`) | `CustomActionAck` | 94659 | C/I |
| `moderate_redact_player_chat` | `ModerateRedactPlayerChat` (`chat_room`, `username`) | - | 96212 | C/I |
| `moderate_remove_chat_message` | `ModerateRemoveChatMessage` (`chat_room`, `message`) | - | 96056 | C/I |
| `ping_server` | `PingServer` (no interpreted slots) | - | 80283, 80313, 93341 | B |
| `ping_tile` | `PingTile` (`tile_index`) | - | 95613 | C/I |
| `ping_worker` | `PingWorker` (no interpreted slots) | - | 93254 | B |
| `play` | `Play` (`user_id`, `force_flag`, `color`, `reserved`) | - | 92793 | C/I |
| `play_big_team` | `PlayBigTeam` (`user_id`, `force_flag`, `color`, `reserved`) | - | 92852 | C/I |
| `queue_count` | `QueueCount` (no interpreted slots) | `QueueCountAck` | 99490 | B |
| `recover_account` | `RecoverAccount` (`email`, `token`) | - | 98889 | C/I |
| `rematch` | `Rematch` (`wants_rematch`) | - | 95946 | C/I |
| `remove_friend` | `RemoveFriend` (`username`) | `GenericSuccessAck` | 102437 | C/I |
| `request_party_invite` | `RequestPartyInvite` (`username`) | `GenericSuccessAck` | 98681 | C/I |
| `respond_party_invite_request` | `RespondPartyInviteRequest` (`username`, `accepted`) | `RespondPartyInviteRequestAck` | 98760 | C/I |
| `send_friend_request` | `SendFriendRequest` (`user_id`, `username`) | `SendFriendRequestAck` | 101708 | C/I |
| `set_color` | `SetColor` (`room_id`, `color`) | `CustomActionAck` | 95076 | C/I |
| `set_custom_host` | `SetCustomHost` (`room_id`, `lobby_index`) | `CustomActionAck` | 94881 | C/I |
| `set_custom_options` | `SetCustomOptions` (`room_id`, `options`) | `CustomActionAck` | 93187 | C/I |
| `set_custom_team` | `SetCustomTeam` (`room_id`, `team`) | - | 94576 | C/I |
| `set_force_start` | `SetForceStart` (`room_id`, `enabled`) | - | 95865 | C/I |
| `set_username` | `SetUsername` (`user_id`, `username`, `force_flag`, `reserved`) | - | 94348 | C/I |
| `stars_and_rank` | `StarsAndRank` (`user_id`) | - | 81035 | C/I |
| `start_holding_clear_moves` | `StartHoldingClearMoves` (no interpreted slots) | - | 97443 | B |
| `stay_party` | `StayParty` (`wants_stay`) | - | 95993 | C/I |
| `stop_holding_clear_moves` | `StopHoldingClearMoves` (no interpreted slots) | - | 97545 | B |
| `stop_listen_public_customs` | `StopListenPublicCustoms` (no interpreted slots) | - | 99277 | B |
| `surrender` | `Surrender` (no interpreted slots) | - | 97111 | B |
| `unblock_social` | `UnblockSocial` (`username`) | `GenericSuccessAck` | 102684 | C/I |
| `undo_move` | `UndoMove` (no interpreted slots) | - | 97229 | B |
| `unkick_from_custom` | `UnkickFromCustom` (`room_id`, `username`) | `CustomActionAck` | 95014 | C/I |
| `update_custom_chat_recording` | `UpdateCustomChatRecording` (`room_id`, `reserved`, `disabled`) | - | 94804 | C/I |
