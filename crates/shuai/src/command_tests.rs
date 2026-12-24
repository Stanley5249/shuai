//! Sends the client's commands to the scripted server.

use std::time::Duration;

use serde_json::{Value, json};
use shuai_client::prelude::*;

use crate::test_support::FakeServer;

/// Calls each method, and requires that its command is the next one to arrive.
macro_rules! assert_sent {
    ($tx:ident, $server:ident, $($method:ident($($argument:expr),*) => $command:tt)*) => {
        $(
            let _ = $tx.$method($($argument.into()),*).await;
            let command: Value = $server.next_within(LONG).await.into();
            assert_eq!(command, json!($command), stringify!($method));
        )*
    };
}

const LONG: Duration = Duration::from_secs(10);

/// The shape of each command has its own tests, so this is about the methods: each one has
/// to send its command, with every argument in its place.
#[tokio::test]
async fn every_method_sends_its_command() {
    let mut server = FakeServer::start_without_username_ack().await;
    let (_client, tx, _rx) = server.connect();
    // The server never answers, so a request only has to give up soon.
    let tx = tx.with_ack_timeout(Duration::from_millis(1));
    let force = json!(ForceFlag);
    let options: CustomGameOptions = serde_json::from_value(json!({"width": 9})).unwrap();
    let message = ModeratedChatMessage {
        username: None,
        text: "t".to_owned(),
        prefix: "p".to_owned(),
        timestamp: None,
    };
    let team = Some("t".to_owned());
    assert_sent! { tx, server,
        get_username("u") => ["get_username", "u"]
        set_username("u", "n") => ["set_username", "u", "n", force, null]
        is_supporter("u") => ["is_supporter", "u"]
        check_moderation("u") => ["check_moderation", "u"]
        link_email("u", "e", "t") => ["link_email", "u", "e", "t"]
        recover_account("e", "t") => ["recover_account", "e", "t"]
        play("u", 3) => ["play", "u", force, 3, null]
        join_1v1("u", 3, true) => ["join_1v1", "u", force, 3, null, true]
        join_team(team.clone(), "u", 3) => ["join_team", "t", "u", force, 3, null]
        leave_team(team.clone()) => ["leave_team", "t"]
        play_big_team("u", 3) => ["play_big_team", "u", force, 3, null]
        join_big_team(team.clone(), "u", 3) => ["join_big_team", "t", "u", force, 3, null]
        join_private("r", "u") => ["join_private", "r", "u", force, null]
        cancel() => ["cancel"]
        set_force_start("r", true) => ["set_force_start", "r", true]
        queue_count() => ["queue_count"]
        leave_game() => ["leave_game"]
        attack(1, 2, true, 3) => ["attack", 1, 2, true, 3]
        ping_tile(1) => ["ping_tile", 1]
        surrender() => ["surrender"]
        undo_move() => ["undo_move"]
        clear_moves() => ["clear_moves"]
        rematch(true) => ["rematch", true]
        stay_party(true) => ["stay_party", true]
        game_over_state() => ["game_over_state"]
        chat_message("c", "t", "p".to_owned()) => ["chat_message", "c", "t", "p"]
        join_main_menu_chat("u") => ["join_main_menu_chat", "u"]
        leave_main_menu_chat() => ["leave_main_menu_chat"]
        set_custom_options("r", options) => ["set_custom_options", "r", {"width": 9}]
        make_custom_public("r") => ["make_custom_public", "r"]
        make_custom_private("r") => ["make_custom_private", "r"]
        update_custom_chat_recording("r", true)
            => ["update_custom_chat_recording", "r", null, true]
        set_custom_host("r", 1) => ["set_custom_host", "r", 1]
        kick_from_custom("r", 1) => ["kick_from_custom", "r", 1]
        unkick_from_custom("r", "n") => ["unkick_from_custom", "r", "n"]
        set_custom_team("r", 1) => ["set_custom_team", "r", 1]
        set_color("r", 1) => ["set_color", "r", 1]
        listen_public_customs() => ["listen_public_customs"]
        stop_listen_public_customs() => ["stop_listen_public_customs"]
        join_party(team, "u") => ["join_party", "t", "u"]
        leave_party() => ["leave_party"]
        invite_to_party("n") => ["invite_to_party", "n"]
        request_party_invite("n") => ["request_party_invite", "n"]
        respond_party_invite_request("n", true)
            => ["respond_party_invite_request", "n", true]
        load_social_data("u") => ["load_social_data", "u"]
        send_friend_request("u", "n") => ["send_friend_request", "u", "n"]
        accept_friend_request("n") => ["accept_friend_request", "n"]
        decline_friend_request("n") => ["decline_friend_request", "n"]
        cancel_friend_request("n") => ["cancel_friend_request", "n"]
        remove_friend("n") => ["remove_friend", "n"]
        get_2v2_teammates("u", true) => ["get_2v2_teammates", "u", true]
        leaderboard("l", "u") => ["leaderboard", "l", "u"]
        get_notifs("u") => ["get_notifs", "u"]
        clear_notif("u", "i") => ["clear_notif", "u", "i"]
        get_season() => ["get_season"]
        stars_and_rank("u") => ["stars_and_rank", "u"]
        main_menu_activity() => ["main_menu_activity"]
        ping_server() => ["ping_server"]
        ping_worker() => ["ping_worker"]
        kick_from_party("n") => ["kick_from_party", "n"]
        block_social("n") => ["block_social", "n"]
        unblock_social("n") => ["unblock_social", "n"]
        start_holding_clear_moves() => ["start_holding_clear_moves"]
        stop_holding_clear_moves() => ["stop_holding_clear_moves"]
        moderate_remove_chat_message("c", message)
            => ["moderate_remove_chat_message", "c", {"text": "t", "prefix": "p"}]
        moderate_redact_player_chat("c", "n") => ["moderate_redact_player_chat", "c", "n"]
    }
}
