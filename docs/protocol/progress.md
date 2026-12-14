# Protocol audit progress

The [event inventories](README.md) cover the browser bundle for 31.4.4. The [attack queue investigation](attack-queue.md) also uses later evidence. Its narrower findings do not extend the full inventory to that release.

## Next audit

1. Compare the current asset hash and browser version with the [audited build](evidence.md#release-identity).
2. Trace changed names and argument slots first. Check unchanged names for changes in nested objects and callback results.
3. Update the event tables, source traces, Rust types and fixtures together. Record which uncertainties remain.

## Remaining uncertainty

Rejected findings include treating a named positional field as a JSON wrapper, claiming unit payloads reject extra arguments, removing leaderboard.ladder without tracing its reducer, and replacing conventional primitive inferences solely because JavaScript permits coercion. The chat reducer's disconnected flag is browser-local display state, set by ACTION_MARK_USER_DISCONNECTED after main_menu_chat_user_left. Its assignment provides no wire-producer evidence, so ChatMessageData stays a network message model rather than a browser-state model.

- Primitive domains and integer ranges inferred from browser controls/propTypes remain I rather than universal server constraints.
- Explicit null versus omission is established only where a producer constructs it. Reader fallbacks describe browser tolerance, not actual network packets.
- GetSeasonAck, notification values, opaque action acknowledgements, modifier_options, alternate ratings, presence extensions and moderator leaderboard markers stay narrowly dynamic.
- Party/social acknowledgement error variants, ignored callback results, some optional message slots, server-only events and alternate builds remain U.
- Local-game examples establish concrete implementations without standing in for production server observations. No passive runtime capture was used.
- Clock finiteness and valid running-player IDs are Rust state requirements. Local-simulation clamping describes its producer; signed finite clock values remain representable while universal server ranges remain U.
- Synthetic fixtures test the Rust representation and sioc behavior. They are separate from source evidence and packet captures.
