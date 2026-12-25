# Protocol evidence ledger

## Source and evidence levels

This ledger maps the complete discovered application inventory for one fixed browser build. Rust models browser-visible arguments and consumer assumptions, rather than an exhaustive server schema. Source review includes unchanged definitions. Passing tests and packet-name coverage are separate from unresolved server variants.

- JS1 is the sole script of the homepage HTML. It has no source-map response header or sourceMappingURL marker, and the conventional `.js.map` URL returned HTTP 404. Other map names remain unknown.
- Coordinates below are zero-based UTF-16 offsets in raw JS1. Formatted scratch modules retain original module spans; formatting itself changes offsets.
- `Cargo.lock` owns the resolved sioc versions. The sioc derives consume named fields positionally, require ordinary Option slots, flatten trailing values, and drain unmodeled extra arguments.

Status **B** denotes directly observed browser emission, **C** a traced browser consumer contract, **L** a local-simulation example, **I** an inferred primitive domain or compatibility tolerance, and **U** an unresolved variant. C/I rows have source-backed argument roles, while Rust string/bool/integer domains and missing/null allowances may remain inferred. None is a passive server capture.

## Release identity

The audited browser release is **31.4.4**. All artifacts returned HTTP 200.

| Artifact | Location | Evidence |
| --- | --- | --- |
| JS1 | `https://generals.io/generals-main-prod-v31.4.4-4a0b2a75.js` | SHA-256 `6aaa8124820c313f4d4ee90661ab4c5dc047a8704752d1d6322ca18ef28a2d51`. 2,342,208 UTF-8 bytes; 2,309,885 UTF-16 code units. The filename carries release `v31.4.4` and asset tag `4a0b2a75`. |
| Bundled version | Module 7185 in JS1 | Exports `VERSION:"31.4.4"` at JS1 UTF-16 [1149129,1149145) |
| Homepage HTML | `https://generals.io/` | SHA-256 `94afcebe76059cb873137381f404830df17da9627cfd4aba411161e3b74b0dc6`. Its sole script URL is JS1. |
| Version history | [Version history](https://generals.io/versions) | Lists Version 31.4.4 first. Raw HTML is 142,084 UTF-8 bytes, SHA-256 `d9f7d1164983764d1e9449f9c13086ce1ebc9fa997964e7bd4ac402a6af4e580`. |

The markers identify the browser release and asset tag. Server revision, a separate protocol version, and asset-tag commit provenance remain unresolved.

## Extraction coverage

The verified webpack module table has 433 modules. An Acorn AST walk found 230 emit/on/once/addListener candidates across 13 modules. Module 4080 has 131 selected-socket calls on At plus five candidate-socket calls on r. Selected calls cover 66 client event names and 58 server event names; connect and disconnect are lifecycle registrations. error_set_username uses once.

| Module | Calls | Classification |
| --- | --- | --- |
| 4080 | 136 | Browser socket construction, benchmarking, wrappers, and registrations |
| 3520, 3067 | 40 | Local game and combat simulation |
| 1746, 6396 | 12 | GIF generation and its event emitter |
| 1392 | 5 | Firebase/internal client listener machinery |
| 3823 | 2 | Internal event-emitter registration |
| 8223, 528 | 21 | Engine.IO transports and polling |
| 3776, 5942, 6214, 7285 | 14 | Socket.IO manager, socket, and emitter helpers |

All 194 older lexical candidates match AST method/call-end pairs. The 36 additional AST calls are outside module 4080 and add no application names. Computed event expressions belong to internal helpers/emitters. Three explicit emit.apply forms belong to Socket.IO module 6214. AST ImportExpression count is zero. Searches found no webpackChunk, webpackJsonp, or sourceMappingURL markers. These checks cover the inspected artifact and recognized call forms; server-only packets and resources absent from this HTML/build remain U.

The five receiver-r calls belong to the candidate-socket latency benchmark. Its lifecycle listeners select or reject a candidate connection; its application ping traffic duplicates the selected socket's schema rather than adding events.

| Call             | UTF-16 span   | Disposition                                        |
| ---------------- | ------------- | -------------------------------------------------- |
| on connect_error | [79808,79903) | Candidate connection failure                       |
| on connect       | [79904,80365) | Candidate connection setup                         |
| on pong_server   | [79931,80200) | Benchmark response, same no-interpreted-slot event |
| emit ping_server | [80283,80304) | Delayed benchmark request, no arguments            |
| emit ping_server | [80313,80334) | Immediate benchmark request, no arguments          |

The application name inventory comes from the selected At socket. Its ping rows also retain the duplicate benchmark call locators listed here.

## Verified JS1 trace

The ledger owns JS1's URL and hash. These zero-based UTF-16 offsets apply only to that build; rediscover aliases and module IDs for new builds.

- Module `8007` spans `[2266763, 2267866)` and exports `io`, `connect`, `Socket`, and `Manager`. Its lookup returns `c.socket(n.path,e)`.
- Application module `4080` spans `[68394, 102789)`. Around 75500, `var u=n(8007).io` imports the factory. Around 79116, `u(Z[it],...)` creates candidates in `rt`. The preceding hostname switch chooses endpoints.
- At 79475 and 80690, selection assigns `At=rt[...]` and `n.g.socket=At`.
- At 81422, `At.emit("get_username",I,function(t){...})` registers an ack.
- Socket class module `6214` spans `[2273634, 2281383)`. Its `emit(t,...e)` prepends the event name, pops a final function, registers it, and assigns the packet's acknowledgement ID.
- At 92985, `At.emit("join_1v1",I,w.NBK,t,null,e)` establishes five slots, including explicit null. Expression meanings require producer tracing.

The ledger records the AST candidate counts, their module classification, and the source-coverage limits. These counts describe the fixed build only.

## Nested shapes and source traces

| Scope | Source trace | Assessment |
| --- | --- | --- |
| Identity and force | Module 4080 setup and setUsername; module 7185 NBK at 1150896; username dialog module 7149 | B/C. Exact token uses capital O: `sdO9fjdZO3iOejwi_changeme`. Username/supporter/moderation primitive domains are I. |
| Queue joins | Module 4080 dt/vt/pt/mt/yt and team-link wrappers; preference helper and queue UI callers | B for slot order/null placeholders and allow-bots boolean. Preferred colors are numeric selections; team-link String/null domains remain I. |
| Queue object | Module 9955 ACTION_UPDATE; queue UI modules 6207 and its imported controls | C/I. Shallow updates use camelCase numPlayers/playerColors/playerIndices/lobbyIndex/numForce/queueTimeLeft. wait/waiting defaults are reducer behavior. Unknown keys remain in extra; num_spectators has no JS1 evidence and is untyped. |
| Custom options | Module 5523 constructor/includeOptionsPropertiesFrom/getPatch; custom queue UI modifier and numeric-input writers | B/C/I. modifiers are numeric catalog indexes. Stronghold strength controls and query import use parseInt, represented as inferred i32 values. Typed None omits a key; extra can send explicit null when its typed field is None. |
| Option extensions | Module 5523 pass-through keys and getPatch; modifier UI writers | C/U. priority_cycle, priority_reversed, old_priority, city_regen, chat_present, custom_map_data and future keys remain in extra. modifier_options preserves nested ChessClock and future values dynamically. |
| Custom administration | Module 4080 custom methods; custom queue UI callbacks | B for arguments, final callbacks, and lobby indexes. Callback results are only truthiness-tested, so CustomActionAck preserves all values dynamically. |
| Chat recording | Module 4080 updateCustomChatRecording; custom queue enable/disable writers | B. A non-final callback serializes as null before the disabled flag; it is not a registered acknowledgement. |
| Party roster | Module 4080 party listeners; modules 5031, 7144, and party roster UI | C/I. joined_party has ID and host slots; party_update consumes party_id, host_username, members with username/isHost. |
| Party invites | Module 9944 invite callback; module 1184 toast callbacks/propTypes; module 5730 request-invite UI; module 7144 reducer | C/I. invite_to_party reads success/reason/party_id. respond_party_invite_request ignores callback values, so its acknowledgement preserves them dynamically. |
| Social lists | Module 4080 loadSocialData callbacks; module 9035 reducer and friends UI | C/I. Nullable/omittable lists fall back to an empty array. List entries need no online key; presence is a contextual object. Request and blocked entries consume username. |
| Social actions | Module 4080 social callbacks; module 9944 wrapper and social UI | C/I. success/reason/friendAdded/friend properties are consumed; conventional bool/string domains are I. Complete error/result variants remain U. |
| Presence | Module 9035 A/a helpers and ACTION_FRIEND_PRESENCE; presence UI | C. presence is object-shaped with state and contextual keys, retained dynamically. inParty has a boolean guard in the reducer. |
| Chat messages | Module 4080 chat handler/sender/buffering; module 9393 reducer; module 3520 local system/winner messages | C/L/I. Messages include nullable player metadata, multiText/multiColors segments, and optional timestamp. The moderator request copies username/text/prefix/timestamp; the timestamp domain remains U. |
| Chat redaction and colors | Module 9393 ACTION_REDACT_MESSAGE/ACTION_UPDATE_COLORS/ACTION_MARK_USER_DISCONNECTED; module 450 actions | C/I. Redaction matches text/prefix and username or playerColor; redactUsername removes all matching names. Color changes are arrays of oldColor/newColor objects. Timestamp is not used by this client reducer. |
| Leaderboard | Module 4080 getLeaderboard; module 7144 ACTION_LEADERBOARD; leaderboard UI | C/I. The response's ladder is required by the reducer, not injected from the request. users/supporters/f use user-slot indexes, stars/qualifiers ranked-row indexes; 2v2 uses paired user slots. f remains dynamic. |
| Ratings and teammates | Module 7144 ACTION_STARS/ACTION_RANK; teammate UI and module 4080 listener | C/I/U. Ratings/ranks are mode-keyed objects retained dynamically. Teammate rows consume username/stars/rank; all-time is a separate positional flag. |
| Notifications and season | Module 7144 notification reducer, notification UI, and module 4080 getSeason | C/U. Notifications are keyed values; season is stored directly, so its schema remains dynamic. |
| Public customs | Module 7128 onUpdate/renderGame and HTTP mount callback; module 4080 public-custom methods | C/I. Socket updates carry a game object plus removal flag; removal uses game.id. UI consumes host/map/players/mods tuples. HTTP bootstrap is separate evidence. |
| Game controls | Module 4080 attack/ping/Ct/queued-control wrappers; module 4210 actions; module 5809 reducers | B/C/I. Attack carries a local reconciliation index. ping_tile carries tile and color. warn_popup timing slots default in the action creator and are preserved as a trailing millisecond sequence. |
| Game start | Module 4080 game_start handler; module 4210 start; module 5809 ACTION_START; module 3520 start producers | C/L/I. playerIndex=-1 identifies spectators. Names/nulls and optional special-tile arrays are permissive representations. Local spectators omit some player metadata; universal server variants remain U. |
| Scores and updates | Module 3520 recalculateScores/pushCurrentStateAndHandleGameOver/sendGameUpdate/sendSpectatorGameUpdates; module 5809 ACTION_UPDATE | C/L/I. leaderboardScores is sent as scores, including Silent War -1 values and omitted has_kill. neutralize_in is rounded elapsed/interval progress; capturedPlayers initialization supports boolean has_kill. |
| Update variants | Module 3520 player/spectator sending and sendChessClockHeartbeatUpdate | L/I. Heartbeats reuse scores/turn/clock plus map/city/desert diffs. Ratings have per-player null slots; alt_stars stays dynamic. attackIndex is recipient-related; omission tolerance remains I. |
| Clock and ping batches | Module 3520 clock getters/decay functions/handlePingTile; module 4210/5809 bulk-ping consumers | C/L/I. Remaining time and farm-round increments are seconds, decayStartsAt epoch milliseconds, decayBufferMs milliseconds. Spectator ping objects carry tileIndex/playerColor/playerIndex; optional playerIndex also tolerates browser-consumed absence. |
| End/rematch | Modules 4210 and 5809 win/lose/rematch/stay-party actions/reducers; module 7760 UI; module 3520 local loss producers | C/L/I. Loss flags and killer reach gameOverData. Vote counts/preferences are separate slots; finite teamPlayerCount updates the stay-party denominator. |
| Connectivity and errors | Module 4080 ping/error/status handlers and UI consumers | B/C/I/U. Server ping uses Date.now; worker milliseconds follow its UI label. Server-down reboot time is compared with Date.now. Ignored notifications consume no required slot; optional error-message slot variants remain U. |

## Remaining uncertainty

The [attack queue investigation](attack-queue.md) includes later releases. Its findings apply only to queue behavior.

Rejected findings include treating a named positional field as a JSON wrapper, claiming unit payloads reject extra arguments, removing leaderboard.ladder without tracing its reducer, and replacing conventional primitive inferences solely because JavaScript permits coercion. The chat reducer's disconnected flag is browser-local display state, set by ACTION_MARK_USER_DISCONNECTED after main_menu_chat_user_left. Its assignment provides no wire-producer evidence, so ChatMessageData stays a network message model rather than a browser-state model.

- Primitive domains and integer ranges inferred from browser controls/propTypes remain I rather than universal server constraints.
- Explicit null versus omission is established only where a producer constructs it. Reader fallbacks describe browser tolerance, not actual network packets.
- GetSeasonAck, notification values, opaque action acknowledgements, modifier_options, alternate ratings, presence extensions and moderator leaderboard markers stay narrowly dynamic.
- Party/social acknowledgement error variants, ignored callback results, some optional message slots, server-only events and alternate builds remain U.
- Local-game examples establish concrete implementations without standing in for production server observations. No passive runtime capture was used.
- Clock finiteness and valid running-player IDs are Rust state requirements. Local-simulation clamping describes its producer; signed finite clock values remain representable while universal server ranges remain U.
- Synthetic fixtures test the Rust representation and sioc behavior. They are separate from source evidence and packet captures.
