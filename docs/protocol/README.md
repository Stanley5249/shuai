# generals.io protocol

Look up an event by its wire name or Rust type. For example, run `rg game_update docs/protocol` from the repository root.

| Question | Reference |
| --- | --- |
| What can the client send? What does the server acknowledge? | [Client events and server acknowledgements](client-events.md) |
| What does the server send? | [Server events](server-events.md) |
| Where did a field or assumption come from? | [Build identity, status codes and source traces](evidence.md) |
| What is still uncertain? | [Limits of the evidence](evidence.md#remaining-uncertainty) |
| When has the server processed a move? | [Attack queue and timing](attack-queue.md) |

The [sync skill](../../.agents/skills/sync-generals-io-protocol/SKILL.md) describes how to update these records. Each client event lists its acknowledgement beside its arguments. The [server acknowledgement types](../../crates/shuai-client/src/server/ack.rs) define the reply slots.
