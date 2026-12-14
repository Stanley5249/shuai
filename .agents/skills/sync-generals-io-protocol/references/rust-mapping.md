# Rust mapping

Read `Cargo.lock` and the resolved sioc derive implementation when versions change. The client definitions are under `crates/shuai-client/src/`: `client/event.rs`, `server/event.rs`, and `server/ack.rs`. Update affected sender methods, router variants, prelude exports, callers, and tests together.

- `EventType` plus `SerializePayload` models client events; `DeserializePayload` models server events. `AckType` models acknowledgements.
- Payload struct fields are positional arguments, even when named. A nested Serde type represents one object argument. Use Serde renames for object keys.
- `#[sioc(event(name = "..."))]` overrides the default snake-case event name. `#[sioc(event(ack = "..."))]` associates the acknowledgement type.
- In the sioc version pinned by `Cargo.lock`, every ordinary field requires a slot, including `Option<T>`. Null and omission differ. `#[sioc(flatten)]` consumes remaining positional values. Client unit payloads serialize with zero arguments, while server unit payloads ignore additional arguments. Prove behavior with tests.
- Socket.IO removes a final callback from emitted arguments. Trace callback consumers separately, including timeout wrappers that insert local errors. Check serialization of functions in other slots; JSON array encoding turns them into null. A callback's presence alone establishes no result schema.
- Preserve casing, argument order, explicit null slots, sentinel values, units, array item shapes, variants, and feature-gated fields. Truthiness alone proves neither boolean type nor optionality. Keep unresolved data narrowly dynamic.
