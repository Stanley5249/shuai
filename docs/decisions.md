# Shuai decisions

See [design](design.md) for the current session and match contracts.

## Pass a gameplay function

[Session](https://github.com/Stanley5249/shuai/issues/1) and [Opening](https://github.com/Stanley5249/shuai/issues/5) share a match boundary. An idle opponent needs neither a planner nor an attack scheduler. A universal bot trait or shared game loop would impose those decisions on other strategies. Revisit this only when several implementations share a stable contract that removes real duplication.

## Lend the receiver to each phase

A forwarding task introduces a second queue at exactly the point where a rematch can deliver an early start. Passing the start data with the receiver preserves order. The session reads packets while waiting for acknowledgements because a full receiver stalls the connection, including the reply it needs.

## Preserve the connection boundary

A reconnect starts a new server session. The old map diffs and queued moves cannot establish its state. Shuai disables automatic reconnection. It reads raw packets because a typed event listener loses the payload of an event it cannot decode. Critical decoding failures stop play because later diffs depend on the missing update.

## Confirm exit before requeueing

`GameLost` confirms elimination while other players can keep playing. Only `GameOver` permits a rematch. Private rooms ignored votes in [live observations](protocol/attack-queue.md), so they rejoin instead. A later acknowledged request orders the server's reply after `leave_game`. This keeps stale starts out of the next match.

## Separate submission from execution

A successful send only puts an attack in the local queue. Even the server's attack index can advance on a discarded move. Opening checks ownership as well as progress and keeps one move in flight. Retrying a cancelled send could duplicate a move. See the [evidence and limits](protocol/attack-queue.md).

## Plan openings with a dedicated search

CP-SAT needed one to six seconds for a plan. Its budget ran out on 10 of 24 generated maps, where it owned one to three tiles less than possible. It also needed a native library, a worker that could outlive a match, and a schedule that left room for the solve. The search in `shuai-sim` uses the shape of the problem instead: at most 24 captures, short paths from one tile, and few free tiles beside it. The CP-SAT model remains as an independent formulation.
