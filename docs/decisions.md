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

CP-SAT needed one to six seconds for a plan. Its budget ran out on 10 of 24 generated maps, where it owned one to three tiles less than possible. It also needed a native library, a worker that could outlive a match, and a schedule that left room for the solve. That model also could not turn around or split an army, so its optimum was not the optimum of the game.

Tuning did not close the gap. With five seconds, the best variant with a hint proved 6 of 12 generated maps. A model of the rules that the planner uses now found no plan on any of the 12 without a hint, and its bound was about twice as loose. The search in `shuai-sim` proves 999 of 1,000 generated maps within its budget of steps, and all of them with twice that budget. It needs no native library, so it also runs in WebAssembly. The CP-SAT model remains as an independent formulation.

## Prove the rules, test the search

The first search called some plans optimal that were not, because it never moved half an army and its paths did not branch. Tests had not shown it. So Verus now proves the claims about every possible play, which tests cannot cover. The code of the search stays outside the proofs. Its loops and tables would need more proof than code, and a brute-force search on small maps can check them. The [design](design.md#opening) lists both sides.

Verus has its own compiler and takes about a minute, so `just prove` is not part of `just ci`.
