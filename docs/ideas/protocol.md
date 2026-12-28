# From server updates to a move

[Research index](README.md) | [Protocol tables](../protocol/README.md) | [Session design](../architecture.md)

A move passes through several states. The bot proposes it, the client submits it, the server consumes the order and the board may change. If a stronger army takes the source first, the last step can disappear.

## Can thinking run behind without losing the board?

**Open.** Separate the part that applies updates from the part that chooses moves. Apply every ordered delta to the last valid board. A slow thinker can skip obsolete decisions, but its observer still needs the intervening changes. Give each decision a tick and reject stale replies. A deadline task can return the best legal move available so far.

After a late tick, compare leaving the queue alone, predicting one tick from the last submitted order and clearing the path to defend home. Treat the predicted board as a guess until the server catches up. Never apply an incoming delta to the guessed board.

Compare one loop with separate synchronization, deadline and search tasks. Inject delays during a send, a blocked planner and the last update of a match. Verify one owner for the receiver, no duplicated orders and the same memory as processing each tick in order. Check the final view before asking a search worker for a move.

## How far ahead should we queue?

**Answered for openings.** An earlier bot that only played the opening queued one move ahead. In the simulator, an update 0.4 seconds late made 61% of openings miss a turn without that, and 4% with it. `play_whole_match` sends one move at a time, because a queued move cannot react to an enemy. The code and its contract are in revision `1f3af9a`, under `crates/shuai/src/opening`. Track both the acknowledged index and resulting ownership. A consumed index can include discarded orders. Retrying a cancelled send can duplicate an order.

The longer-queue proposal would encode the intended sequence as an action, predict which invalid orders the server will skip and keep the remaining path when a skip was expected. Clear stale orders when a revealed interception makes the path unsafe. Test this only if recorded delays exceed one-move protection. Measure idle ticks against moves executed after a plan became unsafe. Verify [queue behavior](../protocol/attack-queue.md) before assuming a clear or undo took effect.

## Can one connection play several matches?

**Answered for the session design.** Lend one receiver to the current phase and return it at the match boundary. Preserve an early game start. An elimination can precede the end of the game. Allow rematch only after the end. When leaving, wait for a reply ordered after the leave before treating later packets as a new match.

Test a missing game end, a rejected rematch, shutdown during a pending send and a connection failure during cleanup. Keep the first meaningful failure. A disconnect can make it impossible to know whether the last send arrived. [Session outcomes](../architecture.md#match-handoff) specify when the client can queue again.

## Which wire assumptions deserve a test?

**Open.** Trace an event from a versioned browser bundle to its arguments, reply slots and Rust type. Keep the original wire name. Compare the client emitters, receivers, local simulation and observed server behavior separately. Generated type lists can catch omissions, but an omitted field and a field containing null need examples.

Keep a flat row-major board for applying map diffs and reading neighbors. Compare direct typed decoding with a raw payload followed by validation. A diff needs the previous array. A borrowed slice cannot outlive the packet. Test malformed lengths, out-of-range indices, unknown events and a missing critical update before optimizing copies. Record gaps in the [evidence ledger](../protocol/evidence.md#remaining-uncertainty).

## How can we repeat live probes safely?

**Answered for the harness.** Give each test player a gameplay function. Mix an idle player, scripted orders and the real bot in a private room. Compare event order, replay and final standings. Reserve separate identities for concurrent players. A sent registration with a lost reply must be recoverable with the original local ID.

Keep account state outside the checkout. The normal client accepts one identity through its environment. The multi-account harness needs a persistent store with one writer and backups. Test restoration with synthetic data. Keep credentials and raw account snapshots out of research artifacts.
