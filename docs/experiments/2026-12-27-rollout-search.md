# Does playing moves forward on the card make Shuai stronger?

It does in the arena, but not yet against Human.exe. The search samples hidden positions that agree with the view, plays each candidate forward for 16 turns with the policy in both seats, and compares the estimated chances to win.

The arena scores below use generated development maps.

| Search                             | Opponent             | Score |
| ---------------------------------- | -------------------- | ----: |
| R1400, knows the hidden position   | R1400 without search |   4-0 |
| R1400, samples hidden positions    | The strategy         |  17-7 |
| R1400 with whole plans             | R1400 without plans  |   7-9 |
| Imitation network with whole plans | The strategy         |  16-0 |

Live, R1400 without plans and the imitation network with plans both lost their first three games against Human.exe. Both runs stopped there.

## Why does the gain not carry over?

The simulated opponent plays like our own policy, so a move that exploits this policy looks good. The search also reported gains of 0.10 to 0.16 per decision, which is too high to be real. With plans, it held 38.7 tiles at turn 100, against 42.2 without plans or advice.

## How long does a decision take?

One batch of 512 games for 16 turns takes about 110 ms when the CPU is free. One phase with three live games at a time took at most 280 ms. Two phases with four games passed the 500 ms limit, so that run is invalid.

## Decision

Keep the search as an option. Test it again with a stronger policy, and check it live early, because the arena score against the strategy did not predict the live result.

The logs are in the local archive under `2026-12-27-rollout` and `evaluation/2026-12-27`.
