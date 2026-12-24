# Roadmap

Goal: a bot that is proven where it claims to be, small enough for one person to maintain, and stronger than today's fighter.

## Plan

Each step ends with a check. Ask before every push and merge.

1. **Survive network delays.** The opening waits for each move to be confirmed before it sends the next, so one update that came about 0.4 seconds late cost two turns in a live match. Try sending one move ahead, because the server keeps a queue. `just live-match 3` then finishes three matches with every move on its planned turn.
2. **Prove the opening search.** Verus proves that `Bound` never drops a better plan, so a finished search means the best opening. Until then, call an opening optimal only if it captures 24 tiles, the most that 50 turns allow, or if CP-SAT gives the same limit. If the proof passes 1,000 lines, stop and discuss it.
3. **Check it independently.** Play the plans of 1,000 generated maps in the simulator. Rewrite `shuai-cpsat` to compute upper limits from the planner's rules, and require that none is below a plan.
4. **Test the tests.** Put bugs into sioc and Shuai on purpose. Each has to fail a test or a proof. In sioc, CI keeps a list of trusted functions, and a new one fails the build. Trusted functions that make decisions get a proof or a test.
5. **Shrink to the sizes below.** List any theorem to remove and get approval first.
6. **Land it.** Merge sioc's `refactor/verus`, follow sioc's `main`, then merge `dev`.
7. **Strengthen the fighter.** It wins at least 55% of 1,000 arena games against today's fighter, on swapped sides. Stop after five ideas that do not help.

## Sizes

The limits count lines without blanks and comments.

| Project | Code   | Proofs | Tests |
| ------- | ------ | ------ | ----- |
| sioc    | 3,500  | 3,500  | 2,500 |
| Shuai   | 10,000 | 1,000  | 4,300 |

The lab stays, because people play against the bot and explore replays there. CP-SAT stays as an independent check, and the bot does not need it to play.

## Later

- Compare the map generator and the live rules with the site.
- Publish `cpsat` 0.1.0.
