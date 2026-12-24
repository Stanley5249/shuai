# Roadmap

Goal: a bot that is proven where it claims to be, small enough for one person to maintain, and stronger than today's fighter.

## Plan

Each step ends with a check. Ask before every push and merge.

1. **Survive network delays.** The opening waits for each move to be confirmed before it sends the next, so one update that came about 0.4 seconds late cost two turns in a live match. Try sending one move ahead, because the server keeps a queue. `just live-match 3` then finishes three matches with every move on its planned turn.
2. **Prove the opening search.** Verus proves that no opening captures more than one with `is_optimal`, for every map and by the real rules. All of 20,000 generated maps are optimal when the search has no limit.
3. **Check it independently.** Play the plans of 1,000 generated maps in the simulator. Rewrite `shuai-cpsat` to compute upper limits from the planner's rules, and require that none is below a plan.
4. **Test the tests.** Put bugs into sioc and Shuai on purpose. Each has to fail a test or a proof. In sioc, CI keeps a list of trusted functions, and a new one fails the build. Trusted functions that make decisions get a proof or a test.
5. **Shrink to the sizes below.** List any theorem to remove and get approval first.
6. **Land it.** Merge sioc's `refactor/verus`, follow sioc's `main`, then merge `dev`.
7. **Strengthen the fighter.** It wins at least 55% of 1,000 arena games against today's fighter, on swapped sides. Stop after five ideas that do not help.

## Sizes

The limits count lines without blanks and comments. Proofs include the conditions that Verus needs inside the code. Shuai's limit for proofs was 1,000 while they only covered `Bound`. They now cover everything behind `is_optimal`, which takes about 5,600 lines.

| Project | Code   | Proofs | Tests |
| ------- | ------ | ------ | ----- |
| sioc    | 3,500  | 3,500  | 2,500 |
| Shuai   | 10,000 | 6,000  | 4,300 |

The lab stays, because people play against the bot and explore replays there. CP-SAT stays as an independent check, and the bot does not need it to play.

## Later

- Compare the map generator and the live rules with the site.
- Publish `cpsat` 0.1.0.
