# Roadmap

Goal: a bot that is proven where it claims to be, small enough for one person to maintain, and stronger than today's fighter.

## Plan

Each step ends with a check. Ask before every push and merge.

1. **Survive network delays.** The opening waits for each move to be confirmed before it sends the next, so one update that came about 0.4 seconds late cost two turns in a live match. Try sending one move ahead, because the server keeps a queue. `just live-match 3` then finishes three matches with every move on its planned turn.
2. **Prove the opening search.** Done. When `is_optimal` is true, Verus proves that no other plan captures more tiles under the [opening rules](formulation/opening.md). All of 20,000 generated maps are optimal when the search has no limit.
3. **Check it independently.** Done. The simulator plays the plans of 1,000 generated maps, and `just cross-check` looks for a better opening on each with CP-SAT. It finds none. No opening can capture more than 24 tiles, and 893 plans do that. CP-SAT rules out a better opening for 33 of the other 107, and runs out of time on 74.
4. **Test the tests.** Done. About 2,500 bugs were put into sioc and Shuai on purpose. Those that still pass every test and proof change logs, limits, default values, speed or advice, or a check that another one repeats. Nothing tests the few lines of `main.rs` that read environment variables. In sioc, CI keeps a list of trusted functions, and a new one fails the build. Trusted functions that make decisions have a test.
5. **Shrink to the sizes below.** List any theorem to remove and get approval first.
6. **Land it.** Merge sioc's `refactor/verus`, follow sioc's `main`, then merge `dev`.
7. **Strengthen the fighter.** Freeze the current fighter as a development opponent. Aim for 55% wins over 1,000 arena games with swapped seats. Keep [external evaluation](evaluation.md) separate. Stop after five ideas that do not help.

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
