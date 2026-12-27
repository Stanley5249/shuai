# shuai-cpsat

Openings as a CP-SAT model.

`shuai-cpsat` checks the opening planner in `shuai-sim` with a different method. It shares no code with the planner. The bot does not use it.

[CP-SAT](https://developers.google.com/optimization/cp/cp_solver) is a solver. It takes variables and rules, and then either finds values that follow every rule or proves that there are none. Here the values describe an opening.

The solver is behind the `solver` feature, so other builds skip it. It needs the [build tools for cpsat](https://github.com/Stanley5249/cpsat#installation). Its first build downloads OR-Tools and compiles a C++ bridge.

## Two questions

- `allows` asks whether the rules allow a plan that the planner made. The answer is always clear. As long as it is "yes", no limit that follows from these rules is below the plan.
- `can_capture` asks whether any opening captures some number of tiles. If the planner says that 23 is the most, the question is 24. A "no" confirms the planner. CP-SAT gives up on some maps, and then the planner is neither confirmed nor contradicted.

## Rules

An opening is a list of waves. A wave is the armies that leave the general at once. Where armies meet, they belong to the later wave. For each wave and each tile, one variable says whether the wave enters the tile, and another whether it captures it. Every opening of the real game follows these rules:

1. A wave captures only tiles that it enters. It enters only tiles that it captures or that an earlier wave captured. Each tile is captured once.
2. A wave leaves the general on one side, because one move has one destination. It comes to every other tile from a neighbor that it entered before.
3. Say a wave leaves on turn `t`. The general has made `t / 2` armies by then, and each capture so far needed one. Each tile that this wave or a later one enters takes one of the `round - t` turns that are left. Together, twice the captures up to this wave plus the entered tiles from this wave on are at most `round`.
4. Every wave captures something. A wave without a capture only costs turns, so leaving it out breaks no other rule.

The rules leave out one thing. In the game, a move takes all armies but one, or half of them. Here an army divides in any way. So a "no" from `can_capture` also holds in the game, but a "yes" may not.

## Results

The tests ask both questions about a few maps. `cargo test --release -p shuai-cpsat --features solver -- --ignored --nocapture` asks them about 1,000 generated maps.

- The rules allow all 1,000 plans.
- 893 plans capture 24 tiles, which is all that the armies of 50 turns are enough for.
- CP-SAT confirms 33 of the other 107 plans and gives up on 74. It finds nothing better for any of them.

CP-SAT is much faster on a smaller map. If only the 40 tiles nearest to the general are free, it confirms 80 of the 107. The tests use 12 of those maps.

On random mazes it found one opening that captures more than the planner's. There, a wave of six armies would have to divide into one and four, which the game does not allow.
