# How good is an opening?

[Research index](README.md) | [Planner and proof](../architecture.md#opening) | [Independent formulation](../../crates/shuai-cpsat/README.md)

The first mass reinforcement rewards owning land early. Count captures in the opening window. To certify a maximum, show a legal plan that reaches it and an upper bound that rules out one more tile. A good plan alone gives only the first half.

## Can the planner certify every map before play starts?

**Open.** A wave consists of troops that leave the general together. Waiting buys troops but leaves fewer moves. Search backward from the last wave. Try the highest feasible capture count first. A beam keeps promising partial plans. If that fails, decide tile by tile whether a wave captures a tile, passes through it or leaves it alone. Discard branches only with a safe bound, a reachability argument or an impossible split.

Deciding only which wave captures a tile stalled on a hard map even after a large budget increase. [Tile choices](../decisions.md#go-through-plans-tile-by-tile) let the search refine a bound. A deterministic step cap keeps answers reproducible. On exhaustion, return a legal incumbent and leave `is_optimal` false. Report time to the first usable move separately from proof time.

Test narrow mazes, forks in two dimensions, spare turns and limits that require an illegal split. A finite test set cannot guarantee a deadline on every map. Measure the tail, keep counterexamples and compare the count of captured tiles before and after pruning changes.

## Why keep two solvers?

**Answered.** Early circuit formulations could omit the reverse direction of an undirected edge. Fixed paths also missed turns and splits. A count of free tiles by distance was too loose to reject implausible plans. Tuning a solver cannot recover a plan absent from its model.

The [CP-SAT checker](../../crates/shuai-cpsat/README.md) asks independently whether a plan fits its constraints and whether one more capture is possible. Its relaxed armies can split in ways the game forbids. A proof of impossibility rules out a better legal opening. A feasible solution still needs replay. A timeout settles neither question. Keep the dedicated planner on the live path unless another method matches coverage, startup cost and portability.

## Which parts need proof?

**Answered within the stated scope.** Check the [proof premises](../architecture.md#what-is-proved), including the map, legal moves and claimed bound. Advice can order branches without authorizing a prune. Replay every proposed witness. Compare tiny maps with exhaustive search and larger maps with the independent checker.

A useful mutation test breaks an inequality, one direction of an edge, a half move or a boundary turn. Separate changes caught by proof, tests, timeouts and survivors. For memoized failures, force a key collision and check that an unrelated state cannot be pruned. A timeout alone does not explain whether a change was detected.

## Can equal-land plans lead to different games?

**Open.** Use optional tile weights to prefer a route toward open space, a city or likely enemy territory. More land takes precedence. At equal land the planner can seek a better tie-break without claiming optimal weight. Compare no weights, distance weights and enemy estimates on identical maps. Random weights stress the implementation but say little about game strategy.

Replay the same continuation policy after each opening. Compare first contact, safety and wins. An opening that meets the land objective can still expose the general. Hand control to the fighter early when contact invalidates the plan.
