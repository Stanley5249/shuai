# What can the player infer?

[Research index](README.md) | [Observation rules](../game.md#board-and-observations)

Two boards can look identical while an army marches on opposite sides of a mountain. A belief assigns probabilities to boards consistent with the player's history. A latent state is a learned representation. It can encode a belief, but its numbers need not be probabilities.

## What survives a return to fog?

**Open.** Keep terrain, explored cells, the last sighting and its age separate from current visibility. Seeing a city establishes its location. Losing sight of it leaves its owner uncertain. An unseen obstacle alone cannot distinguish a mountain from a neutral city. A hidden zero in the client view is no evidence of an empty tile.

Start with revealed cities and generals, explored cells, cells the enemy could have seen, and recent moves by both players where observable. Compare this with recurrent memory after long gaps. Include losing a tile outside the next visible area, hidden general growth and a skipped update across a production tick.

## Where could the general be?

**Open.** Eliminate seen empty cells and impossible travel times. Compute shortest paths from our home, visible fronts and suspected enemy homes by breadth-first search (BFS). Use a known map connectivity guarantee only in modes where it holds. A capture can split territory, so present ownership alone cannot prove where a general is.

Use expansion timing, movement direction and the parity of production ticks as evidence. Separate recall of a seen general from inference before first contact. Measure probability assigned to the true home, coverage among the top guesses and wasted scouting distance. The [fixed-view test](../experiments/2026-12-26-belief.md) keeps the input histories comparable.

## Can the scoreboard locate hidden armies and cities?

**Open.** Subtract visible land and armies from the public totals. Compare the remaining changes with expected general production, possible city production, reinforcement and observed losses. An unexplained increase can suggest a city. A battle in fog can hide that increase.

If 80 troops disappear behind a ridge, mark the cells they could reach over the elapsed ticks. Allow splitting, joining and casualties. Only call a bound guaranteed if it holds for every legal hidden history. Test it on simulator labels before using it to exclude a move. Compare tracking a concentrated stack with spreading the same mass over all reachable cells.

## How many possible boards do we need?

**Open.** [Belief sampling](../../crates/shuai-net/src/belief.rs) chooses a possible home, fills hidden land and allocates troops using network estimates and the scoreboard. Check each sample against the view, terrain, totals and remembered facts. A set of plausible individual tiles can still form an impossible board.

Compare the most likely board with several weighted samples. After each reveal reject contradictions, replenish rare possibilities and check how many distinct threats remain. Compare the choice made with a known board in a separate simulator diagnostic. That comparison estimates the cost of uncertainty. The bot never gets that board.

On 160 tuning positions, search from the true board gained about 15, against 0.5 to 2.2 from [sampled boards](../experiments/2026-12-27-search-budget.md#what-limits-the-search). Part of that gap is information that no player could infer. Following 64 to 512 guesses from tick to tick placed the general and the army no better than fresh samples. Before another match, show on fixed positions that a new sampler places the army better.

## Can a probe draw defenders away?

**Open.** Compare a visible probe with a direct attack and a quiet buildup from the same position. Predict the response only after the opponent could have seen the probe. Check whether a second force can exploit the opening. Test against defenders that ignore the probe as well as those that react. Score the reply prediction and the resulting wins separately. Rewarding surprise alone can teach random moves.

## Can we predict only the next enemy move?

**Open.** A move distribution filters replies, but two enemies that both pass may have their largest army at opposite ends of the map. Keep location uncertainty. Start with the shared policy on the enemy's sampled view. Compare a separate head trained on enemy orders and a mixture of policies inferred from play so far.

Try the top few replies plus samples from the remaining probability. Include waiting, half moves and dangerous low-probability attacks. Measure legal reply coverage, probability calibration and missed threats before comparing wins. Giving the enemy our pending order would change a simultaneous game into a sequential one.
