# What should a position remember?

[Research index](README.md) | [Network](../../crates/shuai-net/src/network.rs) | [Dynamics losses](../../crates/shuai-train/src/ppo/dream.rs)

A useful representation should tell apart moves that lead to different outcomes. Moving 80 troops next to a general can matter more than gaining ten empty tiles. Test those two choices from the same starting position.

## Can the features express a one-army difference?

**Open.** A compact candidate uses nine ownership planes for eight seats and neutral land, one army plane, four terrain planes, visibility and three global planes. Broadcast the time to reinforcement, for example. Keep fog distinct from neutral land. Compare raw counts followed by normalization with log counts, multiple scales and exact threshold flags. Include armies over 2,000, one versus two troops and ties at a city.

Give each source four directed edges. Encode what sending all or half would leave at each end using only known defenders. Compare with asking the network to infer the result from adjacent tiles. Compare appending four directional features, embedding them first and keeping a separate vector per direction. A policy can score eight orders per tile plus one global pass. Mask illegal moves and test that a rotation also rotates the direction and the mask. A value head can pool across valid tiles and estimate a win probability.

## Can we keep one state per tile?

**Open.** A bridge one tile wide can decide a race. Two adjacent tiles can fall inside one patch or across a patch boundary. [GeoViT](../experiments/2026-12-29-geovit.md) shifts channels between 3x3 patches. Its results leave open whether the policy needs to exchange information directly between tiles.

A [route test](../experiments/2026-12-29-strategy.md#do-patches-hide-routes) without play found that the ViT misses routes that GeoViT finds. One state per tile only matched GeoViT, which gives no reason to write tile kernels yet. Train GeoViT and the ViT from the same teacher for equal time before changing the encoder.

Start [#17](https://github.com/Stanley5249/shuai/issues/17) with frozen weights. Shift the same board and history by 1, 2 and 3 tiles on each axis within padding. Use only boards that fit all offsets. Undo each transform before comparing legal action probabilities, top moves and values. A smaller change at 3 tiles would implicate patch alignment. Repeat with rotations and reflections. Keep real boundaries fixed relative to the pieces. Cropping can remove a route and scaling changes travel time.

Try a 24x24 grid with 64 channels per tile. Concatenate each tile with its four neighbors, apply a shared linear layer and nonlinearity, then add a residual. Repeat twice, run row attention followed by column attention, then repeat the local update twice more. Share the local weights across steps. Mask padding at every step. Keep all tiles through the action head. A fixed grid needs no edge list.

Four local steps carry a message only four edges without attention. Check detours longer than four steps, dead ends and pairs that differ by one bridge. Measure arrival rate, excess moves over a shortest legal route and sensitivity to the bridge. Compare against the same inputs with a patch encoder and a deeper ViT at equal training time. Check the [N300d cost](../experiments/2026-12-29-geovit.md#what-would-one-state-per-tile-cost) before a long run.

## Which inputs can we remove?

**Open.** For [#22](https://github.com/Stanley5249/shuai/issues/22), keep the encoder fixed and vary one input group at a time. Preserve ownership, army counts, visibility, memory age and seat priority. Distinguish a known mountain, an unidentified obstacle in fog and a known neutral city. A city can be a destination even when a route through it costs too much.

- Compare the current clock with ticks until the next recruitment and land growth. Keep elapsed time separate. Test captures just before and after turns divisible by 2 and 50, including both bonuses on one tile.
- Remove the three distance channels first. The fog prior also uses distances, so test that dependency separately before claiming a speedup from removing BFS. Compare with a distance to the city via a reachable neighbor.
- Keep public score history as the control. Compare positions with equal army and land but different city income, local concentrations or travel times to the front. Check recovery and close fights [from matched positions](strategy.md#when-should-shuai-stop-attacking). Add explicit growth or density features only if a repeatable error survives these controls.

## Does a translation change the decision?

**Open.** A patch boundary can separate two neighbors. Shift a position and its history within padding, rotate or reflect it, then map predictions back. Measure policy disagreement, value drift and changes in the top general guesses. Break down ties by quadrant. A fixed neighbor order in pathfinding can also favor one side.

Compare a convolutional network, overlapping patches, smaller patches, edge features and a rotation-equivariant model that rotates its answer with the input. Try random transforms during training or average transformed views at inference. Charge those views to the search budget. [Earlier probes](../experiments/2026-12-26-spatial-symmetry.md) found alignment effects. They did not isolate a cause. [Averaging 24 views](../experiments/2026-12-27-view-averaging.md) helped one checkpoint but not its successor. Compare with averaging the weights of recent snapshots, which costs no extra inference once the model is saved.

A vision Transformer mixes patches directly. A proposed diffusion model would instead start with a noisy guess and refine it over several passes. Consider that extra cost for drawing distinct hidden boards only if simpler sampling misses plausible alternatives. Compare mode coverage and decision time with one forward pass.

## How much history should travel with a tile?

**Open.** Compare a fixed window with a learned forget gate per tile. A ConvGRU updates a small memory map using nearby cells. Start with one layer and train over 8 to 16 ticks. Keep the memory between live decisions. A cheaper alternative blends new features into the old map at a learned rate.

For longer histories, feed the land and army time series as separate tokens to a spatial Transformer. Try alternating attention across time and space. A stochastic recurrent model can carry several possible hidden histories instead of averaging incompatible armies. Check memory after a long absence and a surprise sighting. Compare with explicit [tracking](belief.md) at the same inference cost.

Pad only to a batch's largest board or group similar shapes. Mask padding in attention, pooling and move selection. Compare native shapes with a few fixed device shapes on ordinary boards, 32 by 32 and 50 by 50 stress cases. Check translation before attributing a loss to board size.

At a saved position, compare the current view alone, map recall, last sightings with ages, score trends and the full Observer. Add learned memory only as a separate comparison. Measure both recall and decisions after a long gap. Never give a player the other side's memory.

## Where does the difference between actions disappear?

**Open.** Freeze a checkpoint. Train small readouts called probes on its features. Test on separate games. Compare an encoded real observation with imagined features at depths 1, 2, 4, 8 and 16. Repeat once with recorded opponent actions and once with the replies the bot predicts.

Read out enemy home, largest stack, travel time, ownership changes, army changes, next order and future economy. Compare the predicted value of each candidate with the policy favorite on the same board. Use two independent sets of continuations to estimate how reproducible the reference ranking is.

If real features work but imagined ones fail, inspect the transition. If both probes work but the deployed head fails, inspect the head. A successful probe shows information is readable. To show the bot uses it, remove that input or loss and compare decisions.

## Would learning only changes help?

**Open.** On an ordinary tick in 1v1, two orders touch at most four endpoints. The [rules](../game.md#one-tick) also produce armies at cities and generals, reinforce all owned tiles every 50 ticks and transfer land after a general falls. Revealing fog can change many beliefs at once.

Test the following separately on the same positions.

- Average loss within changed and unchanged tiles separately. Skip an empty group. Count false changes as well as missed changes. A friendly transfer changes army counts without changing ownership.
- Predict a residual, the difference from the previous board, and copy the rest. Compare with subtracting known production first. A dense network still computes every token unless its execution changes too.
- Predict events such as source, direction, half move, pass and capture. Apply known rules to a sampled position. Check legality and scoreboard totals after several steps.
- Train the order of candidate values directly. Give little weight to pairs whose rollout estimates overlap. Evaluate on independent continuations so noise cannot reward its own ranking.

## Can a longer imagined path stay useful?

**Open.** Begin with short unrolls. [Adding two transition layers](../experiments/2026-12-27-search-controls.md#did-deeper-dynamics-distinguish-moves) did not meet the ranking threshold. Gradually replace real intermediate features with predicted features, discount distant errors or teach a jump over a quiet path together with its duration. Test each change separately.

For consistency training, encode the real later view and hold that target fixed during the update. Match the imagined features to it. Compare with matching only the critic's prediction. A hidden opponent may lead to several valid observations. Penalizing every departure from one realized future can erase that uncertainty. Judge by [move ranking](search.md#should-the-network-simulate-the-future) before running a larger tree.
