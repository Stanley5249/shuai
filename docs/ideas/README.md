# Shuai research ideas

Start with a question. Each page explains the idea, what could go wrong and a test that could change the decision. [Experiments](../experiments/README.md) hold measurements. [Decisions](../decisions.md) explain choices in use.

## Where to start

Read the [plan before a long training run](before-training.md) for the replay pools, seat checks and pilot decisions.

Can better inputs make search worth more? [One batch of rollouts](../experiments/2026-12-27-search-budget.md) beats the policy alone, but a larger budget adds nothing with the present critic and belief. Improve one of them and repeat the budget test on fixed positions. Check [which worlds were sampled](belief.md#how-many-possible-boards-do-we-need) and [which moves lost their value](representation.md#where-does-the-difference-between-actions-disappear) before training a larger model.

| Topic | Questions to explore |
| --- | --- |
| [Search](search.md) | Does thinking longer help? How should a tree share work across worlds, batches and ticks? |
| [Belief](belief.md) | What did fog hide? Where can enemy armies go? Which replies can we skip? |
| [Representation](representation.md) | [Can we keep one state per tile?](representation.md#can-we-keep-one-state-per-tile) Which features can the network learn from its neighbors? |
| [Training](training.md) | What teaches a first win? Do economic forecasts, stronger teachers or more opponents improve play? |
| [Strategy](strategy.md) | When should Shuai wait, scout, gather, defend or commit to an attack? [How can it recover from a deficit?](strategy.md#when-should-shuai-stop-attacking) |
| [Openings](openings.md) | What can we prove? Which equally large opening leaves a better position? |
| [Simulation](simulation.md) | Can we trust the rules, generated maps, opponents and test clock? |
| [Performance](performance.md) | Which work belongs on the CPU or the card? Can we reproduce a speedup? |
| [Page](lab.md) | Can a person inspect a decision and play a different continuation? |
| [Protocol](protocol.md) | What reaches the server? Which moves can we safely queue or cancel? |

## How the pieces fit

Imagine a scout reveals 80 enemy troops on the road home. The client applies the update even if the previous search is busy. Memory rules out a few guesses about the enemy. The policy proposes moves, including an immediate defense. Search can spend the time left comparing them. The client checks whether an old queued order still makes sense before sending a new one.

```text
Server updates -> Player view and memory -> Possible boards
                          |                       |
                       Policy              Simulate replies
                          |                       |
                     Legal move <--------- Compare outcomes
                          |
                   Check pending orders
```

If Shuai walks past the threat, open the replay on the page and find the first wrong move. Check whether the observation arrived, the model represented the threat, the policy proposed a defense and search ranked it well. A replay alone cannot tell which step failed.

## Further reading

- [Artificial Generals Intelligence](https://arxiv.org/abs/2507.06825) gives a reference point for self-play under fog.
- [MuZero](https://arxiv.org/abs/1911.08265) and [EfficientZero](https://arxiv.org/abs/2111.00210) motivate learned transitions and consistency training.
- [Monte-Carlo Planning in Large POMDPs](https://papers.nips.cc/paper/4031-monte-carlo-planning-in-large-pomdps.pdf) describes sampling hidden states during planning. Shuai also needs a model of the other player.
- [Batch Monte Carlo Tree Search](https://arxiv.org/abs/2104.04278) discusses grouping leaf evaluations. [Value equivalence](https://arxiv.org/abs/2011.03506) asks what a model must preserve for planning.

## Related proposals

The repository issues describe the original experiments. Each topic above also gives the question and a test for readers working offline.

- Training includes [search as a teacher](https://github.com/Stanley5249/shuai/issues/11), [full maps](https://github.com/Stanley5249/shuai/issues/12), [opponent pools](https://github.com/Stanley5249/shuai/issues/14), [shared gradients](https://github.com/Stanley5249/shuai/issues/16), [long runs](https://github.com/Stanley5249/shuai/issues/19) and [rewards](https://github.com/Stanley5249/shuai/issues/20).
- For decisions, see [training versus search](https://github.com/Stanley5249/shuai/issues/13), [hidden boards](https://github.com/Stanley5249/shuai/issues/15), [replay analysis](https://github.com/Stanley5249/shuai/issues/21) and [adaptive budgets](https://github.com/Stanley5249/shuai/issues/23).
- For implementation, see [spatial features](https://github.com/Stanley5249/shuai/issues/17), [army counts](https://github.com/Stanley5249/shuai/issues/22) and [simulation on TT](https://github.com/Stanley5249/shuai/issues/18).
- Strategy covers [economic recovery](https://github.com/Stanley5249/shuai/issues/26) and [whether different plans work](https://github.com/Stanley5249/shuai/issues/27).

## How to maintain the index

- **Open** means a question remains. Name the smallest comparison that could settle it.
- **Testing** means a specific comparison is running. Link the experiment when the results are ready. Keep job progress out of the guide.
- **Parked** means there is a reason to wait. Say what evidence would reopen the question.
- **Answered** applies only to the stated conditions. A negative result counts. Link the test, experiment or decision that supports it.

Keep one home for each question. Merge repeated suggestions from people and agents, but keep alternatives that make different predictions. Explain the motivating example in the page itself. A reader should never need a chat, local run directory or paper to understand the idea.

Before a run, check [existing evidence](../evaluation.md#before-training). Pick a baseline and a result that would change your mind. Afterward, [record the comparison](../experiments/README.md#record-a-decision) and update the question in the same change. Preserve a superseded result with its conditions. Put a lasting design choice in [decisions](../decisions.md). Link between them instead of copying tables.

Group ideas by the problem Shuai faces. Include dependency work only when it changes how Shuai plays, runs or measures a game. Keep installation steps, private accounts and machine-specific paths elsewhere.
