# Investigating a game on the page

[Research index](README.md) | [UI guide](../ui.md) | [Server and page](../architecture.md#server-and-page)

A useful session starts with a question like "Why did it abandon this city?" A reader should be able to open the position, see only what the player knew and compare it with what happened. Trying a different move from there needs a new design, because the page [became a client](../decisions.md#make-every-player-a-client).

## What should be familiar?

**Answered.** The menus, controls, leaderboard and keys follow generals.io, and Play and Replay are different screens. Space deselects in Play and toggles playback in Replay. A dot after the turn marks its second half, so a screenshot can be matched to the recorded tick.

Use the [existing parts](../ui.md#parts) for new controls. The [design choices](../decisions.md#style-the-page-without-a-component-library) favor shared styles and native controls. A new control needs a concrete use case.

## Can another player reproduce a bad move?

**Open.** A shared position needs the map or seed, rules, seats, starting turn, checkpoint identity and relevant history. `shuai play <weights> --seed <seed>` starts the same map against a particular checkpoint, but only from its first turn.

A server could start a game from a turn of a replay. It would first show each bot every view up to that turn. Keep player identity separate from the controller that takes over.

## Can a replay reconstruct the bot's memory?

**Open.** Replaying visible terrain alone loses the last sighting behind fog. Rebuild both observers from ordered views. Compare their predictions with the original game at a branch point. Include a move whose source was captured before execution. The bot may remember its intention while the replay contains only executed moves.

Compare a compact game replay with a decision log that includes passes, submitted orders, discarded moves and the final idle interval. Label missing history instead of guessing. A different action after branching may follow from lost memory or fresh randomness. Repeat with fixed seeds and the same model before blaming the policy.

## Can the board explain a decision without revealing the answer?

**Open.** Start with the existing general heatmap, move arrows and win estimate in [Show Bot Thoughts](../ui.md#what-the-page-adds). Add a comparison only if it answers a question. For a loop, show the last choices and target. For a search override, show the preferred move, the searched move and their estimated values. For fog, distinguish known terrain, remembered sightings and estimates.

Keep ground truth in a separate replay view. Check that toggling it never changes the player's decision. Test fast playback, scrubbing, large maps and resizing. Measure long frames around inference, view updates and drawing.
