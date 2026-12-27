# Investigating a game in the Lab

[Research index](README.md) | [Lab UI](../ui.md) | [Browser architecture](../architecture.md#lab)

A useful session starts with a question like "Why did it abandon this city?" A reader should be able to open the position, see only what the player knew, try a different move and replay both outcomes.

## What should be familiar?

**Answered.** Keep the map central, show the turn and active role at top left and distinguish Play from Replay. Group time controls at the bottom of Replay. Space deselects in Play and toggles playback in Replay. Preserve the current mode when a dialog closes. Display a second half-turn consistently so a screenshot can be matched to the recorded tick.

Use the existing visual language for new controls. Keep player colors, readable eliminated seats and the same keyboard and mouse behavior across views. The [design choices](../decisions.md#style-the-lab-without-a-component-library) favor shared styles and native controls. A separate dashboard, extra end screen and phone layout need a concrete use case before they return.

## Can another player reproduce a bad move?

**Open.** A shared position needs the map or seed, rules, seats, starting turn, checkpoint identity and relevant history. A link that names only Shuai silently changes meaning when the default weights change. Let a reader play against a particular checkpoint while keeping internal policy variants out of the ordinary player menu.

Test opening a text map, starting a seeded match, switching sides, surrendering and branching from the same saved tick. Keep player identity separate from the controller that takes over on resume. Use local Socket.IO adapters for external bots that cannot run in the browser. Check a forwarded session as well as a local one.

## Can a replay reconstruct the bot's memory?

**Open.** Replaying visible terrain alone loses the last sighting behind fog. Rebuild both observers from ordered views. Compare their predictions with the original game at a branch point. Include a move whose source was captured before execution. The bot may remember its intention while the replay contains only executed moves.

Compare a compact game replay with a decision log that includes passes, submitted orders, discarded moves and the final idle interval. Label missing history instead of guessing. A different action after branching may follow from lost memory or fresh randomness. Repeat with fixed seeds and the same model before blaming the policy.

## Can the board explain a decision without revealing the answer?

**Open.** Start with the existing general heatmap, move arrows and win estimate in [Show Thoughts](../ui.md#what-the-lab-adds). Add a comparison only if it answers a question. For a loop, show the last choices and target. For a search override, show the preferred move, the searched move and their estimated values. For fog, distinguish known terrain, remembered sightings and estimates.

Keep ground truth in a separate replay view. Check that toggling it never changes the player's decision. Test fast playback, scrubbing, large maps and resizing. Measure long frames around inference, view updates and drawing before moving work off the UI thread. Retain the local WebAssembly simulator unless a measured pause justifies another boundary.
