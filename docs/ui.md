# The page

The local page uses Svelte 5 and Vite. The Rust server serves the built files. We checked the controls against the generals.io 31.4.6 browser build (asset tag 71630222), including both sides of a private match. The local client draws its own board, icons and overlays.

## Design constraints

Start with the map at 1434x769 CSS pixels and a device scale factor of 1.25. Compare the same state in the reference and the local page. Check which controls the player needs before adding one. Describe any deliberate difference [below](#differences-from-the-reference).

- Keep the map unframed on a dark background. Fog is a continuous #393939 field with thin black obstacle marks. Bright outlines and grid lines compete with visible armies. Mountains are #acacac. Draw army counts above any tint, so a bot's guess never hides one.
- Let [Board](../web/src/components/Board.svelte) reserve space for the turn, scores and controls. Fit the map in the remaining area. Drawing and picking must agree at fractional zoom. A change of score, vote or point of view must not shift other controls.
- Give each container a layout rule. The result dialog sizes to its message and stacks its actions. The playback bar reserves one row for three actions. On narrow screens, a menu opens over the map and does not resize it. Avoid per-button offsets and utility classes that depend on the current text.
- Keep the lobby to the invitation, roster, votes and exit, in one centered column. The roster uses the cells of the leaderboard, and a vote turns its cell teal. Show the bot command only while waiting. In a replay, leave the map clear until the viewer asks for analysis. Keep the same player selected when rankings change.
- Put white blocks against the top corners. Use square corners and a hard teal shadow. Teal text signals an action. White on teal marks an active choice or a dialog action. Player names use white text on their map color.
- Keep labels short. Show replay shortcuts in tooltips and the Controls sheet. Use the [two Quicksand families](#type) for the interface and monospace for commands.

## Screens

| Screen | Address | What it shows |
| --- | --- | --- |
| Menu | `/` | The name, a username, Play and Watch Bots. Round buttons at the top right open the replays and the controls |
| Lobby | `/games/<room>` | The room name, link, player names and the vote count on Force Start. `?watch` joins as a spectator |
| Game | the same | The turn at the top left, the players at the top right. Esc asks to surrender |
| Replays | `/replays` | Saved games, a player or ID filter, a field for an ID or link, and Open File |
| Replay | `/replays/<id>` | Replay beside the turn opens options. Esc exits. Back, Play or Pause, and Next sit below the board. At the end, Restart replaces Play. Bot reports sit under the scores on desktop |

[keys.ts](../web/src/keys.ts) defines the keyboard shortcuts for both the page and the Controls sheet.

## Play, watch and replay

In a private room, the first player waits without a start button. A second player makes Force Start available. Each player votes independently. A spectator has no vote.

The result hides bot reports and their toggle. It takes focus so a held key cannot start another game. X or Escape dismisses the result and restores the previous view. The final board stays open with Play Again and Exit. Watch Replay opens another tab. Play Again takes just that client back to the room. Use the next lobby update for votes. If a player loses while the match continues, Keep Watching dismisses the defeat message.

Open a saved game, paste a replay ID or link, or choose a local file. For an ID, the server looks locally first and asks generals.io if the file is missing. Only locally recorded bot reports are available.

Click a name or checkbox in a replay to see one player's fog. Click it again or click POV to see the whole map. P cycles through seats in their original order, then returns to the whole map. The selection follows the player when the scores change. A defeated player and the sole survivor see the revealed board. A city that replaced a general stays hidden from a surviving player until that player sees the city. Rewinding restores what was known at that update.

Click Replay beside the turn, marked with a chevron, for Speed, Jump to turn, step size, Bot Thoughts when available, Hide Controls and Exit. Jump pauses playback. Step by controls Back and Next. Move advances one update, Turn advances two and Round advances 50 (25 turns). Shift and Ctrl with the arrow keys keep their five-turn and 25-turn jumps. Hide Controls removes the playback controls and bot marks. Show restores the single row of playback buttons with the options closed. At the end, Restart plays from the beginning without opening a result dialog.

## Type

The [Quicksand files from Font Squirrel](https://www.fontsquirrel.com/fonts/quicksand) match the reference build byte for byte. Keep the [font license](../web/public/Quicksand-OFL.txt) with the page. The reference registers Regular and Bold as separate families. A score at weight 700 uses the browser's bold rendering of Regular. Registering Bold as weight 700 of the same family makes the scores too heavy.

| Part                                                    | Family         | CSS weight |
| ------------------------------------------------------- | -------------- | ---------- |
| Menu title, shortcut labels, result title and captor    | Quicksand-Bold | 700        |
| Turn, scores, replay keys, dialog messages and subtitle | Quicksand      | 700        |
| Play, Force Start and dialog buttons                    | Quicksand      | 400        |
| Username and jump fields                                | Quicksand      | 900        |

## Reference measurements

The reference captures use 1280x800 and 390x844 CSS pixels. The laptop check uses 1434x769 CSS pixels. Measure the element before its shadow. White buttons cast a 2px teal shadow on both axes. On hover the fill changes to #bbb and the shadow grows to 3px in 200ms without moving the hit area.

| Part | Desktop | Narrow portrait |
| --- | --- | --- |
| Name field | 354x38, 24px teal text | Same, capped at 94% of the width |
| PLAY and secondary action | 174x58 and 174x37 | Same |
| Round shortcut | 60x60 | 38x38 |
| Force Start | 254x48 | Same |
| Two-player scores | 350x107, bold 16px, 33px rows, 62px numbers | 250x64, bold 12px, 18px header, 19px rows and 44px numbers |
| POV checkbox | 13x13 | Same |
| Jump and its field | 200x46 and 40x25 | 180x30 and 32x20 |

The result dialog leaves the board at full brightness. Its close button sits at the top left. The reference win is 240px wide. The loss with a named opponent is about 363px wide. The message determines the width. Center Play Again, Watch Replay and Exit in one column with a 10px gap. Each button fits its label. Exit uses the larger button size.

## Parts

| Part | Look |
| --- | --- |
| Button | 18px teal text. The hover state is gray with a longer shadow |
| Side button | A round white button with a teal icon and a gray label at its left |
| Tabs | 16px, joined, the choice in teal |
| Key bar | One row of joined buttons with shortcuts in tooltips |
| Leaderboard | Player, Army and Land occupy white cells with 2px black gaps. Players who are out are faded |
| Sheet | Gray bar with a teal title, near-white body, gray bar with Exit. It fills most of the window |
| Popup | A short message or question with its buttons |

A turn on the site is two updates of the server. A dot after the number marks the second half, so "42." is update 85.

## What the page adds

| Need | Control |
| --- | --- |
| See how a bot reads a position | "Show Bot Thoughts" marks likely general locations in teal, shows percentages only on tiles without army counts, draws its best moves as teal arrows with a white edge and shows its chance to win. Replays of games that a bot on this computer played have it too |
| Look through the eyes of a player while watching | The POV column, which the site only has in replays |
| Play long games of bots | The speed selector includes 25x |
| Review a specific decision | Enter a turn and press P to compare player views at that turn |
| Find a saved matchup | Filter the games returned by the local server by username or ID |

Live play shows the latest report from each reporting bot. Replay shows only reports for the current update. Choosing a POV filters the win estimates, moves and general predictions together. A prediction under fog is the bot's estimate. The board still hides the actual army there.

## Differences from the reference

| Area | Local choice |
| --- | --- |
| Contrast | Buttons use darker teal text on gray when hovered. |
| Menu and settings | Play and Watch Bots go straight to the local room. Replays and Controls replace the account, social, tournament, leaderboard, shop and settings menus. No ads, chat, announcements or language switch. |
| Lobby | Show a local room link and colored names. You marks your own name. Each player has a Voted or Waiting label. Leave Room returns to the menu. Force Start shows the vote count. While waiting for another player, the lobby shows how to add a bot. Run `shuai join <weights>` for the default room or add `--room <name>`. Room options, team selection, host transfer, public rooms, custom maps and the map editor are outside this client. Spectators enter through Watch Bots. |
| Board | Use the local simulator's terrain, custom vector symbols and local player colors. The turn block names the mode. Your seat is marked "You". No rank column. The map fits between the controls. Bot reports sit below the scores in both live games and replays. Spectators can select a POV when the server supplies visibility. |
| Results | Show the local server's result and reason. Cap the width at 400px or 94% of the viewport, whichever is less. Long names wrap and short windows scroll inside the dialog. Spectators can watch the next game. The client does not offer account actions or chat history. |
| Replay | A local file picker and filter replace profile history. POV reset, bot reports and 25x speed are local additions. Replay opens less frequent actions. Bot reports start off for each replay, independent of live settings. Selectors show the current speed and step size. The spacebar button shows Play, Pause or Restart. There is no editing, GIF export, share action or map download. |
| Narrow windows | Move menu shortcuts above the title, put the map below the scores under 680px and shorten the playback bar. Color swatches identify bots when names do not fit. |

When adding a control, check how the site handles the same task. Document the need for any local addition under "What the page adds".

## Changing styles

The page has three layers, and lint keeps them apart.

| Layer | Holds |
| --- | --- |
| `theme.css`, and `game/theme.ts` for the board | Every color, size and space, as the only raw values |
| `parts.css` | Each part, such as a button or a table, styled once with those values |
| Components | Where the parts go, without a look of their own |

## Review a change

Run `just test-web` from the repository root. [Unit tests](../web/src/game/game.test.ts) cover fog, replay checkpoints and bot reports. The [Chromium test](../web/tests/layout.ts) builds the page in memory and simulates the server. It checks the laptop viewport and every tenth width from 320 to 1920 pixels. Use `just dev` for a local game.

1. Check the lobby alone, with a second player and as a spectator. Vote twice and verify the count and seat positions.
2. End a game. Check the win, a short loss and a long player name. Confirm that Escape leaves the board open and Watch Replay opens a separate tab. Rejoin both clients and check that votes reset.
3. Open a replay with reports. Cycle through both players and the full map with P. Step backward across a capture. Fog, army counts and reports must agree with the selected player at that update.
4. Check a paused replay on a cold load. The canvas must repaint when the font arrives. Look for a shifting map, clipped names, stale reports and shortcuts that fire while typing.

Keep reference recordings, private room links and player data outside Git. When reviewing screenshots, record the build, viewport and whether the server was real or simulated. A passing layout test alone cannot establish visual fidelity.
