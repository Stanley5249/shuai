# The page

The local page uses Svelte 5 and Vite. The Rust server serves the built files. We checked the controls against the generals.io 31.4.6 browser build (asset tag 71630222), including both sides of a private match. The local client draws its own board, icons and overlays.

## Design constraints

Start with the map at 1434x769 CSS pixels and a device scale factor of 1.25. Compare the same state in the reference and the local page. Check which controls the player needs before adding one. Describe any deliberate difference [below](#differences-from-the-reference).

- Keep the map unframed on a dark background. Fog is a continuous #393939 field with thin black obstacle marks, whose question mark sits between the peaks. Icons are lines of about 1px on a 40px tile and grow with it. Black grid lines are two pixels of the screen at every zoom, as on the site. Thicker icons and bright grid lines compete with visible armies. Mountains are #acacac. Keep the colors of tiles in sight pure, and draw army counts above any tint in fog. Army counts are 12/32 of the tile, but never below 8px or above 18px, as on the site.
- Let [Board](../web/src/components/Board.svelte) reserve space for the turn, scores and dock. Fit the map in the remaining area. Drawing and picking must agree at fractional zoom. The canvas has one pixel for each pixel of the screen, and tiles and grid lines fill whole pixels. A change of turn, score, vote or point of view must not shift other controls.
- Give each container a layout rule. The result dialog sizes to its message and stacks its actions. The dock is one centered row under the map. Replay options open over the map and do not resize it. Avoid per-button offsets and utility classes that depend on the current text.
- Do not write what a control already shows. The turn stands alone at the top left, because the flag, the dock and the POV column tell the modes apart. The room names no state that its players and Force Start already show.
- White boxes are for controls and tables. Plain facts on the dark ground are white text, as on the site. Build strips from the cells of the leaderboard, which are square and white with 2px black lines between them. Strips touch the top corners. Teal text signals an action. White on teal marks an active choice or the main action of a dialog. Fill a cell with a player's color only in the scoreboard, as the site does. Elsewhere, a small square of the color stands beside the name.
- Use one frame for each dark screen without a map. [Front](../web/src/components/Front.svelte) has the name, one line of text, a column of controls and a place for what may grow. The menu, the room and a missing replay share it, so PLAY turns into Force Start without a jump.
- Show the same thing in the same way in a game and in a replay. [Board](../web/src/components/Board.svelte) owns the turn, scores and bot reports of both. A screen only adds its own keys.
- Center text and controls on the axis of their container, as the site does. A list of settings meets at one line, with names on its left and controls on its right.
- Give each screen one main action. It is a large button on the menu and in the room, the wide key of the dock, or the teal button of a dialog. Other actions are quiet. The control that leaves a screen is always at the top left.
- Keep labels short. Show replay shortcuts in tooltips and the Controls sheet. Use the [two Quicksand families](#type) for the interface and monospace for commands.

## Screens

| Screen | Address | What it shows |
| --- | --- | --- |
| Menu | `/` | The name, a username and PLAY. Round buttons at the top right open the games and the controls |
| Room | `/games/<room>` | Exit at the top left. The frame of the menu, with the link in place of the username and Start in place of PLAY. Two seats stand below, and each is a choice of You, Open or a bot. A guest in a seat is text. The line under the name says which bot loads or failed, and what the page waits for. Without bots to choose, it says how to add one |
| Game Starting | the same | The user's color, or the players for whoever watches. It stays until the board is there, so no wait looks like a freeze |
| Game | the same | The turn and a flag to surrender at the top left. The players and Bot Thoughts at the top right. Esc also asks to surrender |
| Games | `/replays` | One field for a player, ID or link, Open File, then running and saved games with their time, turns and players. The winner is bold |
| Replay | `/replays/<id>` | The turn and Exit at the top left. Back, Play, Next and the options with the current speed in the dock. At the end, Restart replaces Play |

[keys.ts](../web/src/keys.ts) defines the keyboard shortcuts for both the page and the Controls sheet.

## Play, watch and replay

The command line brings the bots and the page shows them. `shuai play` loads its bots, joins their room and only then opens the page there. If a server already runs, it prints the link instead. PLAY goes back to the last room, which is `shuai` in a new tab.

If a game already runs in the room, a newcomer watches it. A person in the lobby would be a third player, for whom our bots wait but against whom they do not play. After the game, Next Game follows the bots. Whoever gives the own seat to a bot, or leaves it open, watches. So nothing else has to say who watches. `?watch` in an address enters without a seat.

A bot that a person seated waits for Start, so there is time to choose both. The button says Force Start with the votes only if there is another person or a bot from another command.

In a private room, the first player waits without a start button. A second player makes Force Start available. Each player votes independently. A spectator has no vote, except to start two seated bots.

The result hides the dock and the Bot Thoughts switch but keeps their space, so closing the result does not move the map. The result takes focus so a held key cannot start another game. X or Escape closes the result. A player who lost to one of several opponents can keep watching, and the last message then names the winner. The final board stays open with Play Again and Watch Replay in the dock. Watch Replay opens another tab. Play Again takes just that client back to the room. Use the next lobby update for votes. If a player loses while the match continues, Keep Watching dismisses the defeat message.

Games lists the running games of this server first, as Now, and a click on one watches it. Click a saved game, type in the field, or choose a local file. The field filters the list by player and ID. Watch opens the only match. If nothing matches, Watch takes the text as an ID. A pasted link always opens its own ID. For an ID, the server looks locally first and asks generals.io if the file is missing. Only locally recorded bot reports are available.

Click names or checkboxes in a replay to choose whose sight is on the map. Several players show every tile that any of them sees, and the rest stays under fog. That is why all players together differ from no player, which shows the whole map. POV in the header clears the choice, or selects everyone if nobody is selected. P goes through each player in the original order, then all of them, then the whole map. The selection follows the players when the scores change. A defeated player sees the revealed board alone, but adds nothing to the sight of the others. The sole survivor sees the revealed board too. A city that replaced a general stays hidden until one of the selected players sees the city. Rewinding restores what was known at that update.

The last key of the dock shows the speed and opens Speed and Go to turn. A click anywhere else closes the options, and so does Escape, which otherwise leaves the replay. Go to turn pauses playback. Back, Next and the arrow keys move one update. With Ctrl, the arrow keys go to where a round begins, such as turn 0, 25 or 50. With Shift, they change the speed between 1x, 5x, 10x and 25x, and playback goes on. At the end, Restart plays from the beginning without opening a result dialog.

## Type

The [Quicksand files from Font Squirrel](https://www.fontsquirrel.com/fonts/quicksand) match the reference build byte for byte. Keep the [font license](../web/public/Quicksand-OFL.txt) with the page. The reference registers Regular and Bold as separate families. A score at weight 700 uses the browser's bold rendering of Regular. Registering Bold as weight 700 of the same family makes the scores too heavy.

| Part                                                    | Family         | CSS weight |
| ------------------------------------------------------- | -------------- | ---------- |
| Menu title, shortcut labels, result title and captor    | Quicksand-Bold | 700        |
| Turn, scores, replay keys, dialog messages and subtitle | Quicksand      | 700        |
| Buttons, strips and the username and turn fields        | Quicksand      | 700        |
| Status notes, shortcuts and replay details              | Quicksand      | 400        |

## Reference measurements

The reference captures use 1280x800 and 390x844 CSS pixels. The laptop check uses 1434x769 CSS pixels. Measure the element before its shadow. The reference buttons cast a 2px teal shadow on both axes. On hover their fill changes to #bbb and the shadow grows to 3px in 200ms.

| Part | Reference | Local page |
| --- | --- | --- |
| Name field | 354x38, 24px teal text | 354x44 |
| PLAY and secondary action | 174x58 and 174x37 | 354x58 and 354x42 |
| Round shortcut | 60x60, or 38x38 when narrow | Same |
| Force Start | 254x48 | 354x58 |
| Two-player scores | 350x107, bold 16px, 33px rows, 62px numbers | 400x107 with room for the Win column |
| Two-player scores, narrow | 250x64, bold 12px, 19px rows, 44px numbers | 290x72, 22px rows |
| POV checkbox | 13x13 | Same |
| Replay keys | 39px high | 48px high, for a thumb |

Local widths never exceed 94% of the window. The result dialog leaves the board at full brightness. The reference win is 240px wide, and the loss with a named opponent is about 363px wide. The message determines the width. The local dialog is between 280px and 400px wide. Its actions share one width in one column with a 10px gap.

## Parts

| Part | Look |
| --- | --- |
| Button | Bold teal text on white with a 3px teal shadow. The fill turns pale teal on hover. A pressed button moves onto its shadow |
| Quiet button | The same shape in the panel color, or white with a thin teal outline in a dialog |
| Strip | Cells in one row with black lines between them. The turn, tabs, dock and Bot Thoughts are strips. A chosen cell is teal |
| Field | White with teal text. An action on the field, such as Copy, is an icon at its right end |
| Side button | A round white button with a teal icon and a gray label at its left |
| Leaderboard | Player, Army and Land occupy white cells with 2px black gaps. Players who are out are faded. The color tells whose row it is, as on the site |
| List and sheet | A teal bar with a centered white title and an X at its right, over a near-white body |
| Popup and result | A centered title and message over the actions. The result has an X, and the popup needs an answer |
| Name | `shuai` as an outline of Quicksand Bold with a crown for the dot of the i. "shu" has a gray shadow, and "ai" has the teal shadow that the site puts under its whole name |
| Player in the room | A square of the player's color beside the name, as text on the ground. A white check on the square and a white name mean ready. Otherwise the name is gray. The user's own name is bold |
| Icon | One set in [Icon](../web/src/components/Icon.svelte), drawn on a 24px tile |

A turn on the site is two updates of the server. A dot after the number marks the second half, so "42." is update 85.

## What the page adds

| Need | Control |
| --- | --- |
| Choose who plays, also two bots | The seats of the room |
| See how a bot reads a position | Bot Thoughts, one switch under the scores, which adds the marks below and a Win column with the chance that each bot gives itself. Replays of games that a bot on this computer played have it too |
| Look through the eyes of players while watching | The POV column, which the site only has in replays and for one player at a time |
| Play long games of bots | The speed selector includes 25x |
| Review a specific decision | Go to a turn and press P to compare player views at that turn |
| Find a saved matchup | Filter the games returned by the local server by username or ID |

A bot compares moves with its network, or follows a plan that needs none: its opening, a forced capture of the general, or an emergency defense. Moves to compare are triangles that spread out. A plan is one large triangle, followed by dots along the path of its army. The map never shows both for one bot.

| Mark | Meaning |
| --- | --- |
| Teal tint in fog | The bot may expect the general of its opponent here. The likeliest tile of each bot has the strongest tint, and its three likeliest tiles show the percentage |
| Teal label on a tile in sight | The same guess, for the three likeliest tiles only. A tint would mix with the color of the owner. If several bots suspect a tile, it shows the guess closest to the best guess of its bot |
| Teal triangle on a border | The army may cross here. A larger triangle is more likely, and its shape stays the same |
| Hollow triangle | The bot would rather move half of the army. The chances of the full and the half move count together |
| Two bars on the crown | The bot may make no move. Taller bars are more likely |
| Gray triangle or bars | The network liked this move best, but the search chose another. The size is the chance that the network alone gave it. Only `rollout` searches |
| Dot on a border | The army of the plan crosses here after its next move. A smaller dot comes later. An army that comes back over a border has one dot there until it crosses |

The marks of the player's own moves are white, so they never look like a bot's.

| Mark | Meaning |
| --- | --- |
| White border with a glow | The selected army. "50%" replaces its count when half of it will move. The tiles that it can enter are 20% darker, except under fog |
| Small white arrow | A queued move, inside the tile that the army leaves. A hollow head moves half of the army |

The mouse shows a hand over a tile that a click would select or move to, and a closed hand while it drags the map. As on the site, it draws nothing on the board. Only the left button selects, moves and drags.

Chances under 2% are left out. [draw.ts](../web/src/game/draw.ts) draws the guesses under the army counts and the rest over them. To add a view, add the value to `Thoughts` in `shuai-net` and in `draw.ts`, then draw it there. A value that belongs to a player, such as the chance to win, is a column of the [Leaderboard](../web/src/components/Leaderboard.svelte) instead. Do not add a switch for each view.

Live play shows the latest report of each bot for two updates, because an older one says nothing about the current board. A defeated bot has no marks. Replay shows only reports for the current update. An opening often moves several armies. The map shows one path at a time and ends it where another army moves. A plan has no chance to win, so the Win column is empty. Older replays have no plans. The player of a game sees the reports of an opponent too, including moves that start under fog. The browser remembers the switch for every game and replay. The table keeps space for the Win column, so the switch moves nothing. A POV leaves only the marks of the selected players on the map. A prediction under fog is the bot's estimate. The board still hides the actual army there.

## Differences from the reference

| Area | Local choice |
| --- | --- |
| Contrast | Buttons use teal text on pale teal when hovered. |
| Menu and settings | Play goes straight to the local room. Games and Controls replace the account, social, tournament, leaderboard, shop and settings menus. No ads, chat, announcements or language switch. |
| Lobby | Show a local room link and the names of up to 16 players. Exit returns to the menu. Force Start shows the vote count. The two seats are a local addition, because the site has no bots to choose. A server without bots shows how to add one with `cargo shuai play custom --room=<name>` instead. Room options, team selection, host transfer, public rooms, custom maps and the map editor are outside this client. The site has a switch for spectators. Here, whoever has no seat watches. |
| Board | Use the local simulator's terrain, custom vector symbols and local player colors. The turn strip also holds Surrender or Exit. Your seat is marked "You". No rank column. The map fits between the controls. The Bot Thoughts switch sits below the scores in both live games and replays. Spectators can select a POV when the server supplies visibility. |
| Results | Show the local server's result and reason. Cap the width at 400px or 94% of the viewport, whichever is less. Long names wrap and short windows scroll inside the dialog. Spectators can go on with the next game. The client does not offer account actions or chat history. |
| Replay | A local file picker and filter replace profile history. POV reset, bot reports and 25x speed are local additions. The options hold less frequent actions. The options key shows the current speed. The spacebar button shows Play, Pause or Restart. There is no key to hide the controls, because they lie beside the map and cover nothing. There is no editing, GIF export, share action or map download. |
| Narrow windows | Move menu shortcuts above the title and put the map below the scores under 680px. Bot Thoughts moves above the dock. |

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

Then run `just review-web <folder>` with a folder outside Git. [The script](../web/tests/review.ts) starts a server with fast games and its own replay folder. Two browsers, one at the laptop size and one at the phone size, go through every screen and leave a picture of each. The server also restarts during a game. After that, both browsers click, type, resize and navigate at random. The script stops at the first broken rule and prints the last actions. Add a seed and a number of actions to try others. Different seeds can run at the same time.

1. Look at every picture beside the same screen of the site. Write down each fault before you fix the first one.
2. Fix the cause in `theme.css` or `parts.css` if other screens share it. Add a check to `layout.ts` for a fault that measurements can find, or a rule to `review.ts` for one that depends on the order of actions.
3. Run three or more new seeds.
4. Check by hand what the script cannot judge. Step backward across a capture in a replay of a real bot, and compare fog, army counts and reports with the selected player. Load a paused replay with an empty cache, because the canvas must repaint when the font arrives.

Keep reference recordings, private room links and player data outside Git. When reviewing screenshots, record the build, viewport and whether the server was real or simulated. A passing layout test alone cannot establish visual fidelity.
