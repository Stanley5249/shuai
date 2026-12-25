# Lab UI

The lab should look like part of generals.io, so it follows these rules instead of inventing its own. The first eight come from version 31.4.6 of the site: its style sheet, its script, and screenshots of its lobby, options, game and replay pages.

## Rules

1. The map is the page. It lies on a flat dark ground, and nothing frames it.
2. Everything else is a white block with a hard teal shadow to the lower right. A block has no border, no rounded corner and no blur.
3. Blocks hold the edges of the window.
4. Teal means action. Teal text on white is a button. White text on teal is the choice that is on, or the main button of a dialog. Black text on white is information.
5. Players are colors. A name is white on the color that the player has on the map.
6. Labels are short and in title case, such as "Save Replay". A key is written in brackets above its label. Dialogs may use whole sentences.
7. The one typeface is Quicksand, in regular and bold. Size and weight make the hierarchy.
8. A range input has a thin gray track and a small rounded thumb.

The site also has rough edges. The lab leaves them out:

9. One place for one job. Everything that moves through time is in the bar at the bottom, and each fact is shown once.
10. A button says what it does next, such as "Pause" while the game plays.
11. A control that cannot be used is absent if nothing moves without it. In the bar it stays, at reduced strength.
12. Nothing that the user may read is faded. Players who are out keep their color, beside gray cells.
13. Blocks in a stack are equally wide. The site lets each end with its text.

## Parts

| Part | Look | Place in the lab |
| --- | --- | --- |
| Top-left HUD | Turn counter, Play/Replay state badge, and active role swatch | Top left corner |
| Button | 18px, 10px by 20px padding. The hover state is gray with a longer shadow | Left stack, dialogs |
| Tabs | 16px, joined, the choice in teal inside a white edge | Speeds, choices in the dialog |
| Key bar | Joined cells with a bold key over its label | Bottom replay bar |
| Slider | Range input with a teal thumb | Bottom replay bar |
| Leaderboard | White cells with 2px black gaps, Role column highlighting human seats | Top right corner |
| Sheet | Gray bar with a teal title, near-white body with centered text, gray bar with buttons. As tall as its content | New Game, Surrender confirm, over a dark backdrop |
| Error | Black text on light red | Above the form that caused it |

A turn on the site is two updates of the server. A dot after the number marks the second half, so "42." is update 85.

## What the lab adds

The lab does things that the site does not, so a few controls have no original. Each one uses a part from the table.

| Need | Control |
| --- | --- |
| See turn, mode and role at a glance | A top-left block showing the turn (matching generals.io), Play/Replay state badge, and your color swatch |
| Separate live Play from Replay | Live Play hides the timeline bar and uses official play key bindings (`Space` deselects, `Esc` confirms surrender, `Shift`+dir / `IJKL` moves selection). Replay shows the bottom bar and uses official replay bindings (`Space` autoplays, `ArrowLeft`/`ArrowRight` step 1, `Shift` steps 5 turns, `Ctrl` steps 1 round) |
| See how long a replay is, and scan it | The slider in the Replay bar |
| Continue from an earlier turn | "Play From Here" / "Resume Play" in Replay mode |
| Change who plays | Stable seat names and a Role column. In replay, On Resume shows who will take over. |
| Play long games of bots | A 25x tab after the site's 10x |
| See how Shuai reads a position | "Show Thoughts" puts teal over the tiles where Shuai expects the general, draws its best moves as teal arrows, and adds a "Win" column |
| Find keyboard shortcuts | Controls or `?` pauses the clock and shows the keys for the current mode |
| Start or open another game | "New Game", where the site has "Exit" |
| Keep a game | "Save Replay" |
| See who won | A block in the left stack beside "Watch Replay" |

In Replay mode, the top-left turn number is also the site's "Jump to turn" input. The map is in the middle of the window, or as near as the blocks beside it allow. The lab is made for wide windows, so it has no layout for phones.

Before adding a control, look for the site's own answer. If there is none, add a row to the table above that names the need. Without a need to name, leave the control out.

## Changing styles

The lab has three layers, and lint keeps them apart.

| Layer | Holds |
| --- | --- |
| `theme.css`, and `theme.ts` for the board | Every color, size and space, as the only raw values |
| `parts.css` | Each part, such as a button or a table, styled once with those values |
| Components | Where the parts go, without a look of their own |

Add new values to the theme and reuse parts across screens.
