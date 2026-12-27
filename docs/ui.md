# The page

The page looks and works like generals.io, so it follows these rules instead of inventing its own. They come from version 31.4.6 of the site: its style sheet, its script, and screenshots of its menu, options, lobby, game and replay pages. It is not a copy. It leaves out what a local server does not need and adds what helps to understand a bot.

## Rules

1. The map is the page. It lies on a flat dark ground, and nothing frames it.
2. Everything else is a white block with a hard teal shadow to the lower right. A block has no border, no rounded corner and no blur.
3. Blocks hold the edges of the window.
4. Teal means action. Teal text on white is a button. White text on teal is the choice that is on, or the main button of a dialog. Black text on white is information.
5. Players are colors. A name is white on the color that the player has on the map.
6. Labels are short and in title case, such as "Watch Replay". A key is written in brackets above its label. Dialogs may use whole sentences.
7. The one typeface is Quicksand, in regular and bold. Size and weight make the hierarchy.
8. Nothing moves because a number grew, a bot joined or a message arrived.
9. While you play, the screen shows only the turn, the players and one button.

## Screens

| Screen | Address | What it shows |
| --- | --- | --- |
| Menu | `/` | The name, a username, Play and Watch Bots. Round buttons at the top right open the replays and the controls |
| Lobby | `/games/<room>` | Who waits, who is ready and Force Start. `?watch` joins as a spectator |
| Game | the same | The turn at the top left, the players at the top right. Esc asks to surrender |
| Replays | `/replays` | The games in the `replays` folder, a field for a replay ID or link, and Open File |
| Replay | `/replays/<id>` | Jump to turn and Exit at the left, speeds and keys at the bottom |

Play and Replay use the keys of the site. `keys.ts` lists each key once, for the page and for its Controls sheet.

## Parts

| Part | Look |
| --- | --- |
| Button | 18px teal text. The hover state is gray with a longer shadow |
| Side button | A round white button with a teal icon and a gray label at its left |
| Tabs | 16px, joined, the choice in teal |
| Key bar | Joined cells with a bold key over its label |
| Leaderboard | White cells with 2px black gaps: Player, Army and Land. Players who are out are faded |
| Sheet | Gray bar with a teal title, near-white body, gray bar with Exit. It fills most of the window |
| Popup | A short message or question with its buttons |

A turn on the site is two updates of the server. A dot after the number marks the second half, so "42." is update 85.

## What the page adds

| Need | Control |
| --- | --- |
| See how a bot reads a position | "Show Bot Thoughts" puts teal over the tiles where a bot expects the general, draws its best moves as teal arrows and shows its chance to win. Replays of games that a bot on this computer played have it too |
| Look through the eyes of a player while watching | The POV column, which the site only has in replays |
| Play long games of bots | A 25x tab after the site's 10x |

Before adding a control, look for the site's own answer. If there is none, add a row to the table above that names the need. Without a need to name, leave the control out.

## Changing styles

The page has three layers, and lint keeps them apart.

| Layer | Holds |
| --- | --- |
| `theme.css`, and `game/theme.ts` for the board | Every color, size and space, as the only raw values |
| `parts.css` | Each part, such as a button or a table, styled once with those values |
| Components | Where the parts go, without a look of their own |

Add new values to the theme and reuse parts across screens. `tests/layout.ts` opens every screen in widths from 320 to 1920 pixels. It fails if a part leaves the window, covers another part or moves without a reason.
