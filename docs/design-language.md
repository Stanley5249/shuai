# Design language of generals.io

The lab should look like part of generals.io, so it follows these rules instead of inventing its own. They come from version 31.4.6 of the site: its style sheet, its script, and screenshots of its lobby, options, game and replay pages.

## Rules

1. The map is the page. It lies on a flat dark ground, and nothing frames it.
2. Everything else is a white block with a hard teal shadow to the lower right. A block has no border, no rounded corner and no blur.
3. Blocks hold the edges of the window. Blocks in a stack are as wide as their own text, so the right side of a stack is ragged.
4. Teal means action. Teal text on white is a button. White text on teal is the choice that is on, or the main button of a dialog. Black text on white is information.
5. A button that switches something changes its words and turns teal, such as "Step by Turn" and "Step by Round".
6. A control that cannot be used is absent. Only a member of a joined bar stays, at half strength, because the bar would change shape.
7. Players are colors. A name is white on the color that the player has on the map.
8. Numbers do the work. The site moves through a replay by turn number and by key. It has no timeline to drag.
9. Labels are short and in title case, such as "Save Replay". A key is written in brackets above its label. Dialogs may use whole sentences.
10. The one typeface is Quicksand, in regular and bold. Size and weight make the hierarchy.

## Parts

| Part | Look | Place on the site |
| --- | --- | --- |
| Turn counter | 18px black text, 5px padding | Top left corner |
| Turn jump | "Jump to turn:", a 40px input that shows the current turn, and an arrow | Below the turn counter |
| Button | 18px, 8px by 20px padding. The hover state is gray with a longer shadow | Left stack, dialogs |
| Tabs | 16px, joined, the choice in teal | Speeds, sources in a dialog |
| Key bar | Joined cells with a bold key over its label | Bottom center |
| Leaderboard | White cells with 2px black gaps. Dead players at 40% | Top right corner |
| Sheet | Gray bar with a teal title, near-white body with centered text, gray bar with buttons | Options, over a dark backdrop |
| Alert | Near-white block with a bold title, one sentence, and buttons in one column | Center, when a game ends |
| Error | Black text on light red | Above the form that caused it |

A turn on the site is two updates of the server. A dot after the number marks the second half, so "42." is update 85.

## What the lab adds

The lab does things that the site does not, so a few controls have no original. Each one uses a part from the table.

| Need | Control |
| --- | --- |
| Change who plays | A "Played By" column in the leaderboard |
| Continue from an earlier turn | "Branch Here" at the end of the left stack, only on an earlier turn. The site has "Edit" there |
| Play long games of bots | A 25x tab after the site's 10x |
| Start or open another game | "New Game", where the site has "Exit" |
| Keep a game | "Save Replay" |

The lab differs from the site in two ways on purpose. The map starts in the space between the blocks, while the site lets them cover it. "Surrender" does not ask for confirmation, because going back and branching undoes it.

Before adding a control, look for the site's own answer. If there is none, add a row to the table above that names the need. Without a need to name, leave the control out.
