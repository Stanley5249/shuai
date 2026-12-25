import { expect, test } from "bun:test";
import { EMPTY, MOUNTAIN } from "./board.ts";
import { click, move, step, undo } from "./cursor.ts";
import type { View } from "./sim.ts";
import { readStart } from "./start.ts";
import { formatTurn, parseTurn } from "./turn.ts";

/** Four columns and two rows. Player 0 has no bot, and moves from tile 1 to tile 2. */
const VIEW: View = {
  width: 4,
  height: 2,
  armies: [5, 3, 0, 40, 0, 0, 0, 3],
  terrain: [0, 0, EMPTY, EMPTY, EMPTY, MOUNTAIN, EMPTY, 1],
  cities: [3],
  generals: [0, 7],
  scores: [],
  turn: 9,
  end: 9,
  winning_team: null,
  teams: [1, 2],
  players: [null, "shuai"],
  queues: [[{ start: 1, end: 2, half: false }], []],
};
const at = (tile: number, half = false) => ({ player: 0, tile, half });

test.each([
  { name: "an own tile", from: undefined, tile: 0, action: { cursor: at(0) } },
  { name: "the end of a queued move", from: undefined, tile: 2, action: { cursor: at(2) } },
  { name: "a tile of a bot", from: undefined, tile: 7, action: { cursor: undefined } },
  { name: "the selected tile", from: at(0), tile: 0, action: { cursor: at(0, true) } },
  { name: "it a third time", from: at(0, true), tile: 0, action: { cursor: undefined } },
  {
    name: "a neighbor of half an army",
    from: at(0, true),
    tile: 4,
    action: { cursor: at(4), attack: { start: 0, end: 4, half: true } },
  },
])("clicks $name", ({ from, tile, action }) => {
  expect(click(VIEW, from, tile)).toEqual(action);
});

test.each([
  { name: "a mountain", from: 1, end: 5 },
  { name: "a tile that is not adjacent", from: 0, end: 2 },
  { name: "the next row past the edge", from: 3, end: 4 },
])("does not move into $name", ({ from, end }) => {
  expect(move(VIEW, at(from), end)).toEqual({ cursor: at(from) });
});

test("step moves the selection without queuing an attack", () => {
  expect(step(VIEW, at(0, true), 1)).toEqual({ cursor: at(1) });
  expect(step(VIEW, at(1), 5)).toEqual({ cursor: at(1) });
});

test("undo returns the selection only from the end of the undone move", () => {
  expect(undo(VIEW, at(2))).toEqual(at(1));
  expect(undo(VIEW, at(0))).toEqual(at(0));
});

test("an address names a replay or a game", () => {
  const read = (search: string) => readStart(search, () => 5);
  expect(read("?replay=abc")).toEqual({ replay: "abc" });
  expect(read("")).toEqual({
    id: "seed-5",
    map: { seed: 5 },
    players: [
      { name: "Seat A", team: 1, bot: null },
      { name: "Seat B", team: 2, bot: "shuai" },
    ],
  });
  expect(read("?player=shuai&team=3&player=human&team=1&seed=8&map=")).toEqual({
    id: "seed-8",
    map: { seed: 8 },
    players: [
      { name: "Seat A", team: 3, bot: "shuai" },
      { name: "Seat B", team: 1, bot: null },
    ],
  });
  expect(read("?map=A+B&seed=8")).toMatchObject({ map: { text: "A B" } });
});

test("a dot marks the second half of a turn", () => {
  expect([84, 85].map(formatTurn)).toEqual(["42", "42."]);
  expect(["42", " 42. ", "", "x", "4.5"].map(parseTurn)).toEqual([
    84,
    85,
    undefined,
    undefined,
    undefined,
  ]);
});
