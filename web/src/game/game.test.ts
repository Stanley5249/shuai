import { expect, test } from "bun:test";
import { EMPTY, FOG, FOG_OBSTACLE, MOUNTAIN } from "./board.ts";
import { click, move, step } from "./cursor.ts";
import { advance, seenBy } from "./frame.ts";
import type { GameUpdate } from "./frame.ts";
import { formatTurn, parseTurn } from "./turn.ts";
import { readRoute } from "../route.ts";

/** Four columns and two rows. Player 0 owns the first two tiles, and player 1 the last. */
const FIRST: GameUpdate = {
  turn: 9,
  attackIndex: 0,
  generals: [0, 7],
  map_diff: [0, 18, 4, 2, 5, 3, 0, 40, 0, 0, 0, 3, 0, 0, EMPTY, EMPTY, EMPTY, MOUNTAIN, EMPTY, 1],
  cities_diff: [0, 1, 3],
  scores: [],
  rawVisible: [1, 1, 1, 2, 1, 1, 2, 2],
};
const FRAME = advance(undefined, FIRST);
const at = (tile: number, half = false) => ({ tile, half });

test.each([
  { name: "an own tile", from: undefined, tile: 0, owns: true, action: { cursor: at(0) } },
  { name: "a foreign tile", from: undefined, tile: 7, owns: false, action: { cursor: undefined } },
  { name: "the selected tile", from: at(0), tile: 0, owns: true, action: { cursor: at(0, true) } },
  {
    name: "it a third time",
    from: at(0, true),
    tile: 0,
    owns: true,
    action: { cursor: undefined },
  },
  {
    name: "a neighbor of half an army",
    from: at(0, true),
    tile: 4,
    owns: false,
    action: { cursor: at(4), attack: { start: 0, end: 4, half: true } },
  },
])("clicks $name", ({ from, tile, owns, action }) => {
  expect(click(FRAME, from, tile, owns)).toEqual(action);
});

test.each([
  { name: "a mountain", from: 1, end: 5 },
  { name: "a tile that is not adjacent", from: 0, end: 2 },
  { name: "the next row past the edge", from: 3, end: 4 },
])("does not move into $name", ({ from, end }) => {
  expect(move(FRAME, at(from), end)).toEqual({ cursor: at(from) });
  expect(step(FRAME, at(from), end)).toEqual(at(from));
});

test("an update changes only what it names", () => {
  const next = advance(FRAME, {
    ...FIRST,
    turn: 10,
    // Two armies of the first tile go to the second one.
    map_diff: [2, 2, 1, 7, 14],
    cities_diff: [1],
  });
  expect(next.armies).toEqual([1, 7, 0, 40, 0, 0, 0, 3]);
  expect(next.terrain).toEqual(FRAME.terrain);
  expect(next.cities).toEqual([3]);
});

test("fog hides what a player does not see", () => {
  const { armies, terrain, cities, generals } = seenBy(FRAME, 0);
  expect(armies).toEqual([5, 3, 0, 0, 0, 0, 0, 0]);
  expect(terrain).toEqual([0, 0, EMPTY, FOG_OBSTACLE, EMPTY, MOUNTAIN, FOG, FOG]);
  expect(cities).toEqual([]);
  expect(generals).toEqual([0, -1]);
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

test("null or omitted attackIndex preserves the previous acked index", () => {
  const after = advance(
    { ...FRAME, attackIndex: 7 },
    { ...FIRST, turn: 10, attackIndex: null, map_diff: [18], cities_diff: [1] },
  );
  expect(after.attackIndex).toBe(7);
  const omitted = advance(
    { ...FRAME, attackIndex: 9 },
    { ...FIRST, turn: 11, attackIndex: undefined, map_diff: [18], cities_diff: [1] },
  );
  expect(omitted.attackIndex).toBe(9);
});

test("readRoute handles malformed percent-encoding without throwing", () => {
  const route = readRoute({ pathname: "/replays/bad%2", searchParams: new URLSearchParams() });
  expect(route).toEqual({ name: "replay", id: "bad%2" });
});
