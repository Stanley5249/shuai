import { expect, test } from "bun:test";
import { applyDiff, BoardReader, EMPTY, FOG, FOG_OBSTACLE, hideFrom, MOUNTAIN } from "./board.ts";
import type { Board } from "./board.ts";
import { clear, confirm, move, NO_ORDERS, select, toggleHalf, undo } from "./orders.ts";

const BOARD: Board = {
  width: 4,
  height: 2,
  armies: [5, 1, 0, 40, 0, 0, 0, 3],
  terrain: [0, 0, EMPTY, EMPTY, EMPTY, MOUNTAIN, EMPTY, 1],
  cities: new Set([3]),
  generals: [0, 7],
};

test.each<{ old: number[]; diff: number[]; next: number[] }>([
  { old: [], diff: [0, 3, 1, 2, 3], next: [1, 2, 3] },
  { old: [1, 2, 3], diff: [3], next: [1, 2, 3] },
  { old: [1, 2, 3], diff: [1, 1, 9, 1], next: [1, 9, 3] },
  { old: [1, 2, 3], diff: [2, 1, 7], next: [1, 2, 7] },
])("applies $diff", ({ old, diff, next }) => {
  expect(applyDiff(old, diff)).toEqual(next);
});

test("reads a board from updates", () => {
  const reader = new BoardReader();
  const rest = { attackIndex: 0, deserts_diff: [0, 0], scores: [], generals: [0] };
  reader.read({ ...rest, turn: 1, map_diff: [0, 6, 2, 1, 1, 0, 0, -1], cities_diff: [0, 1, 1] });
  const board = reader.read({ ...rest, turn: 2, map_diff: [2, 1, 2, 3], cities_diff: [1] });
  expect(board.armies).toEqual([2, 0]);
  expect(board.terrain).toEqual([0, EMPTY]);
  expect([...board.cities]).toEqual([1]);
});

test("hides what a team cannot see, without wrapping around the edges", () => {
  const hidden = hideFrom(BOARD, 1, [1, 2]);
  expect(hidden.terrain).toEqual([0, 0, EMPTY, FOG_OBSTACLE, EMPTY, MOUNTAIN, EMPTY, FOG]);
  expect(hidden.armies[3]).toBe(0);
  expect(hidden.cities.size).toBe(0);
  expect(hidden.generals).toEqual([0, -1]);
});

test("queues moves along the selection", () => {
  let orders = move(toggleHalf(select(NO_ORDERS, 0)), BOARD, 1);
  orders = move(orders, BOARD, 2);
  expect(orders.queue).toEqual([
    { start: 0, end: 1, half: true, index: 1 },
    { start: 1, end: 2, half: false, index: 2 },
  ]);
  expect(orders.selected).toBe(2);
  expect(undo(orders)).toMatchObject({ selected: 1, queue: [{ index: 1 }], nextIndex: 3 });
  expect(clear(orders)).toMatchObject({ selected: 0, queue: [], nextIndex: 3 });
  expect(confirm(orders, 1).queue).toEqual([{ start: 1, end: 2, half: false, index: 2 }]);
});

test.each([
  { name: "a mountain", from: 1, end: 5 },
  { name: "a tile that is not adjacent", from: 0, end: 2 },
  { name: "the next row past the edge", from: 3, end: 4 },
])("does not queue a move into $name", ({ from, end }) => {
  const orders = select(NO_ORDERS, from);
  expect(move(orders, BOARD, end)).toBe(orders);
});
