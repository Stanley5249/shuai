import { expect, test } from "bun:test";
import { ReplayCursor } from "./replay.ts";

test("steps accumulate while the worker is busy and branching waits for the last seek", async () => {
  const cursor = new ReplayCursor();
  const shown: number[] = [];
  const show = (turn: number) => {
    shown.push(turn);
    return Promise.resolve();
  };
  const first = cursor.seek(11, show);
  const second = cursor.seek(cursor.position(10) + 1, show);
  const last = cursor.seek(cursor.position(10) + 1, show);
  expect(second).toBe(first);
  expect(cursor.pending).toBe(last);
  await cursor.pending;
  expect(shown).toEqual([11, 13]);
  expect(cursor.position(20)).toBe(20);
});

test("a rejected seek releases the cursor", async () => {
  const cursor = new ReplayCursor();
  await expect(cursor.seek(12, () => Promise.reject(new Error("stopped")))).rejects.toThrow(
    "stopped",
  );
  expect(cursor.pending).toBeUndefined();
  expect(cursor.position(10)).toBe(10);
});
