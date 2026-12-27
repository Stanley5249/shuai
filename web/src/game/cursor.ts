import { MOUNTAIN, neighbors } from "./board.ts";
import type { Frame } from "./frame.ts";

export type Attack = { start: number; end: number; half: boolean };

/** The tile the next move starts from. */
export type Cursor = {
  tile: number;
  /** Whether the next move takes half of the army. */
  half: boolean;
};

/** What a click or key does: the new selection, and the move it queues. */
export type Action = { cursor: Cursor | undefined; attack?: Attack };

/** Selects a tile, or queues a move to it if it is next to the selected one. */
export function click(
  frame: Frame,
  cursor: Cursor | undefined,
  tile: number,
  canSelect: boolean,
): Action {
  // As on the site: once for all of the army, again for half, again for nothing.
  if (cursor?.tile === tile) return { cursor: cursor.half ? undefined : { tile, half: true } };
  if (cursor && neighbors(frame, cursor.tile).includes(tile)) return move(frame, cursor, tile);
  return { cursor: canSelect ? { tile, half: false } : undefined };
}

/** Queues a move and selects its target. */
export function move(frame: Frame, cursor: Cursor, end: number): Action {
  const next = step(frame, cursor, end);
  if (next === cursor) return { cursor };
  return { cursor: next, attack: { start: cursor.tile, end, half: cursor.half } };
}

/** Moves the selection without queuing a move. */
export function step(frame: Frame, cursor: Cursor, end: number): Cursor {
  const isOpen = neighbors(frame, cursor.tile).includes(end) && frame.terrain[end] !== MOUNTAIN;
  return isOpen ? { tile: end, half: false } : cursor;
}
