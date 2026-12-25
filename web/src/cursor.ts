import { MOUNTAIN, neighbors } from "./board.ts";
import type { Attack, View } from "./sim.ts";

/** The tile the next move starts from, and who makes it. */
export type Cursor = {
  player: number;
  tile: number;
  /** Whether the next move takes half of the army. */
  half: boolean;
};

/** What a click or key does: the new selection, and the move it queues. */
export type Action = { cursor: Cursor | undefined; attack?: Attack };

/** Selects a tile, or queues a move to it if it is next to the selected one. */
export function click(view: View, cursor: Cursor | undefined, tile: number): Action {
  // As on the site: once for all of the army, again for half, again for nothing.
  if (cursor?.tile === tile) return { cursor: cursor.half ? undefined : { ...cursor, half: true } };
  if (cursor && neighbors(view, cursor.tile).includes(tile)) return move(view, cursor, tile);
  const player = commander(view, tile);
  return { cursor: player === undefined ? undefined : { player, tile, half: false } };
}

/** Queues a move and selects its target. */
export function move(view: View, cursor: Cursor, end: number): Action {
  if (!neighbors(view, cursor.tile).includes(end) || view.terrain[end] === MOUNTAIN) {
    return { cursor };
  }
  return {
    cursor: { ...cursor, tile: end, half: false },
    attack: { start: cursor.tile, end, half: cursor.half },
  };
}

/** Moves the selection without queuing a move (official Shift+WASD and IJKL). */
export function step(view: View, cursor: Cursor, end: number): Action {
  if (!neighbors(view, cursor.tile).includes(end) || view.terrain[end] === MOUNTAIN) {
    return { cursor };
  }
  return { cursor: { ...cursor, tile: end, half: false } };
}

/** Returns the selection after the newest move was undone. */
export function undo(view: View, cursor: Cursor): Cursor {
  const last = view.queues[cursor.player]?.at(-1);
  return last?.end === cursor.tile ? { ...cursor, tile: last.start, half: false } : cursor;
}

/** Returns the player without a bot who owns a tile, or will by its queued moves. */
function commander(view: View, tile: number): number | undefined {
  const owner = view.terrain[tile] ?? -1;
  if (view.players[owner] === null) return owner;
  const queued = view.queues.findIndex((queue) => queue.some(({ end }) => end === tile));
  return queued < 0 ? undefined : queued;
}
