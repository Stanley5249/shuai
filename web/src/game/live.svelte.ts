import type { Socket } from "socket.io-client";
import { SvelteMap } from "svelte/reactivity";
import * as cursors from "./cursor.ts";
import type { Attack, Cursor } from "./cursor.ts";
import type { Thoughts } from "./draw.ts";
import { advance } from "./frame.ts";
import type { Frame, GameUpdate } from "./frame.ts";

export type GameStart = {
  /** Which player this is, or `-1` for a spectator. */
  playerIndex: number;
  playerColors: number[];
  usernames: string[];
  replay_id: string;
};

/** A running game: its newest frame, and the moves of the player. */
export class Live {
  readonly start: GameStart;
  /** The player, or `undefined` for a spectator. */
  readonly player: number | undefined;
  frame = $state.raw<Frame>();
  cursor = $state.raw<Cursor>();
  /** The moves that the server has not taken yet. It is only for display. */
  queue = $state.raw<(Attack & { index: number })[]>([]);
  /** The last thoughts of each bot that shares them. */
  readonly thoughts = new SvelteMap<number, Thoughts>();
  #socket: Socket;
  #lastIndex = 0;

  constructor(socket: Socket, start: GameStart) {
    this.#socket = socket;
    this.start = start;
    this.player = start.playerIndex < 0 ? undefined : start.playerIndex;
  }

  get home(): number | undefined {
    const home = this.player === undefined ? undefined : this.frame?.generals[this.player];
    return home === -1 ? undefined : home;
  }

  update(update: GameUpdate) {
    const isFirst = !this.frame;
    this.frame = advance(this.frame, update);
    if (typeof update.attackIndex === "number") {
      const acked = update.attackIndex;
      this.queue = this.queue.filter(({ index }) => index > acked);
    }
    if (isFirst) this.selectHome();
  }

  selectHome() {
    this.cursor = this.home === undefined ? undefined : { tile: this.home, half: false };
  }

  deselect() {
    this.cursor = undefined;
  }

  toggleHalf() {
    if (this.cursor) this.cursor = { ...this.cursor, half: !this.cursor.half };
  }

  click(tile: number) {
    const action = this.#clicked(tile);
    if (action) this.#act(action);
  }

  /** Whether a click does more than drop the selection. */
  canClick(tile: number): boolean {
    const action = this.#clicked(tile);
    return (
      action?.attack !== undefined || action?.cursor?.tile === tile || this.cursor?.tile === tile
    );
  }

  #clicked(tile: number): cursors.Action | undefined {
    if (!this.frame || this.player === undefined) return undefined;
    const canSelect =
      this.frame.terrain[tile] === this.player || this.queue.some(({ end }) => end === tile);
    return cursors.click(this.frame, this.cursor, tile, canSelect);
  }

  /** Moves the army under the selection, or only the selection. */
  move(columns: number, rows: number, onlyCursor: boolean) {
    if (!this.frame || !this.cursor) return;
    const end = this.cursor.tile + columns + rows * this.frame.width;
    if (onlyCursor) this.cursor = cursors.step(this.frame, this.cursor, end);
    else this.#act(cursors.move(this.frame, this.cursor, end));
  }

  undo() {
    const last = this.queue.at(-1);
    if (!last) return;
    this.queue = this.queue.slice(0, -1);
    if (this.cursor?.tile === last.end) this.cursor = { tile: last.start, half: false };
    this.#socket.emit("undo_move");
  }

  clear() {
    const [first] = this.queue;
    if (!first) return;
    this.queue = [];
    this.cursor = { tile: first.start, half: false };
    this.#socket.emit("clear_moves");
  }

  surrender() {
    this.#socket.emit("surrender");
  }

  #act({ cursor, attack }: cursors.Action) {
    this.cursor = cursor;
    if (!attack) return;
    const index = ++this.#lastIndex;
    this.queue = [...this.queue, { ...attack, index }];
    this.#socket.emit("attack", attack.start, attack.end, attack.half, index);
  }
}
