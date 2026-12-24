import moduleUrl from "../../target/wasm32-unknown-unknown/release/shuai_sim_wasm.wasm?url";
import * as cursors from "./cursor.ts";
import type { Action, Cursor } from "./cursor.ts";
import { Sim } from "./sim.ts";
import type { Start, View } from "./sim.ts";
import { readStart, withSeed } from "./start.ts";

const compiled = WebAssembly.compileStreaming(fetch(moduleUrl));

/** The names of the simulator's bots. */
export const bots = compiled.then((module) => new Sim(module).bots());

/** The updates of 25 turns, after which every tile grows. */
const ROUND = 50;

/** One game on the page: the shown turn, who looks at it, and the user's selection. */
export class Lab {
  readonly start: Start;
  readonly bots: string[];
  view: View;
  /** Whose fog the board shows, or `undefined` for none. */
  viewer = $state<number>();
  cursor = $state.raw<Cursor>();
  playing = $state(false);
  /** Whether a step is a round of 25 turns instead of one update. */
  byRound = $state(false);
  /** Whether the game was won just now, instead of in the past. */
  finished = $state(false);
  readonly #sim: Sim;

  private constructor(sim: Sim, start: Start) {
    this.#sim = sim;
    this.start = start;
    this.bots = sim.bots();
    this.view = $state.raw(sim.view());
    if (this.view.end > 0) return;
    const humans = this.view.players.flatMap((bot, player) => (bot === null ? [player] : []));
    if (humans.length === 1) this.look(humans[0]);
    this.selectHome();
  }

  /** Starts the game or opens the replay that a page address names. */
  static async load(search: string): Promise<Lab> {
    const request = readStart(search, () => Math.floor(Math.random() * 1_000_000));
    if ("replay" in request) {
      const response = await fetch(`/replays/${encodeURIComponent(request.replay)}`);
      if (!response.ok) throw new Error(await response.text());
      return Lab.open(await response.bytes());
    }
    if ("seed" in request.map) {
      // Reloading the page or sharing its address repeats a random map too.
      history.replaceState(null, "", withSeed(search, request.map.seed));
    }
    const sim = new Sim(await compiled);
    return new Lab(sim, sim.create(request));
  }

  /** Opens a replay file. */
  static async open(file: Uint8Array): Promise<Lab> {
    const sim = new Sim(await compiled);
    return new Lab(sim, sim.open(file));
  }

  get isOver(): boolean {
    return this.view.winning_team !== null;
  }

  /** Whether the shown turn has a next one already. */
  get isPast(): boolean {
    return this.view.turn < this.view.end;
  }

  /** The player that commands without a selection are for. */
  get human(): number | undefined {
    if (this.cursor) return this.cursor.player;
    const player = this.view.players.indexOf(null);
    return player < 0 ? undefined : player;
  }

  /** Plays one turn, and stops at the end of what was played before. */
  tick() {
    const { isPast } = this;
    this.#play(() => this.#sim.tick());
    if (this.isOver || (isPast && !this.isPast)) this.playing = false;
  }

  togglePlaying() {
    if (!this.playing && this.isOver) this.seek(0);
    this.playing = !this.playing;
  }

  seek(turn: number) {
    this.playing = false;
    this.cursor = undefined;
    this.#sim.seek(Math.max(turn, 0));
    this.#refresh();
  }

  /** Goes one step back or forward. A step does not cross the end of what was played before. */
  step(direction: number) {
    const { isPast, view } = this;
    const turns = this.byRound ? ROUND : 1;
    if (direction < 0) {
      this.seek(view.turn - turns);
      return;
    }
    this.playing = false;
    const target = isPast ? Math.min(view.turn + turns, view.end) : view.turn + turns;
    while (this.view.turn < target && !this.isOver) this.tick();
  }

  /** Continues from the shown turn and forgets the ones after it. */
  branch() {
    this.#sim.branch();
    this.#refresh();
    this.selectHome();
  }

  assign(player: number, bot: string | null) {
    this.#sim.assign(player, bot);
    if (this.cursor?.player === player) this.cursor = undefined;
    this.#refresh();
  }

  look(viewer: number | undefined) {
    this.viewer = viewer;
    this.#refresh();
  }

  click(tile: number) {
    this.#act((view) => cursors.click(view, this.cursor, tile));
  }

  move(columns: number, rows: number) {
    this.#withCursor((view, cursor) =>
      cursors.move(view, cursor, cursor.tile + columns + rows * view.width),
    );
  }

  toggleHalf() {
    this.#withCursor((_view, cursor) => ({ cursor: { ...cursor, half: !cursor.half } }));
  }

  selectHome(): number | undefined {
    const player = this.human;
    const tile = player === undefined ? undefined : this.view.generals[player];
    if (player === undefined || typeof tile !== "number") return undefined;
    this.#act(() => ({ cursor: { player, tile, half: false } }));
    return tile;
  }

  command(type: "undo" | "clear" | "surrender") {
    const player = this.human;
    if (player === undefined || this.isPast) return;
    if (type === "undo") {
      this.#withCursor((view, cursor) => ({ cursor: cursors.undo(view, cursor) }));
    }
    this.#play(() => this.#sim.command(type, player));
  }

  record(): Uint8Array<ArrayBuffer> {
    return this.#sim.record();
  }

  /** Does what may end the game, and notices when it does. */
  #play(act: () => void) {
    const wasOpen = !this.isPast && !this.isOver;
    act();
    this.#refresh();
    this.finished = wasOpen && this.isOver;
  }

  #withCursor(act: (view: View, cursor: Cursor) => Action) {
    const { cursor } = this;
    if (cursor) this.#act((view) => act(view, cursor));
  }

  /** Selects and queues only on the last turn, because the ones before it are decided. */
  #act(act: (view: View) => Action) {
    if (this.isPast || this.isOver) return;
    const { cursor, attack } = act(this.view);
    this.cursor = cursor;
    if (!cursor || !attack) return;
    this.#sim.attack(cursor.player, attack);
    this.#refresh();
  }

  #refresh() {
    this.view = this.#sim.view(this.viewer);
  }
}
