import * as cursors from "./cursor.ts";
import type { Action, Cursor } from "./cursor.ts";
import { ReplayCursor } from "./replay.ts";
import { SimWorker } from "./sim-worker.ts";
import type { Start, Thoughts, View } from "./sim.ts";
import { readStart, SHUAI, withSeed } from "./start.ts";

export type Mode = "play" | "replay";

function soleHuman(players: View["players"]): number | undefined {
  const first = players.indexOf(null);
  return first >= 0 && first === players.lastIndexOf(null) ? first : undefined;
}

const worker = new SimWorker();

/** The names of the loaded bots (only `shuai` when weights are available). */
export const bots = worker.bots();

/** One game on the page: explicit play/replay mode, POV fog, and human cursor. */
export class Lab {
  readonly start: Start;
  readonly bots: string[];
  view: View;
  mode = $state<Mode>("play");
  /** Whose fog the board shows, or `undefined` for omniscient view. */
  viewer = $state<number>();
  cursor = $state.raw<Cursor>();
  /** Whether the clock is advancing (live ticks in play mode, autoplay in replay mode). */
  playing = $state(false);
  /** Playback speed multiplier (1x = 2 ticks/sec, matching official generals.io). */
  speed = $state(1);
  /** What Shuai thinks of the shown position, fetched asynchronously off the UI thread. */
  thoughts = $state.raw<Thoughts & { player: number }>();
  #thinks = $state(false);
  #thoughtKey = "";
  #thoughtEpoch = 0;
  #ticking = false;
  #replay = new ReplayCursor();
  resuming = $state(false);
  error = $state<string>();

  fail = (reason: unknown) => {
    this.playing = false;
    this.error = reason instanceof Error ? reason.message : String(reason);
  };

  private constructor(start: Start, view: View, availableBots: string[], mode: Mode) {
    this.start = start;
    this.bots = availableBots;
    this.view = $state.raw(view);
    this.mode = mode;
    if (mode === "play") {
      this.viewer = soleHuman(view.players);
      this.selectHome();
      this.playing = !this.isOver;
    } else {
      this.viewer = undefined;
      this.playing = false;
    }
  }

  /** Starts the game or opens the replay that a page address names. */
  static async load(search: string): Promise<Lab> {
    const availableBots = await bots;
    const request = readStart(search, () => Math.floor(Math.random() * 1_000_000), availableBots);
    if ("replay" in request) {
      const response = await fetch(`/replays/${encodeURIComponent(request.replay)}`);
      if (!response.ok) throw new Error(await response.text());
      return Lab.open(await response.bytes());
    }
    if ("seed" in request.map) {
      // Reloading the page or sharing its address repeats a random map too.
      history.replaceState(null, "", withSeed(search, request.map.seed));
    }
    const viewer = soleHuman(request.players.map((player) => player.bot));
    const { start, view, bots: loadedBots } = await worker.create(request, viewer);
    return new Lab(start, view, loadedBots, "play");
  }

  /** Opens a replay file in replay mode. */
  static async open(file: Uint8Array): Promise<Lab> {
    const { start, view, bots: loadedBots } = await worker.open(file);
    return new Lab(start, view, loadedBots, "replay");
  }

  get isOver(): boolean {
    return this.view.winning_team !== null;
  }

  /** Whether the shown turn already has later recorded turns. */
  get isPast(): boolean {
    return this.view.turn < this.view.end;
  }

  /** The human seat controlled by keyboard/mouse commands, if any. */
  get human(): number | undefined {
    if (this.cursor) return this.cursor.player;
    const player = this.view.players.indexOf(null);
    return player < 0 ? undefined : player;
  }

  /** Human-readable role label for a player seat. */
  roleOf(player: number): string {
    const bot = this.view.players[player];
    if (bot === null) {
      const controlled = this.mode === "play" ? this.human : soleHuman(this.view.players);
      return controlled === player ? "You" : "Human";
    }
    return bot === SHUAI ? "Shuai" : (bot ?? "Bot");
  }

  /** Switches from live play to replay inspection without losing history. */
  enterReplay(turn?: number) {
    this.mode = "replay";
    this.playing = false;
    this.cursor = undefined;
    if (turn !== undefined) {
      this.seek(turn);
    } else {
      this.#syncThoughts();
    }
  }

  /** Branches if in the past and resumes live play from the shown turn. */
  async resumePlay() {
    if (this.mode !== "replay" || this.resuming) return;
    this.playing = false;
    this.resuming = true;
    try {
      await this.#replay.pending;
      if (this.isOver) return;
      const viewer = soleHuman(this.view.players) ?? this.viewer;
      const view = await worker.branch(viewer);
      if (view.winning_team !== null) {
        this.#applyView(view);
        return;
      }
      this.viewer = viewer;
      this.#applyView(view);
      this.mode = "play";
      this.selectHome();
      this.speed = 1;
      this.playing = true;
    } catch (reason) {
      this.fail(reason);
    } finally {
      this.resuming = false;
    }
  }

  /** Advances one turn off the UI thread. Overlapping calls are ignored so frames never pile up. */
  async tick() {
    if (this.#ticking || this.resuming || this.#replay.pending) return;
    if (this.mode === "replay" && !this.isPast) {
      this.playing = false;
      return;
    }
    if (this.isOver) {
      this.playing = false;
      return;
    }
    this.#ticking = true;
    try {
      const wasPast = this.view.turn < this.view.end;
      const view = await worker.tick(this.viewer);
      this.#applyView(view);
      const reachedEnd = wasPast && view.turn >= view.end && this.mode === "replay";
      if (view.winning_team !== null || reachedEnd) {
        this.playing = false;
      }
    } finally {
      this.#ticking = false;
    }
  }

  togglePlaying() {
    if (this.mode !== "replay" || this.resuming) return;
    if (!this.playing && this.#replay.position(this.view.turn) >= this.view.end) {
      this.seek(0);
    }
    this.playing = !this.playing;
  }

  seek(turn: number) {
    if (this.resuming) return;
    this.mode = "replay";
    this.playing = false;
    this.cursor = undefined;
    const target = Math.max(0, Math.min(turn, this.view.end));
    void this.#replay
      .seek(target, async (next) => {
        this.#applyView(await worker.seek(next, this.viewer));
      })
      .catch(this.fail);
  }

  step(turns: number) {
    if (this.mode !== "replay" || this.resuming) return;
    this.seek(this.#replay.position(this.view.turn) + turns);
  }

  async assign(player: number, bot: string | null) {
    const players = this.view.players.with(player, bot);
    const viewer = this.mode === "play" ? soleHuman(players) : this.viewer;
    const view = await worker.assign(player, bot, viewer);
    this.viewer = viewer;
    if (this.cursor?.player === player) this.cursor = undefined;
    this.#applyView(view);
    if (this.mode === "play" && bot === null) {
      this.speed = 1;
      if (!this.cursor) this.selectHome();
    }
  }

  async look(viewer: number | undefined) {
    this.viewer = viewer;
    const view = await worker.view(this.viewer);
    this.#applyView(view);
  }

  get thinks(): boolean {
    return this.#thinks;
  }

  /** Whether there is a network to ask. */
  get canThink(): boolean {
    return this.bots.includes(SHUAI) && this.start.usernames.length === 2;
  }

  /** Shows or hides what Shuai would think in place of the viewed player. */
  toggleThoughts() {
    this.#thinks = !this.#thinks;
    if (!this.#thinks) {
      this.thoughts = undefined;
      this.#thoughtKey = "";
      this.#thoughtEpoch++;
      return;
    }
    this.#syncThoughts();
  }

  click(tile: number) {
    this.#act((view) => cursors.click(view, this.cursor, tile));
  }

  move(columns: number, rows: number) {
    this.#withCursor((view, cursor) =>
      cursors.move(view, cursor, cursor.tile + columns + rows * view.width),
    );
  }

  stepCursor(columns: number, rows: number) {
    this.#withCursor((view, cursor) =>
      cursors.step(view, cursor, cursor.tile + columns + rows * view.width),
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
    if (player === undefined || this.mode !== "play" || this.isPast || this.isOver) return;
    if (type === "undo") {
      this.#withCursor((view, cursor) => ({ cursor: cursors.undo(view, cursor) }));
    }
    void worker
      .command(type, player, this.viewer)
      .then((view) => {
        this.#applyView(view);
        if (this.isOver) this.playing = false;
      })
      .catch(this.fail);
  }

  record(): Promise<Uint8Array<ArrayBuffer>> {
    return worker.record();
  }

  #withCursor(act: (view: View, cursor: Cursor) => Action) {
    const { cursor } = this;
    if (cursor) this.#act((view) => act(view, cursor));
  }

  /** Selects and queues only in live play mode. Cursor updates immediately without blocking. */
  #act(act: (view: View) => Action) {
    if (this.mode !== "play" || this.isPast || this.isOver) return;
    const { cursor, attack } = act(this.view);
    this.cursor = cursor;
    if (!cursor || !attack) return;
    void worker
      .attack(cursor.player, attack, this.viewer)
      .then((view) => {
        this.#applyView(view);
      })
      .catch(this.fail);
  }

  #applyView(view: View) {
    this.view = view;
    this.#syncThoughts();
  }

  #syncThoughts() {
    if (!this.#thinks || this.isOver) {
      this.thoughts = undefined;
      this.#thoughtKey = "";
      this.#thoughtEpoch++;
      return;
    }
    const player = this.viewer ?? this.human ?? 0;
    const key = `${this.view.turn}:${this.view.end}:${player}`;
    if (key === this.#thoughtKey) return;
    this.#thoughtKey = key;
    const epoch = ++this.#thoughtEpoch;
    void worker
      .think(player)
      .then((thoughts) => {
        if (epoch !== this.#thoughtEpoch || !this.#thinks) return;
        this.thoughts = thoughts ? { ...thoughts, player } : undefined;
      })
      .catch(this.fail);
  }
}
