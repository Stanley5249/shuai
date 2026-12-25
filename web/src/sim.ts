export type Attack = { start: number; end: number; half: boolean };
export type Defeat = { player: number; killer: number | null };

export type Score = {
  i: number;
  color: number;
  total: number;
  tiles: number;
  dead: boolean;
  has_kill: boolean;
  neutralize_in?: number;
};

/** The game before its first turn. */
export type Start = { id: string; usernames: string[]; colors: number[]; map: string };

/** One turn of a game, as one player or as everyone sees it. */
export type View = {
  width: number;
  height: number;
  armies: number[];
  /** The owner of each tile, or a negative number from `board.ts`. */
  terrain: number[];
  cities: number[];
  /** Each player's general, or `null` out of sight. */
  generals: (number | null)[];
  scores: Score[];
  turn: number;
  /** How many turns the game has been played for. */
  end: number;
  winning_team: number | null;
  teams: number[];
  /** The bot that plays each player, or `null` if commands do. */
  players: (string | null)[];
  queues: Attack[][];
};

/** What the network thinks of a player's position. */
export type Thoughts = {
  /** The chance to win. */
  win: number;
  /** The chance of each tile to hold the opponent's general. */
  general: number[];
  /** The best moves with their chances. `null` is to make no move. */
  moves: { attack: Attack | null; chance: number }[];
};

export type NewGame = {
  id: string;
  map: { seed: number } | { text: string };
  players: { name: string; team: number; bot: string | null }[];
};

/** A `game_update` of the generals.io protocol. */
export type GameUpdate = {
  turn: number;
  attackIndex: number;
  generals: number[];
  map_diff: number[];
  cities_diff: number[];
  deserts_diff: number[];
  scores: Score[];
  rawVisible?: number[];
};

type Exports = {
  memory: WebAssembly.Memory;
  allocate: (length: number) => number;
  release: (start: number, length: number) => void;
  call: Handler;
  load_network: Handler;
};

type Handler = (start: number, length: number) => bigint;

/** One game on the Rust simulator. The crate `shuai-sim-wasm` documents each request. */
export class Sim {
  readonly #exports: Exports;

  /** Runs a compiled `shuai_sim_wasm.wasm`. A network adds the bot `shuai`. */
  constructor(module: WebAssembly.Module, network?: Uint8Array) {
    this.#exports = new WebAssembly.Instance(module).exports as Exports;
    if (network) this.#send(this.#exports.load_network, network);
  }

  create(game: NewGame): Start {
    return this.#ask({ type: "create", ...game }) as Start;
  }

  open(file: Uint8Array): Start {
    return this.#ask({ type: "open", file: [...file] }) as Start;
  }

  tick(): Defeat[] {
    return this.#ask({ type: "tick" }) as Defeat[];
  }

  seek(turn: number) {
    this.#ask({ type: "seek", turn });
  }

  branch() {
    this.#ask({ type: "branch" });
  }

  assign(player: number, bot: string | null) {
    this.#ask({ type: "assign", player, bot });
  }

  attack(player: number, attack: Attack & { index?: number }) {
    this.#ask({ type: "attack", player, ...attack });
  }

  command(type: "undo" | "clear" | "surrender" | "leave", player: number) {
    this.#ask({ type, player });
  }

  view(viewer?: number): View {
    return this.#ask({ type: "view", viewer: viewer ?? null }) as View;
  }

  think(player: number): Thoughts | null {
    return this.#ask({ type: "think", player }) as Thoughts | null;
  }

  updates(): { updates: GameUpdate[]; winning_team: number | null } {
    return this.#ask({ type: "updates" }) as { updates: GameUpdate[]; winning_team: number | null };
  }

  record(): Uint8Array<ArrayBuffer> {
    return Uint8Array.from(this.#ask({ type: "record" }) as number[]);
  }

  bots(): string[] {
    return this.#ask({ type: "bots" }) as string[];
  }

  #ask(request: object): unknown {
    return this.#send(this.#exports.call, new TextEncoder().encode(JSON.stringify(request)));
  }

  #send(handler: Handler, input: Uint8Array): unknown {
    const { memory, allocate, release } = this.#exports;
    const start = allocate(input.length);
    new Uint8Array(memory.buffer, start, input.length).set(input);
    const location = handler(start, input.length);
    const [replyStart, length] = [Number(location >> 32n), Number(location & 0xffffffffn)];
    const text = new TextDecoder().decode(new Uint8Array(memory.buffer, replyStart, length));
    release(replyStart, length);
    const reply = JSON.parse(text) as { ok?: unknown; error?: string };
    if (reply.error !== undefined) throw new Error(reply.error);
    return reply.ok;
  }
}
