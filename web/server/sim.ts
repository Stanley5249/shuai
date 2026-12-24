import type { GameUpdate, ReplayGame } from "../src/protocol.ts";

const MODULE = new URL(
  "../../target/wasm32-unknown-unknown/release/shuai_sim_wasm.wasm",
  import.meta.url,
);

type Exports = {
  memory: WebAssembly.Memory;
  allocate: (length: number) => number;
  release: (start: number, length: number) => void;
  call: (start: number, length: number) => bigint;
};

export type Defeat = { player: number; killer: number | null };
export type Updates = { updates: GameUpdate[]; winning_team: number | null };

/** The Rust simulator. Its crate `shuai-sim-wasm` documents each request. */
export class Sim {
  readonly #exports: Exports;

  private constructor(exports: Exports) {
    this.#exports = exports;
  }

  static async load(): Promise<Sim> {
    const bytes = await Bun.file(MODULE).arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes);
    return new Sim(instance.exports as Exports);
  }

  create(teams: number[], bots: (string | null)[], speed: number): number {
    const seed = crypto.getRandomValues(new Uint32Array(1))[0];
    return this.#ask({ type: "create", teams, bots, speed, seed }) as number;
  }

  attack(
    game: number,
    player: number,
    attack: { start: number; end: number; half: boolean; index: number },
  ) {
    this.#ask({ type: "attack", game, player, ...attack });
  }

  command(type: "undo" | "clear" | "surrender" | "leave", game: number, player: number) {
    this.#ask({ type, game, player });
  }

  tick(game: number): Defeat[] {
    return this.#ask({ type: "tick", game }) as Defeat[];
  }

  updates(game: number): Updates {
    return this.#ask({ type: "updates", game }) as Updates;
  }

  record(game: number, id: string, usernames: string[]): Uint8Array<ArrayBuffer> {
    return Uint8Array.from(this.#ask({ type: "record", game, id, usernames }) as number[]);
  }

  drop(game: number) {
    this.#ask({ type: "drop", game });
  }

  summary(file: Uint8Array): { turns: number; ranking: string[] } {
    return this.#ask({ type: "summary", file: [...file] }) as { turns: number; ranking: string[] };
  }

  replay(file: Uint8Array): ReplayGame {
    return this.#ask({ type: "replay", file: [...file] }) as ReplayGame;
  }

  bots(): string[] {
    return this.#ask({ type: "bots" }) as string[];
  }

  #ask(request: object): unknown {
    const { memory, allocate, release, call } = this.#exports;
    const input = new TextEncoder().encode(JSON.stringify(request));
    const start = allocate(input.length);
    new Uint8Array(memory.buffer, start, input.length).set(input);
    const location = call(start, input.length);
    const [replyStart, length] = [Number(location >> 32n), Number(location & 0xffffffffn)];
    const text = new TextDecoder().decode(new Uint8Array(memory.buffer, replyStart, length));
    release(replyStart, length);
    const reply = JSON.parse(text) as { ok?: unknown; error?: string };
    if (reply.error !== undefined) throw new Error(reply.error);
    return reply.ok;
  }
}
