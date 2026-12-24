import { mkdirSync, writeFileSync } from "node:fs";
import { readdir, stat } from "node:fs/promises";
import { join } from "node:path";
import type { ReplayGame, ReplaySummary } from "../src/protocol.ts";
import type { Sim } from "./sim.ts";

const EXTENSION = ".gior";
const LIVE_REPLAYS = "https://generalsio-replays-na.s3.amazonaws.com/";
const LISTED = 100;

/** The replay files of local games in one directory, with those of the real server behind it. */
export class ReplayStore {
  readonly #sim: Sim;
  readonly #directory: string;

  constructor(sim: Sim, directory: string) {
    this.#sim = sim;
    this.#directory = directory;
  }

  save(id: string, file: Uint8Array) {
    mkdirSync(this.#directory, { recursive: true });
    writeFileSync(join(this.#directory, id + EXTENSION), file);
  }

  /** Lists the newest replays. A file that is not a replay is left out. */
  async list(): Promise<ReplaySummary[]> {
    const names = await readdir(this.#directory).catch(() => []);
    const files = await Promise.all(
      names
        .filter((name) => name.endsWith(EXTENSION))
        .map(async (name) => {
          const { mtimeMs } = await stat(join(this.#directory, name));
          return { file: name.slice(0, -EXTENSION.length), saved: mtimeMs };
        }),
    );
    const newest = files.toSorted((a, b) => b.saved - a.saved).slice(0, LISTED);
    const summaries = await Promise.all(
      newest.map(async ({ file, saved }) => {
        try {
          return [{ file, saved, ...this.#sim.summary(await this.#read(file)) }];
        } catch (error) {
          console.warn(`cannot read replay ${file}:`, error);
          return [];
        }
      }),
    );
    return summaries.flat();
  }

  /** Opens a local replay, or else one of the real server. Returns `undefined` if neither exists. */
  async open(id: string): Promise<ReplayGame | undefined> {
    // Both servers use IDs of these characters, so no ID can name another path.
    if (!/^[\w-]+$/.test(id)) return undefined;
    if (await Bun.file(join(this.#directory, id + EXTENSION)).exists()) {
      return this.#sim.replay(await this.#read(id));
    }
    const response = await fetch(LIVE_REPLAYS + id + EXTENSION);
    return response.ok ? this.#sim.replay(await response.bytes()) : undefined;
  }

  async #read(id: string): Promise<Uint8Array> {
    return await Bun.file(join(this.#directory, id + EXTENSION)).bytes();
  }
}
