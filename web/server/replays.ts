import { mkdirSync, writeFileSync } from "node:fs";
import { readdir, stat } from "node:fs/promises";
import { join } from "node:path";

const EXTENSION = ".gior";
const LIVE_REPLAYS = "https://generalsio-replays-na.s3.amazonaws.com/";
const LISTED = 100;

/** The replay files in one directory, with those of the real server behind it. */
export class ReplayStore {
  readonly #directory: string;

  constructor(directory: string) {
    this.#directory = directory;
  }

  save(id: string, file: Uint8Array) {
    mkdirSync(this.#directory, { recursive: true });
    writeFileSync(join(this.#directory, id + EXTENSION), file);
  }

  /** Lists the newest local replays. */
  async list(): Promise<{ id: string; saved: number }[]> {
    // The directory appears with the first replay.
    const names = await readdir(this.#directory).catch(() => []);
    const files = await Promise.all(
      names
        .filter((name) => name.endsWith(EXTENSION))
        .map(async (name) => ({
          id: name.slice(0, -EXTENSION.length),
          saved: (await stat(join(this.#directory, name))).mtimeMs,
        })),
    );
    return files.toSorted((a, b) => b.saved - a.saved).slice(0, LISTED);
  }

  /** Reads a local replay, or else one of the real server. */
  async read(id: string): Promise<Response> {
    const missing = new Response("There is no replay with this ID.", { status: 404 });
    // Both servers use IDs of these characters, so no ID can name another path.
    if (!/^[\w-]+$/.test(id)) return missing;
    const file = Bun.file(join(this.#directory, id + EXTENSION));
    if (await file.exists()) return new Response(file);
    const live = await fetch(LIVE_REPLAYS + id + EXTENSION);
    return live.ok ? new Response(await live.bytes()) : missing;
  }
}
