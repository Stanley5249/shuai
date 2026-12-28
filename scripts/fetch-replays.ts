import { mkdir, rename, writeFile } from "node:fs/promises";
import { join } from "node:path";

type Entry = { id: string; started: number };
type Game = Entry & { type: string; ladder_id: string };

async function request(url: string) {
  for (let attempt = 0; ; attempt++) {
    const response = await fetch(url, { signal: AbortSignal.timeout(30000) });
    if (response.ok) return response;
    if (attempt === 3 || (response.status < 500 && response.status !== 429)) {
      throw new Error(`${url}: HTTP ${response.status}`);
    }
    await Bun.sleep(1000 * 2 ** attempt);
  }
}

async function recent(count: number) {
  const games = new Map<string, Entry>();
  const cutoff = Date.now();
  for (let offset = 0; games.size < count; offset += 200) {
    const response = await request(`https://generals.io/api/replays?count=200&offset=${offset}`);
    const page = (await response.json()) as Game[];
    if (!page.length) throw new Error("Not enough recent replays");
    for (const { type, ladder_id, id, started } of page) {
      if (started < cutoff - 30 * 86400000) throw new Error("Reached the 30-day limit");
      if (type === "1v1" && ladder_id === "duel" && started <= cutoff && /^[\w-]+$/.test(id)) {
        games.set(id, { id, started });
      }
    }
    await Bun.sleep(250);
  }
  return Array.from(games.values()).slice(0, count);
}

const [folder, size, training] = Bun.argv.slice(2);
const count = Number(size);
if (!training || !folder || !Number.isSafeInteger(count) || count < 1) {
  throw new Error("bun scripts/fetch-replays.ts <cache> <count> <training folder>");
}
const history = (await Bun.file(join(training, "index.json")).json()) as Entry[];
const cutoff = history.reduce((latest, game) => Math.max(latest, game.started), 0);
if (!Number.isSafeInteger(cutoff) || cutoff <= 0) throw new Error("Invalid training index");
await mkdir(folder, { recursive: true });
const index = join(folder, "index.json");
if (!(await Bun.file(index).exists())) {
  await writeFile(index, JSON.stringify(await recent(count)), { flag: "wx" });
}
const entries = (await Bun.file(index).json()) as Entry[];
if (entries.length !== count) throw new Error("Use a new folder for a new snapshot");
const games = entries.filter(({ started }) => started > cutoff);
if (!games.length) throw new Error("No games after the training cutoff");
for (let i = 0; i < games.length; i += 6) {
  await Promise.all(
    games.slice(i, i + 6).map(async ({ id }) => {
      if (!/^[\w-]+$/.test(id)) throw new Error("Invalid replay ID");
      const path = join(folder, id + ".gior");
      if (await Bun.file(path).exists()) return;
      const response = await request(`https://generalsio-replays-na.s3.amazonaws.com/${id}.gior`);
      const tmp = `${path}.partial.${process.pid}`;
      await writeFile(tmp, await response.bytes());
      await rename(tmp, path);
    }),
  );
  if (i % 600 === 0) console.log(i, "of", games.length);
}
