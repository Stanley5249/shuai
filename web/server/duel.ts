import { appendFile, mkdir } from "node:fs/promises";
import { join, resolve } from "node:path";
import type { Result } from "./match.ts";
import { DUEL_TURNS, LIVE_TIMING } from "./match.ts";
import { serve } from "./serve.ts";

function stop(child: Bun.Subprocess) {
  // Human.exe workers can outlive the host process.
  if (process.platform === "win32") {
    child.kill("SIGKILL");
    return;
  }
  try {
    process.kill(-child.pid, "SIGKILL");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ESRCH") throw error;
  }
}

async function play(commands: string[], seed: number, replays: string) {
  const players: [string, string] = [crypto.randomUUID(), crypto.randomUUID()];
  const room = crypto.randomUUID();
  const result = Promise.withResolvers<Result>();
  const server = await serve({
    port: Number(process.env["DUEL_PORT"] ?? 8080),
    replays,
    duel: { players, room, seed, finish: result.resolve, abort: result.reject },
  });
  const children: Bun.Subprocess[] = [];
  const deadline = LIVE_TIMING.preGame + LIVE_TIMING.turn * DUEL_TURNS + 90_000;
  const timeout = setTimeout(() => result.reject(new Error("Match timed out")), deadline);
  const interrupt = () => result.reject(new Error("Interrupted"));
  process.on("SIGINT", interrupt);
  process.on("SIGTERM", interrupt);
  try {
    for (const [seat, command] of commands.entries()) {
      const child = Bun.spawn([resolve(command)], {
        env: {
          PATH: process.env["PATH"],
          HOME: process.env["HOME"],
          HUMAN_DIR: process.env["HUMAN_DIR"],
          HUMAN_PYTHON: process.env["HUMAN_PYTHON"],
          SHUAI_NETWORK: process.env["SHUAI_NETWORK"],
          SHUAI_POLICY: process.env["SHUAI_POLICY"],
          SHUAI_BACKEND: process.env["SHUAI_BACKEND"],
          SHUAI_PYTHON: process.env["SHUAI_PYTHON"],
          SHUAI_SERVER: process.env["SHUAI_SERVER"],
          SHUAI_SEARCH_SIMS: process.env["SHUAI_SEARCH_SIMS"],
          SHUAI_SEARCH_BATCH: process.env["SHUAI_SEARCH_BATCH"],
          SHUAI_SEARCH_MS: process.env["SHUAI_SEARCH_MS"],
          SHUAI_SEARCH_STATIC: process.env["SHUAI_SEARCH_STATIC"],
          GENERALS_IO_ENDPOINT: server.url.origin,
          GENERALS_IO_ROOM: room,
          GENERALS_IO_USER_ID: players[seat],
        },
        detached: process.platform !== "win32",
        stdout: "ignore",
        stderr: "ignore",
      });
      children.push(child);
      void child.exited.then((code) =>
        result.reject(new Error(`Player ${seat + 1} exited before the result (${code})`)),
      );
    }
    return await result.promise;
  } finally {
    clearTimeout(timeout);
    process.off("SIGINT", interrupt);
    process.off("SIGTERM", interrupt);
    for (const child of children) stop(child);
    await Promise.all(children.map((child) => child.exited));
    await server.stop();
  }
}

const [first, second, folder, start, count] = Bun.argv.slice(2);
const seed = Number(start);
const pairs = Number(count);
if (
  !first ||
  !second ||
  !folder ||
  !Number.isSafeInteger(seed) ||
  seed < 2 ** 31 ||
  !Number.isSafeInteger(pairs) ||
  pairs < 1 ||
  seed + pairs > 2 ** 32
)
  throw new Error(
    "just duel <first executable> <second executable> <new folder> <first seed> <pairs>",
  );
const commands = [first, second];
const digest = async (path: string) =>
  new Bun.CryptoHasher("sha256").update(await Bun.file(path).bytes()).digest("hex");
const weights = process.env["SHUAI_NETWORK"];
if (!weights && commands.some((command) => /(^|[\\/])shuai(\.exe)?$/.test(command)))
  throw new Error("Set SHUAI_NETWORK explicitly for a duel");
const files = weights ? [...commands, weights] : commands;
const hashes = await Promise.all(files.map(digest));
const policy = process.env["SHUAI_POLICY"];
const backend = process.env["SHUAI_BACKEND"];
const searcher = process.env["SHUAI_SERVER"];
const search = {
  sims: process.env["SHUAI_SEARCH_SIMS"],
  batch: process.env["SHUAI_SEARCH_BATCH"],
  ms: process.env["SHUAI_SEARCH_MS"],
  static: process.env["SHUAI_SEARCH_STATIC"],
};
await mkdir(folder);
await Bun.write(
  join(folder, "run.json"),
  JSON.stringify({
    files,
    hashes,
    policy,
    backend,
    searcher,
    search,
    seed,
    pairs,
    timing: LIVE_TIMING,
  }),
);
for (let i = 0; i < pairs; i++) {
  for (const seat of [0, 1]) {
    const map = seed + i;
    const log = join(folder, "games.jsonl");
    try {
      for (const [index, file] of files.entries()) {
        if ((await digest(file)) !== hashes[index])
          throw new Error("Executable or weights changed during the run");
      }
      const result = await play(seat === 0 ? commands : commands.toReversed(), map, folder);
      if (result.attacks.includes(0)) throw new Error(`Inactive player in ${result.replay}`);
      const outcome = result.winner === null ? "draw" : result.winner === seat ? "win" : "loss";
      const line = JSON.stringify({ seed: map, seat, ...result, outcome });
      await appendFile(log, line + "\n");
      console.log(line);
    } catch (error) {
      await appendFile(
        log,
        JSON.stringify({ seed: map, seat, outcome: "invalid", error: String(error) }) + "\n",
      );
      throw error;
    }
  }
}
