import { expect, test } from "bun:test";
import { join } from "node:path";
import { Sim } from "./sim.ts";

const ROOT = join(import.meta.dir, "../..");

test("a seed names the same map as outside WebAssembly", async () => {
  const wasm = Bun.file(join(ROOT, "target/wasm32-unknown-unknown/release/shuai_sim_wasm.wasm"));
  const map = Bun.file(join(ROOT, "crates/shuai-sim/tests/fixtures/seed_7.txt"));
  const sim = new Sim(await WebAssembly.compile(await wasm.arrayBuffer()));
  const players = [1, 2].map((team) => ({ name: `Player ${team}`, team, bot: null }));
  const start = sim.create({ id: "test", map: { seed: 7 }, players });
  expect(start.map.trimEnd()).toBe((await map.text()).trimEnd());
});
