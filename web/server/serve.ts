import { Server as Engine } from "@socket.io/bun-engine";
import { Server } from "socket.io";
import { LIVE_TIMING } from "./match.ts";
import type { Duel, SocketData, Timing } from "./match.ts";
import type { ClientEvents, ServerEvents } from "./protocol.ts";
import { ReplayStore } from "./replays.ts";
import { Rooms } from "./rooms.ts";

const MODULE = new URL(
  "../../target/wasm32-unknown-unknown/release/shuai_sim_wasm.wasm",
  import.meta.url,
);

type Settings = {
  port: number;
  replays: string;
  /** The file with the network of the bot `shuai`, which may be missing. */
  network?: string;
  /** The built lab. */
  site?: string;
  timing?: Timing;
  duel?: Duel;
};

/** Serves the lab and replay files over HTTP, and games for bots over Socket.IO. */
export async function serve({
  port,
  replays,
  network,
  site,
  duel,
  timing = LIVE_TIMING,
}: Settings) {
  const store = new ReplayStore(replays);
  const engine = new Engine({ path: "/socket.io/" });
  const io = new Server<ClientEvents, ServerEvents, object, SocketData>({ serveClient: false });
  io.bind(engine);
  const module = await WebAssembly.compile(await Bun.file(MODULE).arrayBuffer());
  const file = duel || network === undefined ? undefined : Bun.file(network);
  const weights = (await file?.exists()) ? await file?.bytes() : undefined;
  new Rooms(module, weights, store, timing, duel).listen(io);

  const http = Bun.serve({
    ...engine.handler(),
    port,
    // Bots and browsers on this computer are the only clients.
    hostname: "127.0.0.1",
    routes: {
      // A new file takes effect without a restart in the lab, but not in the rooms.
      "/network": async () =>
        file && (await file.exists()) ? new Response(file) : new Response(null, { status: 404 }),
      "/replays": async () =>
        duel ? new Response(null, { status: 404 }) : Response.json(await store.list()),
      "/replays/:id": (request) =>
        duel ? new Response(null, { status: 404 }) : store.read(request.params.id),
    },
    async fetch(request, server) {
      const { pathname } = new URL(request.url);
      if (pathname.startsWith("/socket.io/")) return await engine.handleRequest(request, server);
      if (duel || site === undefined) return new Response("Build the lab first.", { status: 404 });
      const file = Bun.file(`${site}${pathname === "/" ? "/index.html" : pathname}`);
      return (await file.exists()) ? new Response(file) : new Response(null, { status: 404 });
    },
  });
  return {
    url: http.url,
    async stop() {
      await io.close();
      await http.stop(true);
    },
  };
}
