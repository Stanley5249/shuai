import { Server as Engine } from "@socket.io/bun-engine";
import { Server } from "socket.io";
import { LIVE_TIMING } from "./match.ts";
import type { SocketData, Timing } from "./match.ts";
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
  /** The built lab. */
  site?: string;
  timing?: Timing;
};

/** Serves the lab and replay files over HTTP, and games for bots over Socket.IO. */
export async function serve({ port, replays, site, timing = LIVE_TIMING }: Settings) {
  const store = new ReplayStore(replays);
  const engine = new Engine({ path: "/socket.io/" });
  const io = new Server<ClientEvents, ServerEvents, object, SocketData>({ serveClient: false });
  io.bind(engine);
  const module = await WebAssembly.compile(await Bun.file(MODULE).arrayBuffer());
  new Rooms(module, store, timing).listen(io);

  const http = Bun.serve({
    ...engine.handler(),
    port,
    // Bots and browsers on this computer are the only clients.
    hostname: "127.0.0.1",
    routes: {
      "/replays": async () => Response.json(await store.list()),
      "/replays/:id": (request) => store.read(request.params.id),
    },
    async fetch(request, server) {
      const { pathname } = new URL(request.url);
      if (pathname.startsWith("/socket.io/")) return await engine.handleRequest(request, server);
      if (site === undefined) return new Response("Build the lab first.", { status: 404 });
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
