import { Server as Engine } from "@socket.io/bun-engine";
import { Server } from "socket.io";
import type { ReplayGame } from "../src/protocol.ts";
import { Lobby } from "./lobby.ts";
import { LIVE_TIMING } from "./match.ts";
import type { Timing } from "./match.ts";
import { ReplayStore } from "./replays.ts";
import { Sim } from "./sim.ts";

type Settings = {
  port: number;
  replays: string;
  /** The built frontend. */
  site?: string;
  timing?: Timing;
};

/** Sends a replay, or why it cannot be shown. */
async function replayResponse(open: () => Promise<ReplayGame | undefined>): Promise<Response> {
  try {
    const replay = await open();
    if (replay) return Response.json(replay);
    return new Response("There is no replay with this ID.", { status: 404 });
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    return new Response(`Cannot open this replay: ${reason}.`, { status: 400 });
  }
}

/** Serves games over Socket.IO, their replays over HTTP, and the frontend. */
export async function serve({ port, replays, site, timing = LIVE_TIMING }: Settings) {
  const sim = await Sim.load();
  const store = new ReplayStore(sim, replays);
  const engine = new Engine({ path: "/socket.io/" });
  const io = new Server({ serveClient: false });
  io.bind(engine);
  new Lobby(sim, store, timing).listen(io);

  const http = Bun.serve({
    ...engine.handler(),
    port,
    // Bots and browsers on this computer are the only clients.
    hostname: "127.0.0.1",
    routes: {
      "/api/bots": () => Response.json(sim.bots()),
      "/api/replays": {
        GET: async () => Response.json(await store.list()),
        POST: (request) => replayResponse(async () => sim.replay(await request.bytes())),
      },
      "/api/replays/:id": (request) => replayResponse(() => store.open(request.params.id)),
    },
    async fetch(request, server) {
      const { pathname } = new URL(request.url);
      if (pathname.startsWith("/socket.io/")) return await engine.handleRequest(request, server);
      if (site === undefined) return new Response("Build the frontend first.", { status: 404 });
      const file = Bun.file(`${site}/${pathname}`);
      const found = pathname !== "/" && (await file.exists());
      return new Response(found ? file : Bun.file(`${site}/index.html`));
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
