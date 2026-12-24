import { Server as Engine } from "@socket.io/bun-engine";
import { Server } from "socket.io";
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

/** Serves games over Socket.IO, their replays over HTTP, and the frontend. */
export async function serve({ port, replays, site, timing = LIVE_TIMING }: Settings) {
  const sim = await Sim.load();
  const store = new ReplayStore(sim, replays);
  const engine = new Engine({ path: "/socket.io/" });
  const io = new Server({ serveClient: false });
  io.bind(engine);
  new Lobby(sim, store, timing).listen(io);

  const { fetch: _, ...sockets } = engine.handler();
  const http = Bun.serve({
    ...sockets,
    port,
    // Bots and browsers on this computer are the only clients.
    hostname: "127.0.0.1",
    routes: {
      "/api/bots": () => Response.json(sim.bots()),
      "/api/replays": {
        GET: async () => Response.json(await store.list()),
        POST: async (request) => {
          try {
            return Response.json(sim.replay(await request.bytes()));
          } catch (error) {
            return new Response(String(error), { status: 400 });
          }
        },
      },
      "/api/replays/:id": async (request) => {
        try {
          const replay = await store.open(request.params.id);
          return replay
            ? Response.json(replay)
            : new Response("There is no replay with this ID.", { status: 404 });
        } catch (error) {
          return new Response(String(error), { status: 400 });
        }
      },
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
