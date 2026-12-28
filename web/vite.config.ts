import { svelte } from "@sveltejs/vite-plugin-svelte";
import { defineConfig } from "vite";

const server = "http://127.0.0.1:8080";

export default defineConfig({
  plugins: [svelte()],
  server: {
    strictPort: true,
    // `just dev` runs the local server beside Vite.
    proxy: { "/api": server, "/socket.io": { target: server, ws: true } },
  },
});
