import { svelte } from "@sveltejs/vite-plugin-svelte";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [svelte()],
  server: {
    port: 5173,
    // The simulator is built in the workspace of this directory.
    fs: { allow: [".."] },
    strictPort: true,
    // `just dev` runs the local server beside Vite.
    proxy: {
      "/network": "http://127.0.0.1:8080",
      "/replays": "http://127.0.0.1:8080",
    },
  },
});
