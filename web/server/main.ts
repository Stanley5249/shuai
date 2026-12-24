import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { serve } from "./serve.ts";

const path = (relative: string) => fileURLToPath(new URL(relative, import.meta.url));
const site = path("../dist");

const { url } = await serve({
  port: Number(process.env["PORT"] ?? 8080),
  replays: process.env["REPLAYS"] ?? path("../../replays"),
  network: process.env["NETWORK"] ?? path("../../networks/shuai.safetensors"),
  ...(existsSync(site) && { site }),
});
console.log(`Serving the lab on ${url.href}`);
