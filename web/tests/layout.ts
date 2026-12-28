/** Checks the built page in a browser: every screen, in every width that the page supports. */
import assert from "node:assert/strict";
import { chromium } from "playwright";
import type { Page } from "playwright";
import { build } from "vite";

const WIDTHS = { first: 320, last: 1920 };
const HEIGHT = 700;
const NAMES = ["A very long name of a bot that does not end", "You"];
const SIZE = 20;
const TILES = SIZE * SIZE;

/** A whole map where both players have large armies. */
const update = (turn: number) => ({
  turn,
  attackIndex: 0,
  generals: [0, TILES - 1],
  map_diff: [
    ...[0, 2 + 2 * TILES, SIZE, SIZE],
    ...Array.from({ length: TILES }, () => 1234),
    ...Array.from({ length: TILES }, (_, tile) => (tile < TILES / 2 ? 0 : 1)),
  ],
  cities_diff: [0, 0],
  scores: [0, 1].map((i) => ({ i, total: turn > 1 ? 23456 : 1, tiles: 200, dead: false })),
  rawVisible: Array.from({ length: TILES }, (_, tile) => (tile < TILES / 2 ? 1 : 2)),
});
const replay = {
  id: "a",
  usernames: NAMES,
  colors: [0, 1],
  teams: [1, 2],
  updates: [1, 9].map(update),
  thoughts: [[0, { turn: 1, win: 0.5, general: [], moves: [] }]],
};
const saved = Array.from({ length: 40 }, (_, id) => ({
  id: `replay-${id}-${"x".repeat(40)}`,
  usernames: NAMES,
  turns: 9,
  saved: 0,
}));
const lobby = { usernames: NAMES, playerColors: [0, 1], numForce: [0], isForcing: false };
const start = { playerIndex: 1, playerColors: [0, 1], usernames: NAMES, replay_id: "a" };

/** Plays the server: it answers the events of the page, and `send` starts the rest. */
async function serve(page: Page) {
  const { output } = await build({ logLevel: "error", build: { write: false } }).then((built) => {
    assert(!Array.isArray(built) && "output" in built);
    return built;
  });
  const files = new Map(
    output.map((file) => [`/${file.fileName}`, file.type === "chunk" ? file.code : file.source]),
  );
  await page.route("**/*", async (route) => {
    const { pathname } = new URL(route.request().url());
    if (pathname === "/api/replays") return route.fulfill({ json: saved });
    if (pathname === "/api/replays/a") return route.fulfill({ json: replay });
    if (pathname.startsWith("/api/"))
      return route.fulfill({ status: 404, body: "There is no replay with this ID." });
    const file = files.get(pathname);
    const type = pathname.endsWith(".js")
      ? "text/javascript"
      : pathname.endsWith(".css")
        ? "text/css"
        : "text/html";
    const body = file ?? files.get("/index.html") ?? "";
    return route.fulfill({
      contentType: type,
      body: typeof body === "string" ? body : Buffer.from(body),
    });
  });
  const sent: string[] = [];
  let send: (name: string, ...data: unknown[]) => void = () => assert.fail("no socket yet");
  await page.routeWebSocket("**/socket.io/**", (socket) => {
    send = (name, ...data) => socket.send(`42${JSON.stringify([name, ...data])}`);
    socket.onMessage((message) => {
      const text = String(message);
      if (text === "40") socket.send('40{"sid":"a"}');
      if (text.startsWith("42")) sent.push(text.slice(2));
      if (text.startsWith('42["join_private"')) send("queue_update", lobby);
    });
    socket.send('0{"sid":"a","upgrades":[],"pingInterval":25000,"pingTimeout":20000}');
  });
  return { sent, send: (name: string, ...data: unknown[]) => send(name, ...data) };
}

/** Lists the controls and texts that leave the window or cover each other. */
function findFaults(widths: number) {
  const layers = [...document.querySelectorAll("dialog[open]")];
  const root = layers.at(-1) ?? document;
  const parts = [
    ...root.querySelectorAll(
      "h1, h2, .button, .joined, .block, .leaderboard, .side-button, .lobby",
    ),
  ];
  const faults: string[] = [];
  const boxes = parts.map((part) => ({ part, box: part.getBoundingClientRect() }));
  const nameOf = (part: Element) => part.textContent.trim().replace(/\s+/g, " ").slice(0, 24);
  for (const [index, { part, box }] of boxes.entries()) {
    if (box.left < -0.5 || box.right > widths + 0.5)
      faults.push(`"${nameOf(part)}" leaves the window`);
    for (const { part: other, box: covered } of boxes.slice(index + 1)) {
      if (part.contains(other)) continue;
      const width = Math.min(box.right, covered.right) - Math.max(box.left, covered.left);
      const height = Math.min(box.bottom, covered.bottom) - Math.max(box.top, covered.top);
      if (width > 1 && height > 1) faults.push(`"${nameOf(part)}" covers "${nameOf(other)}"`);
    }
  }
  if (document.documentElement.scrollWidth > innerWidth) faults.push("the page scrolls sideways");
  return faults;
}

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  page.setDefaultTimeout(10_000);
  const errors = new Map<string, number>();
  page.on("pageerror", (error) => errors.set(error.message, 0));
  const { sent, send } = await serve(page);

  /** Tries every tenth width, because the browser lays out the page again for each one. */
  async function check(screen: string) {
    for (let width = WIDTHS.first; width <= WIDTHS.last; width += 10) {
      await page.setViewportSize({ width, height: HEIGHT });
      for (const fault of await page.evaluate(findFaults, width)) {
        const name = `${screen}: ${fault}`;
        if (!errors.has(name)) errors.set(name, width);
      }
    }
    await page.setViewportSize({ width: 1280, height: HEIGHT });
  }

  /** Finds controls that an action moves although the user did not ask for it. */
  async function holdsStill(screen: string, act: () => Promise<unknown>) {
    const places = () =>
      page.locator(".button, .joined, .block, .leaderboard").evaluateAll((parts) =>
        parts.map((part) => {
          const { x, y } = part.getBoundingClientRect();
          return [Math.round(x), Math.round(y)].join();
        }),
      );
    const before = await places();
    await act();
    const after = await places();
    if (before.some((place) => !after.includes(place))) errors.set(`${screen} moves controls`, 0);
  }

  const site = "http://layout.test";
  await page.goto(site);
  await check("home");
  await page.getByRole("button", { name: "Controls" }).click();
  await check("controls");
  await page.keyboard.press("Escape");
  await page.locator(".side-button:focus").waitFor();

  await page.goto(`${site}/replays`);
  await page.getByRole("cell").first().waitFor();
  await check("replays");

  await page.goto(`${site}/replays/a`);
  await page.getByText("Turn 0.").waitFor();
  await page.getByRole("button", { name: "Show Bot Thoughts" }).click();
  await page.getByText("50% to win").waitFor();
  await check("replay");
  await page.getByRole("button", { name: "Hide Bot Thoughts" }).click();
  await holdsStill("a replay", () => page.keyboard.press("ArrowRight"));
  await page.getByText("Turn 4.").waitFor();

  await page.getByRole("button", { name: "Back" }).click();
  await page.getByText("Turn 0.").waitFor();
  await page.getByRole("textbox", { name: "Jump to turn" }).fill("4.");
  await page.keyboard.press("Enter");
  await page.getByText("Turn 4.").waitFor();

  await page.goto(`${site}/replays/missing`);
  await page.getByText("There is no replay").waitFor();
  await check("missing replay");

  await page.goto(`${site}/games/shuai`);
  await page.getByText("Force Start 1 / 2").waitFor();
  await check("lobby");
  await holdsStill("starting", async () => {
    send("pre_game_start");
    await page.getByText("Game Starting...").waitFor();
  });
  send("game_start", start);
  send("game_update", update(1));
  await page.getByText("Turn 0.").waitFor();
  await page.getByRole("button", { name: "Show Bot Thoughts" }).click();
  send("bot_thoughts", 0, { turn: 1, win: 0.5, general: [], moves: [] });
  await page.getByText("50% to win").waitFor();
  await check("game");
  await holdsStill("a new turn", async () => {
    send("game_update", { ...update(9), map_diff: [2 + 2 * TILES] });
    await page.getByText("Turn 4.").waitFor();
  });
  // The general is at the end of the map, so it can only move up or left.
  await page.keyboard.press("w");
  assert(
    sent.includes(`["attack",${TILES - 1},${TILES - 1 - SIZE},false,1]`),
    "no attack was sent",
  );

  await page.keyboard.press("Escape");
  await check("surrender");
  await page.getByRole("button", { name: "Surrender" }).click();
  assert(sent.includes('["surrender"]'), "no surrender was sent");
  send("game_lost", { surrender: true });
  await page.getByText("You surrendered.").waitFor();
  send("game_over");
  await page.getByRole("link", { name: "Watch Replay" }).waitFor();
  await check("game over");
  await page.getByRole("button", { name: "Play Again" }).click();
  await page.getByText("Force Start 1 / 2").waitFor();

  assert.deepEqual(
    [...errors].map(([error, width]) => `${error}${width ? ` at ${width}px` : ""}`),
    [],
  );
} finally {
  await browser.close();
}
