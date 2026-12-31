/**
 * Walks through the page on a real server, for a reviewer who then looks at the pictures.
 *
 *   bun tests/review.ts <folder for the pictures> [seed] [steps]
 *
 * Two players meet in a room, play, finish, rematch and open the replay. Then both act at random,
 * and the script stops at the first broken rule with the actions that led there.
 */
import assert from "node:assert/strict";
import { appendFile, mkdir, mkdtemp, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { chromium } from "playwright";
import type { Page } from "playwright";

const [folder, seed = "1", steps = "300"] = process.argv.slice(2);
assert(folder, "name a folder for the pictures");
/** Reviews with other seeds can run at the same time. */
const PORT = 39_000 + Number(seed);
const SITE = `http://127.0.0.1:${PORT}`;
const VIEWS = { laptop: { width: 1434, height: 769 }, phone: { width: 390, height: 844 } };
const KEYS = [
  ..."w a s d i j k l z e q g h p c 0 9 1 2 3".split(" "),
  ...["Space", "Escape", "Enter", "Tab", "Shift+Tab", "ArrowLeft", "ArrowRight", "ArrowUp"],
  ...["Shift+ArrowRight", "Control+ArrowRight", "Control+ArrowLeft"],
];

await mkdir(folder, { recursive: true });
const replays = await mkdtemp(join(tmpdir(), "shuai-review-"));
const root = resolve(import.meta.dir, "../..");
const command = process.env["REVIEW_SERVER"]?.split(" ") ?? [
  ...["cargo", "run", "--quiet", "--package", "shuai-server"],
  ...["--example", "review_server", "--"],
];
const serve = () =>
  Bun.spawn([...command, String(PORT), replays, join(root, "web/dist")], {
    cwd: root,
    stdout: "inherit",
    stderr: "inherit",
  });
let server = serve();
const browser = await chromium.launch();

async function answers() {
  while (!(await fetch(SITE).catch(() => undefined))) {
    assert(server.exitCode === null, "the server stopped");
    await Bun.sleep(100);
  }
}

async function voteAll(pages: readonly Page[]) {
  await Promise.all(pages.map((page) => page.goto(`${SITE}/games/shuai`)));
  await Promise.all(
    pages.map((page) =>
      page.getByText("Force Start 0 / 2").and(page.locator(":enabled")).waitFor(),
    ),
  );
  for (const page of pages) await button(page, /Force Start/).click();
  await Promise.all(pages.map((page) => button(page, "Surrender").waitFor()));
}

/** What went wrong since the last look. The missing replay is on purpose. */
const problems: string[] = [];

async function open(view: keyof typeof VIEWS): Promise<Page> {
  const context = await browser.newContext({ viewport: VIEWS[view], deviceScaleFactor: 1.25 });
  await context.grantPermissions(["clipboard-read", "clipboard-write"], { origin: SITE });
  const page = await context.newPage();
  page.setDefaultTimeout(5000);
  page.on("pageerror", (error) => problems.push(`${view}: ${error.message}`));
  page.on("console", (message) => {
    const isExpected = /404|WebSocket/.test(message.text());
    if (message.type() === "error" && !isExpected) problems.push(`${view}: ${message.text()}`);
  });
  return page;
}

async function picture(page: Page, name: string) {
  // The answer of the server comes first, and then the transitions that it starts.
  await page.waitForTimeout(100);
  await page.waitForFunction(() => document.getAnimations().length === 0);
  await page.screenshot({ path: join(folder ?? "", `${name}.png`), scale: "css" });
  assert.deepEqual(await page.evaluate(findBroken, true), [], name);
}

const button = (page: Page, name: string | RegExp) => page.getByRole("button", { name });

async function enter(page: Page, name: string) {
  await page.goto(SITE);
  await page.getByLabel("Username").fill(name);
  await button(page, "PLAY").click();
  await page.getByRole("img", { name: `${name}, you` }).waitFor();
}

/** Reports in the format that `shuai play` keeps, for a replay without a bot. */
async function addThoughts(id: string) {
  const lines = Array.from({ length: 60 }, (_, turn) => {
    const start = 40 + turn;
    const general = Array.from({ length: 400 }, (__, tile) =>
      Math.abs((tile % 23) - 14) + Math.abs(Math.floor(tile / 23) - 6) < 3 ? 0.08 : 0,
    );
    const moves = [{ attack: { start, end: start + 1, half: false }, chance: 0.7 }];
    return [0, 1].map((player) =>
      JSON.stringify([player, { turn, win: player ? 0.44 : 0.51, general, moves }]),
    );
  });
  await appendFile(join(replays, `${id}.thoughts.jsonl`), `${lines.flat().join("\n")}\n`);
}

/** The states that a reviewer compares, in the order in which a player meets them. */
async function tour(one: Page, two: Page) {
  await one.goto(SITE);
  await picture(one, "01-menu");
  await button(one, "Controls").click();
  await picture(one, "02-controls");
  await enter(one, "Alpine Army");
  await picture(one, "03-room-alone");
  await enter(two, "Barricaded Border");
  await button(two, /Force Start/).click();
  await Promise.all([one, two].map((page) => page.getByText("Force Start 1 / 2").waitFor()));
  await Promise.all([picture(one, "04-room"), picture(two, "04-room-phone")]);
  await button(one, /Force Start/).click();
  await button(one, "Surrender").waitFor();
  await one.waitForTimeout(2000);
  await Promise.all([picture(one, "05-play"), picture(two, "05-play-phone")]);
  await one.keyboard.press("Escape");
  await picture(one, "06-surrender");
  await one.getByRole("dialog").getByRole("button", { name: "Surrender" }).click();
  await Promise.all(
    [one, two].map((page) => page.getByRole("link", { name: "Watch Replay" }).waitFor()),
  );
  await Promise.all([picture(one, "07-loss"), picture(two, "07-win-phone")]);
  await Promise.all([one, two].map((page) => button(page, "Close").click()));
  await Promise.all([picture(one, "08-final"), picture(two, "08-final-phone")]);

  const address = await one.getByRole("link", { name: "Watch Replay" }).getAttribute("href");
  assert(address);
  await addThoughts(address.split("/").at(-1) ?? "");
  await Promise.all(
    ([one, two] as const).map(async (page, index) => {
      const suffix = index ? "-phone" : "";
      await page.goto(`${SITE}/replays`);
      await page.getByRole("cell").first().waitFor();
      await picture(page, `09-replays${suffix}`);
      await page.goto(SITE + address);
      // The browser remembers the switch.
      await button(page, "Bot Thoughts").click();
      await page.keyboard.press("Control+ArrowRight");
      await picture(page, `10-thoughts${suffix}`);
      await page.keyboard.press("p");
      await button(page, "Replay Options").click();
      await picture(page, `11-options${suffix}`);
      await page.goto(`${SITE}/replays/missing!`);
      await page.getByText("There is no replay").waitFor();
      await picture(page, `12-missing${suffix}`);
    }),
  );
}

/** A server that restarts during a game must bring both players back to the room. */
async function reconnect(one: Page, two: Page) {
  await voteAll([one, two]);
  server.kill();
  await server.exited;
  await one.getByText("Trying again").waitFor();
  await picture(one, "13-no-server");
  server = serve();
  await answers();
  await Promise.all(
    [one, two].map((page) =>
      page.getByText("Force Start 0 / 2").and(page.locator(":enabled")).waitFor(),
    ),
  );
}

/** Rules that hold on every screen. Returns the broken ones. */
function findBroken(mayLeave: boolean) {
  const broken: string[] = [];
  const dialog = document.querySelector<HTMLElement>("dialog[open]");
  const root = dialog ?? document;
  const shown = [...root.querySelectorAll("a, button, input, select")].filter((part) =>
    part.checkVisibility({ visibilityProperty: true }),
  );
  if (document.documentElement.scrollWidth > innerWidth) broken.push("the page scrolls sideways");
  if (dialog && !dialog.dataset["seen"]) {
    dialog.dataset["seen"] = "true";
    // Tab leaves a dialog for the browser, and a click on its empty part drops the focus.
    if (!mayLeave && !dialog.contains(document.activeElement))
      broken.push("a dialog opened without the focus");
  }
  if (!shown.length) broken.push("nothing to press");
  // Two colors blend in a transition, so this compares the ends.
  const brightness = (color: string) => {
    const [red = 0, green = 0, blue = 0] = (color.match(/[\d.]+/g) ?? []).map(Number);
    const [r = 0, g = 0, b = 0] = [red, green, blue].map((part) => (part / 255) ** 2.2);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05;
  };
  for (const part of root.querySelectorAll(".button:enabled, a.button, .strip > *, td, th")) {
    const { color, backgroundColor } = getComputedStyle(part);
    if (!part.textContent.trim() || part.getAnimations().length || backgroundColor.endsWith(", 0)"))
      continue;
    const [one, two] = [brightness(color), brightness(backgroundColor)];
    // The colors of players come from the site, and some are bright under white names.
    if (Math.max(one, two) / Math.min(one, two) < 3 && !part.matches(".name, :disabled"))
      broken.push(`"${part.textContent.trim()}" is hard to read`);
  }
  const stage = document.querySelector(".stage")?.getBoundingClientRect();
  if (stage && (stage.width < 100 || stage.height < 100)) broken.push("the map has no room");
  for (const part of shown) {
    const { left, right } = part.getBoundingClientRect();
    if (left < -1 || right > innerWidth + 1) broken.push(`"${part.textContent}" leaves the window`);
  }
  return broken;
}

/** Repeats the same choices for the same seed. */
function random(state: number) {
  return (below: number) => {
    state = (Math.imul(state, 1_103_515_245) + 12_345) >>> 0;
    return (state >>> 8) % below;
  };
}

async function explore(pages: Page[]) {
  const choose = random(Number(seed));
  const actions: string[] = [];
  const seen = new Set<string>();
  const addresses = ["/", "/replays", "/games/shuai", "/games/shuai?watch", "/games/%", "/none"];
  const act = async (page: Page): Promise<string> => {
    const kind = choose(20);
    if (kind < 9) {
      const controls = page.locator("dialog[open]").or(page.locator("#app")).last();
      const shown = await controls.locator("a, button:enabled, [type=checkbox]").all();
      const target = shown[choose(Math.max(shown.length, 1))];
      if (!target) return "nothing";
      const name = (await target.getAttribute("aria-label")) ?? (await target.textContent()) ?? "";
      // A control may leave between the choice and the click, as for a user.
      await target.click({ timeout: 300 }).catch(() => undefined);
      return `click ${name.trim()}`;
    }
    if (kind < 16) {
      const key = KEYS[choose(KEYS.length)] ?? "Escape";
      await page.keyboard.press(key);
      return `press ${key}`;
    }
    if (kind < 17) {
      const [x, y] = [choose(page.viewportSize()?.width ?? 1), choose(700)];
      await page.mouse.click(x, y);
      return `click at ${x}, ${y}`;
    }
    if (kind < 18) {
      const back = choose(2) === 1;
      await (back ? page.goBack() : page.goForward()).catch(() => undefined);
      return back ? "go back" : "go forward";
    }
    if (kind < 19) {
      const width = [320, 390, 700, 1434][choose(4)] ?? 390;
      await page.setViewportSize({ width, height: [360, 769, 844][choose(3)] ?? 769 });
      return `resize to ${width}`;
    }
    const address = addresses[choose(addresses.length)] ?? "/";
    await page.goto(SITE + address);
    return `open ${address}`;
  };
  for (let step = 0; step < Number(steps); step++) {
    const player = choose(pages.length);
    const page = pages[player];
    if (!page) continue;
    // Chance alone seldom brings both players into a game.
    if (step % 60 === 0) {
      await voteAll(pages);
      actions.push("both: start a game");
    }
    const action = await act(page);
    actions.push(`${player}: ${action}`);
    // Watch Replay opens a tab.
    for (const tab of page.context().pages()) if (tab !== page) await tab.close();
    await page.waitForTimeout(30);
    const broken = [
      ...problems,
      ...(await page.evaluate(findBroken, /Tab$|^click at/.test(action))),
    ];
    seen.add(await page.title());
    if (broken.length) {
      await page.screenshot({ path: join(folder ?? "", "broken.png") });
      throw new Error(
        `${broken.join("\n")}\nat ${page.url()} with seed ${seed}:\n${actions.slice(-15).join("\n")}`,
      );
    }
  }
  console.log(`${steps} actions with seed ${seed} broke no rule on: ${[...seen].join(", ")}`);
}

try {
  await answers();
  const pages = [await open("laptop"), await open("phone")] as const;
  await tour(...pages);
  await reconnect(...pages);
  assert.deepEqual(problems, []);
  console.log(`${(await readdir(folder)).length} pictures in ${folder}`);
  await explore([...pages]);
} finally {
  await browser.close();
  server.kill();
  await rm(replays, { recursive: true });
}
