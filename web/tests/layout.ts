/** Checks the built page in a browser: every screen, in every width that the page supports. */
import assert from "node:assert/strict";
import { chromium } from "playwright";
import type { Page } from "playwright";
import { build } from "vite";

const WIDTHS = { first: 320, last: 1920 };
const HEIGHT = 700;
const LAPTOP = { width: 1434, height: 769 };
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
  scores: (turn > 1 ? [1, 0] : [0, 1]).map((i) => ({
    i,
    total: turn > 1 ? 23456 : 1,
    tiles: 200,
    dead: false,
  })),
  // Each player sees one half, and nobody sees the first tile of the second half.
  rawVisible: Array.from({ length: TILES }, (_, tile) =>
    tile === TILES / 2 ? 0 : tile < TILES / 2 ? 1 : 2,
  ),
});
const replay = {
  id: "a",
  usernames: NAMES,
  colors: [0, 1],
  teams: [1, 2],
  updates: [1, 9, 10, 11].map(update),
  thoughts: [
    [
      0,
      {
        turn: 1,
        win: 0.5,
        general: [0, 1],
        moves: [{ attack: { start: 2, end: 3, half: false }, chance: 1 }],
      },
    ],
    [1, { turn: 1, win: 0.4, general: [], moves: [] }],
  ],
};
const saved = Array.from({ length: 40 }, (_, id) => ({
  id: `replay-${id}-${"x".repeat(40)}`,
  usernames: NAMES,
  turns: 9,
  saved: 0,
}));
const BOTS = ["L20000 rollout", "N53000 rollout"];
const lobby = {
  lobbyIndex: 1,
  usernames: [NAMES[0], "Guest"],
  playerColors: [0, 1],
  numForce: [0],
  isForcing: false,
};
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
    if (pathname === "/api/games")
      return route.fulfill({ json: [{ room: "a/b", usernames: BOTS, turns: 11 }] });
    if (pathname === "/api/replays/long") {
      const updates = Array.from({ length: 151 }, (_, i) => update(i));
      return route.fulfill({ json: { ...replay, id: "long", updates } });
    }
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
      if (/^42\["(join|visit)_private"/.test(text)) send("queue_update", lobby);
      if (text.startsWith('42["watch_private"'))
        send("queue_update", { ...lobby, lobbyIndex: null });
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
      "h1, h2, .button, .strip, .leaderboard, .seat, .roster li, .side-button, input",
    ),
  ];
  const faults: string[] = [];
  for (const control of root.querySelectorAll(".button, .strip > *, .leaderboard .name")) {
    if (control.scrollWidth > control.clientWidth + 1 && !control.matches(".name, input"))
      faults.push(`"${control.textContent.trim().slice(0, 24)}" does not fit its cell`);
  }
  /** What shows of a part inside the lists that scroll it. */
  function visibleBox(part: Element) {
    const { left, right, top, bottom } = part.getBoundingClientRect();
    const box = { left, right, top, bottom };
    for (let list = part.parentElement; list && list !== root; list = list.parentElement) {
      if (list.tagName === "MAIN" || getComputedStyle(list).overflowY !== "auto") continue;
      const edge = list.getBoundingClientRect();
      box.top = Math.max(box.top, edge.top);
      box.bottom = Math.min(box.bottom, edge.bottom);
    }
    return box;
  }
  const boxes = parts.map((part) => ({ part, box: visibleBox(part) }));
  const nameOf = (part: Element) => part.textContent.trim().replace(/\s+/g, " ").slice(0, 24);
  for (const [index, { part, box }] of boxes.entries()) {
    if (box.left < -0.5 || box.right > widths + 0.5)
      faults.push(`"${nameOf(part)}" leaves the window`);
    for (const { part: other, box: covered } of boxes.slice(index + 1)) {
      if (part.contains(other)) continue;
      // The options lie over the board, but not over their own key.
      if (other.closest(".options") && !part.closest(".options, .dock")) continue;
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
  const page = await browser.newPage({ deviceScaleFactor: 1.25 });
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
    await page.setViewportSize(LAPTOP);
    assert.deepEqual(await page.evaluate(findFaults, LAPTOP.width), [], screen);
  }

  /** Finds controls that an action moves although the user did not ask for it. */
  async function holdsStill(screen: string, act: () => Promise<unknown>) {
    const places = () =>
      page.locator(".button, .strip, .leaderboard, .stage").evaluateAll((parts) =>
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
  async function size(selector: string, width: number, height: number) {
    const box = await page.locator(selector).boundingBox();
    assert.deepEqual([box?.width, box?.height], [width, height], selector);
  }
  async function font(selector: string, size: number, weight: number, family = "Quicksand") {
    const actual = await page
      .locator(selector)
      .first()
      .evaluate(async (element) => {
        const { fontFamily, fontSize, fontWeight } = getComputedStyle(element);
        const [face] = await document.fonts.load(`${fontWeight} ${fontSize} ${fontFamily}`);
        return [face?.family, face?.status, fontSize, fontWeight];
      });
    assert.deepEqual(actual, [family, "loaded", `${size}px`, String(weight)], selector);
  }

  const mapColors = (expectOverlay?: boolean) =>
    page.locator("canvas").evaluate(
      async (canvas, { expected }) => {
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        if (!(canvas instanceof HTMLCanvasElement)) throw new Error("Expected a map canvas");
        // A new map gets its size after the first layout.
        while (!canvas.width) await new Promise(requestAnimationFrame);
        const pixels = canvas
          .getContext("2d")
          ?.getImageData(0, 0, canvas.width, canvas.height).data;
        if (!pixels) throw new Error("Missing map pixels");
        let overlay = false;
        let red = false;
        let blue = false;
        for (let i = 0; i < pixels.length; i += 4) {
          if (pixels[i] === 0 && pixels[i + 1] === 128 && pixels[i + 2] === 128) overlay = true;
          if (pixels[i] === 255 && pixels[i + 1] === 0 && pixels[i + 2] === 0) red = true;
          if (pixels[i] === 39 && pixels[i + 1] === 146 && pixels[i + 2] === 255) blue = true;
        }
        if (expected !== undefined && expected !== overlay)
          throw new Error("Unexpected Bot Thoughts overlay");
        return [red, blue];
      },
      { expected: expectOverlay },
    );
  const stage = page.locator(".stage");

  /** Whether the grid lines are black at several zooms. A blurred line covers two gray pixels. */
  async function checkSharpness() {
    await page.goto(`${site}/replays/a`);
    await stage.waitFor();
    for (let zoom = 0; zoom < 8; zoom++) {
      const blurred = await page.locator("canvas").evaluate(async (canvas) => {
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        if (!(canvas instanceof HTMLCanvasElement)) throw new Error("Expected a map canvas");
        // A new map gets its size after the first layout.
        while (!canvas.width) await new Promise(requestAnimationFrame);
        const area = document.querySelector(".stage")?.getBoundingClientRect();
        if (!area) throw new Error("Expected a stage");
        // Just under the line in the middle of the map, above the numbers of the blue tiles.
        const middle = Math.round((area.y + area.height / 2) * devicePixelRatio) + 4;
        const row = canvas.getContext("2d")?.getImageData(0, middle, canvas.width, 1).data;
        const reds = [...(row ?? [])].filter((_, i) => i % 4 === 0);
        if (!reds.includes(39)) throw new Error("Expected blue tiles");
        // The browser rounds some colors by one.
        return [...new Set(reds)].filter((red) => red > 2 && Math.abs(red - 39) > 2);
      });
      assert.deepEqual(blurred, [], `the grid is sharp after ${zoom} zooms`);
      await page.keyboard.press("0");
    }
  }

  /** Whether the white number of a tile in the first row is on the map. */
  async function showsArmy(tile: number) {
    const box = await stage.boundingBox();
    assert(box);
    const cell = Math.floor((Math.min(box.width, box.height) * 1.25) / SIZE);
    const left = Math.round((box.x + box.width / 2) * 1.25) + (tile - SIZE / 2) * cell;
    const top = Math.round((box.y + box.height / 2) * 1.25) - (SIZE / 2) * cell;
    return page.locator("canvas").evaluate(
      async (canvas, { left, top, cell }) => {
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        if (!(canvas instanceof HTMLCanvasElement)) throw new Error("Expected a map canvas");
        const inset = Math.round(cell / 5);
        const pixels = canvas
          .getContext("2d")
          ?.getImageData(left + inset, top + inset, cell - 2 * inset, cell - 2 * inset).data;
        return pixels?.some((_, i) => i % 4 === 0 && Math.min(...pixels.slice(i, i + 3)) > 240);
      },
      { left, top, cell },
    );
  }

  /** The chances in the Win column, from the first row down. */
  async function wins(...chances: string[]) {
    await page.waitForFunction(
      (expected) =>
        [...document.querySelectorAll("td.win")].map((cell) => cell.textContent).join() ===
        expected,
      chances.join(),
    );
  }

  /** Whether the map has the color of fog, which is #393939. */
  const showsFog = () =>
    page.locator("canvas").evaluate(async (canvas) => {
      await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      if (!(canvas instanceof HTMLCanvasElement)) throw new Error("Expected a map canvas");
      const pixels = canvas.getContext("2d")?.getImageData(0, 0, canvas.width, canvas.height).data;
      return pixels?.some(
        (red, i) => i % 4 === 0 && red === 57 && pixels[i + 1] === 57 && pixels[i + 2] === 57,
      );
    });

  const options = page.getByRole("button", { name: "Replay Options" });

  async function checkMenu() {
    await page.goto(site);
    await check("home");
    for (const viewport of [{ width: 390, height: 844 }, { width: 1280, height: 800 }, LAPTOP]) {
      await page.setViewportSize(viewport);
      for (const [part, height] of [
        ["input.large", 44],
        [".button.large", 58],
      ] as const) {
        await size(part, 354, height);
        assert.equal((await page.locator(part).boundingBox())?.x, (viewport.width - 354) / 2);
      }
      await size(
        ".side-button:first-child svg",
        viewport.width < 900 ? 38 : 60,
        viewport.width < 900 ? 38 : 60,
      );
    }
    await font("h1", 72, 700, "Quicksand-Bold");
    await font(".side-button", 16, 700, "Quicksand-Bold");
    await font("input.large", 24, 700);
    await font(".button.large", 32, 700);
    const playButton = page.locator(".button.large");
    const resting = await playButton.boundingBox();
    await playButton.hover();
    assert.deepEqual(await playButton.boundingBox(), resting);
    await page.mouse.down();
    await playButton.evaluate(async (button) => {
      await Promise.all(button.getAnimations().map((animation) => animation.finished));
    });
    const pressed = await playButton.boundingBox();
    assert(resting && pressed);
    assert.deepEqual([pressed.x - resting.x, pressed.y - resting.y], [3, 3]);
    await page.mouse.move(0, 0);
    await page.mouse.up();
    await page.getByRole("button", { name: "Controls" }).click();
    await check("controls");
    await size(".sheet", 620, 480);
    await page.keyboard.press("Escape");
    // A click beside a sheet closes it too.
    await page.getByRole("button", { name: "Controls" }).click();
    await page.mouse.click(2, 2);
    assert.equal(await page.getByRole("dialog").count(), 0);
    await page.locator(".side-button:focus").waitFor();
  }

  async function openSavedReplay() {
    await page.goto(`${site}/replays`);
    await page.getByRole("cell").first().waitFor();
    await check("replays");
    const open = page.getByRole("button", { name: "Open File" });
    const chooser = page.waitForEvent("filechooser");
    await open.press("Enter");
    assert.equal((await chooser).isMultiple(), false);
    const search = page.getByRole("textbox", { name: "Find a game" });
    const watch = page.getByRole("button", { name: "Watch", exact: true });
    assert(await watch.isDisabled());
    const now = page.getByRole("link", { name: `Watch ${BOTS.join(" vs ")}, now` });
    assert.equal(await now.getAttribute("href"), "/games/a%2Fb?watch");
    await search.fill("missing");
    await page.getByText("No saved game matches.").waitFor();
    // Several games match, so Enter does not pick one.
    await search.fill("REPLAY-1");
    await page.keyboard.press("Enter");
    assert.equal(page.url(), `${site}/replays`);
    await search.fill("REPLAY-10-");
    assert.equal(await page.locator("tbody tr").count(), 1);
    await page.keyboard.press("Enter");
    await page.waitForURL(`${site}/replays/replay-10-*`);

    await page.goto(`${site}/replays`);
    // A click anywhere on the row opens the game.
    const turns = await page.getByRole("cell", { name: "4.", exact: true }).first().boundingBox();
    assert(turns);
    await page.mouse.click(turns.x + 5, turns.y + 5);
    await page.waitForURL(`${site}/replays/replay-0-*`);
    await page.goto(`${site}/replays`);
    await search.fill("https://generals.io/replays/a/?t=4#view");
    await watch.click();
    await page.waitForURL(`${site}/replays/a`);
  }

  async function checkReplayLayout() {
    await options.waitFor();
    assert.equal(await page.locator(".dock button").count(), 4);
    assert.equal(await page.locator(".options").count(), 0);
    await check("replay default");
    assert.deepEqual(await mapColors(false), [true, true]);

    const dock = page.locator(".dock .strip");
    const speeds = page.getByRole("group", { name: "Speed" });
    for (const viewport of [{ width: 390, height: 844 }, { width: 320, height: 568 }, LAPTOP]) {
      await page.setViewportSize(viewport);
      const [map, keys] = [await stage.boundingBox(), await dock.boundingBox()];
      assert(map && keys);
      assert(keys.height >= 48 && keys.x >= 0 && keys.x + keys.width <= viewport.width);
      await options.click();
      await speeds.waitFor();
      const menu = await page.locator(".options").boundingBox();
      assert(menu && menu.x >= 0 && menu.x + menu.width <= viewport.width);
      assert(menu.y >= 0 && menu.y + menu.height <= keys.y, "the menu covers the dock");
      assert.deepEqual(await stage.boundingBox(), map, "the menu moves the map");
      await page.keyboard.press("Escape");
      assert.equal(await page.locator(".options").count(), 0);
      const thoughts = page.getByRole("button", { name: "Bot Thoughts" });
      await thoughts.click();
      await wins("50%", "40%");
      assert.deepEqual(await stage.boundingBox(), map, "the reports move the map");
      await thoughts.click();
    }
    const [map, keys] = [await stage.boundingBox(), await dock.boundingBox()];
    assert(map && keys);
    assert(Math.abs(keys.x + keys.width / 2 - map.x - map.width / 2) < 1);
    assert.equal(LAPTOP.height - keys.y - keys.height, 10);
    assert.equal((await page.locator(".turn").boundingBox())?.x, 0);
    assert.equal((await page.locator(".turn").boundingBox())?.height, 37);
    assert.equal((await page.locator(".leaderboard").boundingBox())?.x, LAPTOP.width - 400);

    await options.click();
    await speeds.getByRole("button", { name: "25x" }).click();
    assert.equal(await options.textContent().then((text) => text?.trim()), "25x");
    await speeds.getByRole("button", { name: "1x", exact: true }).click();
    await check("replay options");
    await options.click();
    await page.getByRole("button", { name: "Bot Thoughts" }).click();
    await wins("50%", "40%");
    assert(await showsArmy(1), "a certain guess hides the army on its tile");
    await check("replay");
    await page.setViewportSize({ width: 390, height: 844 });
    await size(".leaderboard", 290, 72);
    await font("td.number", 12, 700);
    await page.setViewportSize(LAPTOP);
    await size(".leaderboard", 400, 107);
    await font("td.number", 16, 700);
    await font(".turn .cell", 18, 700);
  }

  async function checkPlayerViews() {
    assert.deepEqual(await mapColors(true), [true, true]);
    const pov = page.getByRole("checkbox");
    const beforePov = await stage.boundingBox();
    await pov.first().check();
    assert.deepEqual(await mapColors(), [true, false]);
    // Everyone together still leaves the fog that nobody sees through.
    await page.getByText("You", { exact: true }).click();
    assert.deepEqual(await mapColors(), [true, true]);
    assert(await showsFog(), "two players together see the whole map");
    await pov.first().uncheck();
    assert.deepEqual(await mapColors(false), [false, true]);
    assert.deepEqual(await stage.boundingBox(), beforePov);
    await page.keyboard.press("ArrowRight");
    assert(await pov.first().isChecked(), "POV should follow the player when the ranking changes");
    assert.deepEqual(await mapColors(), [false, true]);
    await page.keyboard.press("ArrowLeft");
    assert(await pov.last().isChecked());
    await page.getByRole("button", { name: "Show full map" }).click();
    assert.deepEqual(await mapColors(), [true, true]);
    assert(!(await showsFog()), "the full map has fog");
    await page.getByRole("button", { name: "Show the sight of all players" }).click();
    assert.equal(await page.getByRole("checkbox", { checked: true }).count(), 2);
    assert(await showsFog(), "all players together see the whole map");
    await page.getByRole("button", { name: "Show full map" }).click();
    await wins("50%", "40%");
    for (const player of [0, 1, "both", undefined]) {
      await page.keyboard.press("p");
      assert.deepEqual(await mapColors(), [player !== 1, player !== 0]);
      assert.equal(await showsFog(), player !== undefined);
    }
  }

  async function checkPlayback() {
    // The switch keeps its state in the next game or replay.
    await wins("50%", "40%");
    await page.getByRole("button", { name: "Bot Thoughts" }).click();
    const back = page.getByRole("button", { name: "Back" });
    assert(await back.isDisabled());
    await holdsStill("a replay", () => page.keyboard.press("ArrowRight"));
    await page.getByText("Turn 4.").waitFor();

    await back.click();
    await page.getByText("Turn 0.").waitFor();
    const jump = page.getByRole("textbox", { name: "Go to turn" });
    await options.click();
    await page.getByText("of 5.").waitFor();
    await jump.fill("soon");
    await page.keyboard.press("Enter");
    assert(await jump.evaluate((input) => input.matches(":invalid")));
    await jump.fill("4.");
    await page.keyboard.press("Enter");
    await page.getByText("Turn 4.").waitFor();
    assert.equal(await page.locator(".options").count(), 0);

    // A click beside the options closes them, and one inside keeps them.
    await options.click();
    await page.getByText("Go to turn").click();
    assert.equal(await page.locator(".options").count(), 1);
    await page.getByText("Turn 4.").click();
    assert.equal(await page.locator(".options").count(), 0);

    await page.keyboard.press("Control+ArrowRight");
    await page.getByText("Turn 5.").waitFor();
    assert(await page.getByRole("button", { name: "Next" }).isDisabled());
    await page.keyboard.press("Control+ArrowLeft");
    await page.getByText("Turn 0.").waitFor();
    await page.keyboard.press("ArrowRight");
    await page.getByText("Turn 4.").waitFor();
    const resting = await page.locator(".dock .strip").boundingBox();
    const keepsDock = async () =>
      assert.deepEqual(await page.locator(".dock .strip").boundingBox(), resting);
    await page.keyboard.press("Space");
    await page.getByRole("button", { name: /Pause/ }).waitFor();
    await keepsDock();
    await page.getByRole("button", { name: /Restart/ }).waitFor();
    await keepsDock();
    await page.getByText("Turn 5.").waitFor();
    await page.keyboard.press("Space");
    await page.getByText("Turn 0.").waitFor();
    await page.keyboard.press("Space");
    await page.getByRole("button", { name: "Play", exact: true }).waitFor();

    await page.keyboard.press("Escape");
    await page.waitForURL(`${site}/replays`);
    await page.goto(`${site}/replays/long`);
    await page.getByRole("button", { name: "Play", exact: true }).click();
    await page.getByRole("button", { name: /Pause/ }).waitFor();
    await keepsDock();
    await page.keyboard.press("Space");
    await page.getByRole("button", { name: "Play", exact: true }).waitFor();
    await page.keyboard.press("Control+ArrowLeft");
    await page.getByText(/^Turn 0(?![\d.])/).waitFor();
    for (const speed of ["5x", "10x", "25x", "25x"]) {
      await page.keyboard.press("Shift+ArrowRight");
      assert.equal((await options.textContent())?.trim(), speed);
    }
    await page.getByText(/^Turn 0(?![\d.])/).waitFor();
    await keepsDock();
    const turnCell = await page.locator(".turn").boundingBox();
    await page.keyboard.press("Control+ArrowRight");
    await page.getByText(/^Turn 25(?![\d.])/).waitFor();
    assert.deepEqual(await page.locator(".turn").boundingBox(), turnCell, "digits move Exit");
    for (const [key, turn] of [
      ["ArrowRight", "25."],
      ["Control+ArrowLeft", "25"],
      ["Control+ArrowRight", "50"],
      ["ArrowLeft", "49."],
      ["Control+ArrowLeft", "25"],
      ["Control+ArrowLeft", "0"],
    ] as const) {
      await page.keyboard.press(key);
      await page.locator(".turn").getByText(`Turn ${turn}`, { exact: true }).waitFor();
    }

    await page.goto(`${site}/replays/missing`);
    await page.getByText("There is no replay").waitFor();
    await check("missing replay");
  }

  const column = () =>
    page.locator(".front h1, .column input, .button.large").evaluateAll((parts) =>
      parts.map((part) => {
        const { x, y, height } = part.getBoundingClientRect();
        return [x, y, height];
      }),
    );

  /** Every choice of a seat, and what the room says about it. */
  async function checkSeats() {
    const start = page.getByRole("button", { name: "Start" });
    const [first, second] = [page.getByLabel("Seat 1"), page.getByLabel("Seat 2")];
    const seated = { ...lobby, lobbyIndex: 0, numForce: [], bots: [1], loading: [1], offers: BOTS };
    await holdsStill("a bot", async () => {
      send("queue_update", { ...seated, usernames: ["Guest", BOTS[1]] });
      await page.getByText(`Loading ${BOTS[1]}...`).waitFor();
    });
    assert.deepEqual([await first.inputValue(), await second.inputValue()], ["you", "1"]);
    await check("a room with a bot");
    // A person can start before the bot is there.
    await start.click();
    assert.equal(sent.at(-1), '["set_force_start","shuai",true]');
    await second.selectOption({ label: BOTS[0] ?? "" });
    assert.equal(sent.at(-1), `["give_seat",1,"${BOTS[0]}"]`);
    await second.selectOption("Open");
    assert.equal(sent.at(-1), '["give_seat",1,null]');
    await second.selectOption("You");
    assert.match(sent.at(-1) ?? "", /^\["take_seat",1,/);

    send("bot_failed", BOTS[1], "no such file");
    await page.getByText(`${BOTS[1]} did not start`).waitFor();
    send("queue_update", { ...seated, lobbyIndex: null, usernames: BOTS, bots: [0, 1] });
    await page.getByRole("img", { name: `${BOTS[0]}, not ready` }).waitFor();
    assert(await start.isEnabled(), "whoever watches two bots starts them");
    send("queue_update", { ...seated, lobbyIndex: null, bots: [], loading: [] });
    await page.waitForFunction(() => document.querySelectorAll(".seat select").length === 0);
    assert(await page.getByRole("button", { name: /Force Start/ }).isDisabled());
  }

  async function checkLobby() {
    await page.goto(site);
    await page.getByRole("button", { name: "PLAY" }).waitFor();
    const menu = await column();
    await page.goto(`${site}/games/shuai`);
    const vote = page.getByRole("button", { name: /Force Start/ });
    await page.getByText("Force Start 1 / 2").waitFor();
    assert.equal(await page.getByText("Watch", { exact: true }).count(), 0);
    await check("lobby");
    await page.getByRole("img", { name: /^A very long name.*, ready$/ }).waitFor();
    const you = page.getByRole("img", { name: "Guest, you, not ready" });
    await you.waitFor();
    // The link and the button are where the menu has the username and PLAY.
    assert.deepEqual(await column(), menu, "the room moves the column of the menu");
    await font(".button.large", 24, 700);

    await holdsStill("a vote", async () => {
      await vote.click();
      send("queue_update", { ...lobby, numForce: [0, 1], isForcing: true });
      await page.getByRole("img", { name: "Guest, you, ready" }).waitFor();
      await page.mouse.move(0, 700);
      await vote.evaluate(async (button) => {
        await Promise.all(button.getAnimations().map((animation) => animation.finished));
      });
    });
    assert.equal(await vote.getAttribute("aria-pressed"), "true");
    assert(sent.includes('["set_force_start","shuai",true]'));
    await vote.click();
    send("queue_update", lobby);
    await you.waitFor();
    assert(sent.includes('["set_force_start","shuai",false]'));

    const leave = page.getByRole("link", { name: "Exit" });
    assert.equal(await leave.getAttribute("href"), "/");
    // This address is not secure, so the page selects the link for the user to copy.
    const invite = page.getByRole("textbox", { name: "Room link" });
    await page.getByTitle("Copy the room link").click();
    await page.getByText("Press Ctrl+C").waitFor();
    assert.equal(await page.evaluate(() => getSelection()?.toString()), await invite.inputValue());

    await holdsStill("a player who leaves", async () => {
      send("queue_update", { ...lobby, lobbyIndex: 0, usernames: ["Guest"], numForce: [] });
      await page.getByText("Invite a player, or run").waitFor();
    });
    await page.getByText("cargo shuai play custom --room=shuai").waitFor();
    await checkSeats();
    send("queue_update", { ...lobby, lobbyIndex: 0, usernames: ["Guest"], numForce: [] });
    await page.getByText("Invite a player, or run").waitFor();
    assert(sent.some((event) => event.startsWith('["visit_private","shuai"')));
    assert(await page.getByRole("button", { name: "Start" }).isDisabled());
    const crowd = Array.from({ length: 16 }, (_, seat) => `Player number ${seat}`);
    send("queue_update", { ...lobby, usernames: crowd, playerColors: [...crowd.keys()] });
    await page.getByText("Force Start 1 / 16").waitFor();
    assert.deepEqual(await column(), menu, "a full room moves the column");
    await page.setViewportSize({ width: 390, height: 360 });
    await page.locator("main").evaluate((main) => main.scrollTo(0, main.scrollHeight));
    assert.deepEqual(await page.evaluate(findFaults, 390), [], "a full room, scrolled");
    await page.setViewportSize(LAPTOP);
    await check("a full room");
    send("queue_update", lobby);
    await page.getByText("Force Start 1 / 2").waitFor();
    assert.equal(await page.locator("code").count(), 0);
    send("pre_game_start");
    await page.getByText("Game Starting...").waitFor();
    await page.getByText("You are:").waitFor();
    assert.equal(await page.getByRole("button").count(), 0, "the room is still there");
    await check("starting");
    await holdsStill("the start of a game", async () => {
      send("game_start", start);
      await page.evaluate(() => new Promise(requestAnimationFrame));
    });
    await page.getByText("Game Starting...").waitFor();
  }

  async function checkMatch() {
    send("game_update", update(1));
    await page.getByText("Turn 0.").waitFor();
    const liveStage = await stage.boundingBox();
    await page.getByRole("button", { name: "Bot Thoughts" }).click();
    send("bot_thoughts", 0, { turn: 1, win: 1, general: [], moves: [] });
    await wins("100%", "");
    assert.deepEqual(await stage.boundingBox(), liveStage);
    await check("game");
    await page.getByRole("button", { name: "Surrender" }).waitFor();
    await size(".leaderboard", 400, 107);
    await page.getByRole("cell", { name: "You", exact: true }).waitFor();
    await holdsStill("a new turn", async () => {
      send("game_update", { ...update(9), map_diff: [2 + 2 * TILES] });
      await page.getByText("Turn 4.").waitFor();
    });
    // The last report of a bot that fell silent says nothing about this turn.
    await wins("", "");
    // Pick two CSS pixels inside the last column at fractional scale.
    assert.deepEqual(await mapColors(), [true, true]);
    const bounds = await stage.boundingBox();
    assert(bounds);
    const cell = Math.floor((bounds.height * 1.25) / SIZE) / 1.25;
    const edge = {
      x: bounds.x + bounds.width / 2 + (SIZE / 2 - 1) * cell + 2,
      y: bounds.y + bounds.height / 2 + (SIZE / 2 - 0.5) * cell,
    };
    // The mouse shows where a click selects an army or queues a move.
    const canvas = page.locator("canvas");
    const mouse = () => canvas.evaluate((element) => getComputedStyle(element).cursor);
    const far = { x: edge.x - 5 * cell, y: edge.y - 5 * cell };
    const attacks = () => sent.filter((event) => event.startsWith('["attack"')).length;
    const picture = () =>
      canvas.evaluate(async (element: HTMLCanvasElement) => {
        await new Promise(requestAnimationFrame);
        await new Promise(requestAnimationFrame);
        return element.toDataURL();
      });
    await page.mouse.move(0, 0);
    const drawn = await picture();
    await page.mouse.move(edge.x - cell, edge.y);
    await page.waitForFunction(() => document.querySelector("canvas.pickable"));
    assert.equal(await mouse(), "pointer");
    assert((await picture()) === drawn, "the mouse draws on the board");
    await page.mouse.move(bounds.x + bounds.width / 2, bounds.y - 5);
    assert.equal(await mouse(), "auto", "the edge of the map looks like a tile");
    const before = attacks();
    await page.mouse.move(edge.x - cell, edge.y);
    await page.waitForFunction(() => document.querySelector("canvas.pickable"));
    await page.mouse.click(edge.x - cell, edge.y, { button: "right" });
    assert.equal(attacks(), before, "the right button moves an army");
    await page.mouse.move(far.x, far.y);
    await page.mouse.down();
    await page.mouse.move(far.x - 30, far.y);
    await page.waitForFunction(() => document.querySelector("canvas.dragged"));
    assert.equal(await mouse(), "grabbing");
    await page.mouse.up();
    assert.equal(await page.locator("canvas.dragged").count(), 0);
    assert.equal(attacks(), before, "a drag moves an army");
    await page.keyboard.press("c");
    // The general is at the end of the map, so it can only move up or left.
    await page.keyboard.press("w");
    assert(
      sent.includes(`["attack",${TILES - 1},${TILES - 1 - SIZE},false,1]`),
      "no attack was sent",
    );

    await page.mouse.click(edge.x, edge.y);
    await page.keyboard.press("Escape");
    await page.getByRole("button", { name: "Keep Playing" }).click();
    await page.getByRole("button", { name: "Surrender" }).click();
    await check("surrender");
    assert.equal(await page.evaluate(() => document.activeElement?.textContent), "Keep Playing");
    assert(sent.includes(`["attack",${TILES - 1 - SIZE},${TILES - 1},false,2]`));

    await page.getByRole("dialog").getByRole("button", { name: "Surrender" }).click();
    assert(sent.includes('["surrender"]'), "no surrender was sent");
    send("game_lost", { surrender: true });
    await page.getByText("You surrendered.").waitFor();
    send("game_over");
    const results = page.getByRole("dialog");
    await results.getByRole("link", { name: "Watch Replay" }).waitFor();
    await page.mouse.move(0, 0);
    await check("game over");
    assert(!(await page.locator(".thoughts").isVisible()));
    assert(!(await page.locator(".dock .strip").isVisible()));
    await results.getByRole("link", { name: "Exit" }).waitFor();
    const popup = await results.boundingBox();
    assert(popup && popup.width >= 280 && popup.width <= 400 && popup.height <= 310);
    await font(".result h2", 32, 700, "Quicksand-Bold");
    await font(".result footer .button", 18, 700);
    await font(".result .body", 16, 700);
    const actions = await results.locator("footer .button").evaluateAll((buttons) =>
      buttons.map((button) => {
        const { x, y, width, height } = button.getBoundingClientRect();
        return { x, y, width, height, fill: getComputedStyle(button).backgroundColor };
      }),
    );
    assert.equal(actions.length, 3);
    // One action leads, and the others have its width.
    assert.deepEqual(
      actions.map(({ fill }) => fill),
      ["rgb(0, 128, 128)", "rgb(255, 255, 255)", "rgb(255, 255, 255)"],
    );
    let bottom = 0;
    for (const action of actions) {
      assert.deepEqual([action.x, action.width], [actions[0]?.x, actions[0]?.width]);
      assert(action.y > bottom);
      bottom = action.y + action.height;
    }
    assert.equal(
      await results.getByRole("link", { name: "Watch Replay" }).getAttribute("target"),
      "_blank",
    );
    const finalStage = await stage.boundingBox();
    await page.getByRole("button", { name: "Close" }).click();
    assert.equal(await page.getByRole("dialog").count(), 0);
    assert.deepEqual(await stage.boundingBox(), finalStage, "closing the result moves the map");
    await page.getByRole("button", { name: "Bot Thoughts" }).waitFor();
    await check("final board");
    await page.getByRole("button", { name: "Play Again" }).click();
    await page.getByText("Force Start 1 / 2").waitFor();

    send("game_start", start);
    send("game_update", update(1));
    send("game_won");
    send("game_over");
    await page.getByRole("dialog", { name: "You won!" }).waitFor();
    const win = await results.boundingBox();
    assert(win?.width === 280 && win.height < popup.height);
    await page.keyboard.press("Space");
    await page.keyboard.press("Enter");
    assert(await results.isVisible());
    await page.keyboard.press("Escape");
    await page.getByRole("button", { name: "Play Again" }).waitFor();

    await page.getByRole("button", { name: "Play Again" }).click();
    await page.getByText("Force Start 1 / 2").waitFor();
    send("game_start", start);
    send("game_update", update(1));
    send("game_lost", { killer: 0 });
    send("game_over");
    await results
      .locator("strong")
      .getByText(NAMES[0] ?? "", { exact: true })
      .waitFor();
    const wrapped = await results.boundingBox();
    assert(
      wrapped &&
        wrapped.width > popup.width &&
        wrapped.width <= 400 &&
        wrapped.height > popup.height,
    );
    for (const viewport of [
      { width: 320, height: 568 },
      { width: 568, height: 240 },
    ]) {
      await page.setViewportSize(viewport);
      assert(await results.evaluate((dialog) => dialog.scrollWidth === dialog.clientWidth));
      const exit = results.getByRole("link", { name: "Exit" });
      await exit.scrollIntoViewIfNeeded();
      const box = await exit.boundingBox();
      assert(box && box.y >= 0 && box.y + box.height <= viewport.height);
    }
    await page.setViewportSize(LAPTOP);
  }

  async function checkSpectator() {
    await page.goto(`${site}/games/shuai?watch`);
    await page.getByText("Waiting for the players to start").waitFor();
    assert(await page.getByRole("button", { name: /Force Start/ }).isDisabled());
    send("game_start", { ...start, playerIndex: -1 });
    send("game_update", update(1));
    await page.waitForFunction(() => document.title.startsWith("Watching"));
    await page.getByRole("checkbox").first().check();
    assert.deepEqual(await mapColors(), [true, false]);
    const attacks = sent.filter((event) => event.startsWith('["attack"')).length;
    await page.keyboard.press("w");
    assert.equal(sent.filter((event) => event.startsWith('["attack"')).length, attacks);
    send("game_over");
    await page.getByRole("button", { name: "Next Game" }).click();
    await page.getByText("Waiting for the players to start").waitFor();
  }

  async function checkThreePlayers() {
    await page.goto(`${site}/games/shuai`);
    await page.getByText("Force Start 1 / 2").waitFor();
    const usernames = ["Red", "Guest", "Green"];
    send("game_start", { ...start, playerColors: [0, 1, 2], usernames });
    const scores = [0, 1, 2].map((i) => ({ i, total: 1, tiles: 1, dead: i !== 2 }));
    send("game_update", { ...update(1), scores });
    send("game_lost", { killer: 0 });
    await page.getByText("You were defeated by Red.").waitFor();
    await page.getByRole("button", { name: "Keep Watching" }).click();
    assert.equal(await page.getByRole("dialog").count(), 0);
    send("game_over");
    await page.getByText("Green won.").waitFor();
  }

  /** The menu leads back to the room that a command opened, not to the default one. */
  async function checkLastRoom() {
    await page.goto(`${site}/games/other`);
    await page.getByRole("link", { name: "Exit" }).click();
    await page.getByRole("button", { name: "PLAY" }).click();
    await page.waitForURL(`${site}/games/other`);
  }

  await checkMenu();
  await checkSharpness();
  await openSavedReplay();
  await checkReplayLayout();
  await checkPlayerViews();
  await checkPlayback();
  await checkLobby();
  await checkMatch();
  await checkSpectator();
  await checkThreePlayers();
  await checkLastRoom();

  assert.deepEqual(
    [...errors].map(([error, width]) => `${error}${width ? ` at ${width}px` : ""}`),
    [],
  );
} finally {
  await browser.close();
}
