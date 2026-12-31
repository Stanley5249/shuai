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
  rawVisible: Array.from({ length: TILES }, (_, tile) => (tile < TILES / 2 ? 1 : 2)),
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
      if (text.startsWith('42["join_private"') || text.startsWith('42["watch_private"'))
        send("queue_update", lobby);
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
    ...root.querySelectorAll("h1, h2, .button, .joined, .block, .leaderboard, .side-button"),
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

  const options = page.getByRole("button", { name: "Replay Options" });

  async function checkMenu() {
    await page.goto(site);
    await check("home");
    for (const viewport of [{ width: 390, height: 844 }, { width: 1280, height: 800 }, LAPTOP]) {
      await page.setViewportSize(viewport);
      const play = await page.locator(".button.large").boundingBox();
      assert(play);
      assert.equal(play.x, (viewport.width - play.width) / 2);
      assert.equal(Math.round(play.y), Math.round(viewport.height * 0.3 + 121));
      await size("input.large", 354, 38);
      await size(
        ".side-button:first-child svg",
        viewport.width < 900 ? 38 : 60,
        viewport.width < 900 ? 38 : 60,
      );
    }
    await font("h1", 72, 700, "Quicksand-Bold");
    await font(".side-button", 16, 700, "Quicksand-Bold");
    await font("input.large", 24, 900);
    await font(".button.large", 32, 400);
    await size(".button.large", 174, 58);
    await size(".choices a", 174, 37);
    const playButton = page.locator(".button.large");
    const resting = await playButton.boundingBox();
    await playButton.hover();
    await playButton.evaluate(async (button) => {
      await Promise.all(button.getAnimations().map((animation) => animation.finished));
    });
    assert.deepEqual(await playButton.boundingBox(), resting);
    assert.deepEqual(
      await playButton.evaluate((button) => {
        const style = getComputedStyle(button);
        return [style.backgroundColor, style.boxShadow, style.transitionDuration];
      }),
      ["rgb(187, 187, 187)", "rgb(0, 128, 128) 3px 3px 0px 0px", "0.2s, 0.2s, 0.2s"],
    );
    await page.getByRole("button", { name: "Controls" }).click();
    await check("controls");
    await size(".sheet", 1020, 660);
    await page.keyboard.press("Escape");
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
    const filter = page.getByRole("searchbox");
    await filter.fill("missing");
    await page.getByText("No matching games.").waitFor();
    await filter.fill("REPLAY-10-");
    assert.equal(await page.locator("tbody tr").count(), 1);

    await page
      .getByRole("textbox", { name: "Replay ID" })
      .fill("https://generals.io/replays/a/?t=4#view");
    await page.getByRole("button", { name: "Watch", exact: true }).click();
    await page.waitForURL(`${site}/replays/a`);
  }

  async function checkReplayLayout() {
    await options.waitFor();
    assert.equal(await page.locator(".joined button").count(), 3);
    assert.equal(await page.locator(".jump").count(), 0);
    await check("replay default");
    assert.deepEqual(await mapColors(false), [true, true]);
    await size(".transport", 240, 39);
    await page.setViewportSize({ width: 390, height: 844 });
    const narrowStage = await stage.boundingBox();
    await options.click();
    await page.getByRole("combobox", { name: "Speed" }).waitFor();
    assert.deepEqual(await stage.boundingBox(), narrowStage, "the menu moves the narrow map");
    await options.click();
    await page.setViewportSize(LAPTOP);
    const initialStage = await stage.boundingBox();
    const transport = await page.locator(".joined").boundingBox();
    assert(initialStage && transport);
    assert.equal(transport.x + transport.width / 2, initialStage.x + initialStage.width / 2);
    assert.equal(LAPTOP.height - transport.y - transport.height, 10);
    assert.equal((await page.locator(".turn").boundingBox())?.x, 0);
    assert.equal((await page.locator(".leaderboard").boundingBox())?.x, LAPTOP.width - 350);
    await options.click();
    const speed = page.getByRole("combobox", { name: "Speed" });
    await speed.selectOption({ label: "25x" });
    await speed.selectOption({ label: "1x" });
    await page.getByText("Turn 0.").waitFor();
    await page.getByRole("button", { name: "Show Bot Thoughts" }).click();
    await page.getByText("50% to win").waitFor();
    await page.getByText("40% to win").waitFor();
    assert(await showsArmy(1), "a certain guess hides the army on its tile");
    await check("replay");
    assert.deepEqual(await stage.boundingBox(), initialStage);
    for (const mobile of [true, false]) {
      await page.setViewportSize(
        mobile ? { width: 390, height: 844 } : { width: 1280, height: 800 },
      );
      await size(".leaderboard", mobile ? 250 : 350, mobile ? 64 : 107);
      await size(".jump", mobile ? 180 : 200, mobile ? 30 : 46);
      await size("#jump", mobile ? 32 : 40, mobile ? 20 : 25);
      await font("td.number", mobile ? 12 : 16, 700);
      await font("#jump", mobile ? 12 : 14, 900);
      await font(".transport button", mobile ? 14 : 18, 700);
    }

    await page.setViewportSize(LAPTOP);
    await font(".turn", 18, 700);
    assert.equal((await page.locator(".turn").boundingBox())?.height, 31);
    await page.getByText("Replay", { exact: true }).waitFor();
  }

  async function checkPlayerViews() {
    assert.deepEqual(await mapColors(true), [true, true]);
    const pov = page.getByRole("checkbox");
    const beforePov = await stage.boundingBox();
    await pov.first().check();
    assert.deepEqual(await mapColors(), [true, false]);
    assert.equal(await page.getByText("40% to win").count(), 0);
    await page.getByText("You", { exact: true }).click();
    assert.deepEqual(await mapColors(false), [false, true]);
    assert.equal(await page.getByText("50% to win").count(), 0);
    assert.deepEqual(await stage.boundingBox(), beforePov);
    await page.keyboard.press("ArrowRight");
    assert(await pov.first().isChecked(), "POV should follow the player when the ranking changes");
    assert.deepEqual(await mapColors(), [false, true]);
    await page.keyboard.press("ArrowLeft");
    assert(await pov.last().isChecked());
    await page.getByRole("button", { name: "Show full map" }).click();
    assert.deepEqual(await mapColors(), [true, true]);
    await page.getByText("50% to win").waitFor();
    for (const player of [0, 1, undefined]) {
      await page.keyboard.press("p");
      assert.deepEqual(await mapColors(), [player !== 1, player !== 0]);
    }
  }

  async function checkPlayback() {
    await page.getByRole("button", { name: "Hide Controls", exact: true }).click();
    assert.equal(await page.getByRole("textbox", { name: "Jump to turn" }).count(), 0);
    await page.getByRole("button", { name: "Show Controls", exact: true }).click();
    assert.equal(await page.locator(".options").count(), 0);
    await options.click();
    await page.getByRole("button", { name: "Hide Bot Thoughts" }).click();
    await holdsStill("a replay", () => page.keyboard.press("ArrowRight"));
    await page.getByText("Turn 4.").waitFor();

    await page.getByRole("button", { name: "Back" }).click();
    await page.getByText("Turn 0.").waitFor();
    await page.getByRole("textbox", { name: "Jump to turn" }).fill("4.");
    await page.keyboard.press("Enter");
    await page.getByText("Turn 4.").waitFor();

    const step = page.getByRole("combobox", { name: "Step by" });
    await step.selectOption({ label: "Turn" });
    await page.keyboard.press("ArrowRight");
    await page.getByText("Turn 5.").waitFor();
    await page.keyboard.press("ArrowLeft");
    await page.getByText("Turn 4.").waitFor();
    await step.selectOption({ label: "Round" });
    await page.keyboard.press("ArrowLeft");
    await page.getByText("Turn 0.").waitFor();
    await step.selectOption({ label: "Move" });
    await page.keyboard.press("ArrowRight");
    await page.getByText("Turn 4.").waitFor();
    await page.keyboard.press("Space");
    await page.getByRole("button", { name: /Pause/ }).waitFor();
    await size(".transport", 240, 39);
    await page.getByRole("button", { name: /Restart/ }).waitFor();
    await size(".transport", 240, 39);
    await page.getByText("Turn 5.").waitFor();
    await page.keyboard.press("Space");
    await page.getByText("Turn 0.").waitFor();
    await page.keyboard.press("Space");
    await page.getByRole("button", { name: "Play", exact: true }).waitFor();

    await page.keyboard.press("Escape");
    await page.waitForURL(`${site}/replays`);
    await page.goto(`${site}/replays/long`);
    await options.click();
    await page.getByRole("button", { name: "Play", exact: true }).click();
    await page.getByRole("button", { name: /Pause/ }).waitFor();
    await size(".transport", 240, 39);
    await page.keyboard.press("Space");
    await page.getByRole("button", { name: "Play", exact: true }).waitFor();
    await page.keyboard.press("Shift+ArrowRight");
    await page.getByText("Turn 5", { exact: true }).waitFor();
    await page.keyboard.press("Control+ArrowRight");
    await page.getByText("Turn 30", { exact: true }).waitFor();
    await step.selectOption({ label: "Round" });
    await page.keyboard.press("ArrowRight");
    await page.getByText("Turn 55", { exact: true }).waitFor();
    await page.keyboard.press("ArrowLeft");
    await page.getByText("Turn 30", { exact: true }).waitFor();

    await page.goto(`${site}/replays/missing`);
    await page.getByText("There is no replay").waitFor();
    await check("missing replay");
  }

  async function checkLobby() {
    await page.goto(`${site}/games/shuai`);
    await page.getByText("Force Start 1 / 2").waitFor();
    await check("lobby");
    await page.getByRole("heading", { name: "Room shuai" }).waitFor();
    const roster = page.locator(".leaderboard tr");
    await roster.first().getByText("Voted").waitFor();
    await roster.last().getByText("Waiting").waitFor();
    const firstSeat = await roster.first().boundingBox();
    const vote = page.locator(".button.force");
    await vote.click();
    send("queue_update", { ...lobby, numForce: [0, 1], isForcing: true });
    await roster.last().getByText("Voted").waitFor();
    assert.deepEqual(await roster.first().boundingBox(), firstSeat);
    assert(sent.includes('["set_force_start","shuai",true]'));
    await vote.click();
    send("queue_update", lobby);
    await roster.last().getByText("Waiting").waitFor();
    assert(sent.includes('["set_force_start","shuai",false]'));
    await font(".button.force", 24, 400);
    await size(".button.force", 254, 48);
    await roster.last().getByText("You: Guest").waitFor();
    const leave = page.getByRole("link", { name: "Leave Room" });
    const places = [vote, leave].map((action) => action.boundingBox());
    const [above, below] = await Promise.all(places);
    assert(above && below && below.y >= above.y + above.height);
    assert.equal(below.x + below.width / 2, above.x + above.width / 2);
    assert.equal(await leave.getAttribute("href"), "/");
    await size(".invite input", 361, 29);
    const invite = page.getByRole("textbox", { name: "Room link" });
    await invite.click();
    assert.equal(
      await invite.evaluate(
        (input) =>
          input instanceof HTMLInputElement &&
          input.selectionStart === 0 &&
          input.selectionEnd === input.value.length,
      ),
      true,
    );
    send("queue_update", { ...lobby, usernames: ["You"], numForce: [] });
    await page.getByText("Waiting for Players...").waitFor();
    await page.getByText("shuai join <weights>", { exact: true }).waitFor();
    assert.equal(await page.getByText(/Force Start/).count(), 0);
    send("queue_update", lobby);
    await page.getByText("Force Start 1 / 2").waitFor();
    assert.equal(await page.locator("code").count(), 0);
    await holdsStill("starting", async () => {
      send("pre_game_start");
      await page.getByText("Game Starting...").waitFor();
    });
  }

  async function checkMatch() {
    send("game_start", start);
    send("game_update", update(1));
    await page.getByText("Turn 0.").waitFor();
    const liveStage = await stage.boundingBox();
    await page.getByRole("button", { name: "Show Bot Thoughts" }).click();
    send("bot_thoughts", 0, { turn: 1, win: 0.5, general: [], moves: [] });
    await page.getByText("50% to win").waitFor();
    assert.deepEqual(await stage.boundingBox(), liveStage);
    await check("game");
    await page.getByText("Playing", { exact: true }).waitFor();
    await size(".leaderboard", 350, 107);
    await page.getByText("You: You", { exact: true }).waitFor();
    await holdsStill("a new turn", async () => {
      send("game_update", { ...update(9), map_diff: [2 + 2 * TILES] });
      await page.getByText("Turn 4.").waitFor();
    });
    // Pick two CSS pixels inside the last column at fractional scale.
    assert.deepEqual(await mapColors(), [true, true]);
    const bounds = await stage.boundingBox();
    assert(bounds);
    const cell = Math.floor((bounds.height * 1.25) / SIZE) / 1.25;
    const edge = {
      x: bounds.x + bounds.width / 2 + (SIZE / 2 - 1) * cell + 2,
      y: bounds.y + bounds.height / 2 + (SIZE / 2 - 0.5) * cell,
    };
    // The general is at the end of the map, so it can only move up or left.
    await page.keyboard.press("w");
    assert(
      sent.includes(`["attack",${TILES - 1},${TILES - 1 - SIZE},false,1]`),
      "no attack was sent",
    );

    await page.mouse.click(edge.x, edge.y);
    await page.keyboard.press("Escape");
    await check("surrender");
    assert(sent.includes(`["attack",${TILES - 1 - SIZE},${TILES - 1},false,2]`));

    await page.getByRole("button", { name: "Surrender" }).click();
    assert(sent.includes('["surrender"]'), "no surrender was sent");
    send("game_lost", { surrender: true });
    await page.getByText("You surrendered.").waitFor();
    send("game_over");
    await page.getByRole("link", { name: "Watch Replay" }).waitFor();
    await page.mouse.move(0, 0);
    await check("game over");
    const results = page.getByRole("dialog");
    assert.equal(await page.locator(".reports > *").count(), 0);
    await results.getByRole("link", { name: "Exit" }).waitFor();
    const popup = await results.boundingBox();
    assert(popup && popup.width >= 240 && popup.width <= 400 && popup.height <= 300);
    await font(".result h2", 32, 700, "Quicksand-Bold");
    await font(".result footer .button", 18, 400);
    await font(".result .exit", 24, 400);
    await font(".result .body", 16, 700);
    assert.equal(await page.getByText("Game Over", { exact: true }).count(), 1);
    const actions = await results.locator("footer .button").evaluateAll((buttons) =>
      buttons.map((button) => {
        const { x, y, width, height } = button.getBoundingClientRect();
        return { center: x + width / 2, y, height, fill: getComputedStyle(button).backgroundColor };
      }),
    );
    assert.equal(actions.length, 3);
    let bottom = 0;
    for (const action of actions) {
      assert.equal(action.center, LAPTOP.width / 2);
      assert.equal(action.fill, "rgb(0, 128, 128)");
      assert(action.y > bottom);
      bottom = action.y + action.height;
    }
    assert.equal(
      await page.getByRole("link", { name: "Watch Replay" }).getAttribute("target"),
      "_blank",
    );
    await page.getByRole("button", { name: "Close" }).click();
    assert.equal(await page.getByRole("dialog").count(), 0);
    await page.getByRole("button", { name: "Hide Bot Thoughts" }).waitFor();
    await page.getByRole("button", { name: "Play Again" }).click();
    await page.getByText("Force Start 1 / 2").waitFor();

    send("game_start", start);
    send("game_update", update(1));
    send("game_won");
    send("game_over");
    await page.getByRole("dialog", { name: "You won!" }).waitFor();
    const win = await results.boundingBox();
    assert(win?.width === 240 && win.height < popup.height);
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
    await page.getByText("Waiting for the players to start.").waitFor();
    assert.equal(await page.getByText(/Force Start/).count(), 0);
    send("game_start", { ...start, playerIndex: -1 });
    send("game_update", update(1));
    await page.getByText("Watching").waitFor();
    await page.getByRole("checkbox").first().check();
    assert.deepEqual(await mapColors(), [true, false]);
    const attacks = sent.filter((event) => event.startsWith('["attack"')).length;
    await page.keyboard.press("w");
    assert.equal(sent.filter((event) => event.startsWith('["attack"')).length, attacks);
    send("game_over");
    await page.getByRole("button", { name: "Watch Next" }).click();
    await page.getByText("Waiting for the players to start.").waitFor();
  }

  await checkMenu();
  await openSavedReplay();
  await checkReplayLayout();
  await checkPlayerViews();
  await checkPlayback();
  await checkLobby();
  await checkMatch();
  await checkSpectator();

  assert.deepEqual(
    [...errors].map(([error, width]) => `${error}${width ? ` at ${width}px` : ""}`),
    [],
  );
} finally {
  await browser.close();
}
