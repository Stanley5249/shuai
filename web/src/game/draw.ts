import { FOG, FOG_OBSTACLE, MOUNTAIN, neighbors } from "./board.ts";
import type { Attack, Cursor } from "./cursor.ts";
import type { Frame } from "./frame.ts";
import { BOARD, numberSize } from "./theme.ts";

/** What a bot reports about its last decision. */
export type Thoughts = {
  turn: number;
  /** The chance that the bot wins, unless a plan decided the move. */
  win: number | null;
  /** How likely each tile is to hold the general of the opponent. */
  general: number[];
  /** The best moves. No attack means to wait. A search also gives the chance before it. */
  moves: { attack: Attack | null; chance: number; prior?: number | null }[];
  /** The tiles that the army of a plan visits, from the one that it leaves first. */
  path?: number[];
};

/** What lies over the board. */
export type Marks = {
  cursor?: Cursor | undefined;
  queue?: Attack[];
  /** What bots think, by player. */
  thoughts?: [player: number, thoughts: Thoughts][];
};

/** Where the map's top left corner is on the canvas, and how wide a tile is. */
export type Camera = { x: number; y: number; cell: number };

// Icons are thin strokes on a tile of 32 units, with the proportions of the site, so that a map full
// of mountains stays quiet behind the numbers.
const ICONS = {
  crown: new Path2D(
    "M8 25.5V21.5H24V25.5ZM8 23.5H24M8 21.5L6 14.5L11.6 17L16 10.5L20.4 17L26 14.5L24 21.5" +
      "M6 14.5a1.3 1.3 0 1 1 .01 0M16 10.5a1.3 1.3 0 1 1 .01 0M26 14.5a1.3 1.3 0 1 1 .01 0",
  ),
  city: new Path2D(
    "M16 4V6.5M11.5 11.5a4.5 5 0 0 1 9 0ZM12.5 11.5V16.7M19.5 11.5V16.7" +
      "M6.5 20V18.7L16 15.3L25.5 18.7V20ZM8 20V27H13V24a3 3 0 0 1 6 0V27H24V20",
  ),
  mountain: new Path2D("M4.5 24L12 9.5L19 21M17.3 18L21 13.5L28 24"),
  /** Something under the fog that armies cannot cross, which can be a city. */
  unknown: new Path2D(
    "M4.5 24L12 9.5L19 21M17.3 18L21 13.5L28 24M15.3 10a1.7 1.7 0 1 1 2.5 1.6q-.9 .5 -.9 1.4" +
      "M16.9 14.8v.3",
  ),
};

/** Less likely thoughts would only fill the board. */
const SHOWN_CHANCE = 0.02;

type Sets = { cities: Set<number>; generals: Set<number>; reachable: Set<number> };

function background(board: Frame, tile: number, colors: string[], sets: Sets): string {
  const terrain = board.terrain[tile] ?? FOG;
  if (terrain >= 0) return colors[terrain] ?? BOARD.empty;
  if (terrain === FOG || terrain === FOG_OBSTACLE) return BOARD.fog;
  if (terrain === MOUNTAIN) return BOARD.mountain;
  return sets.cities.has(tile) || board.armies[tile] ? BOARD.neutral : BOARD.empty;
}

function icon(board: Frame, tile: number, sets: Sets): Path2D | undefined {
  const terrain = board.terrain[tile];
  if (terrain === MOUNTAIN) return ICONS.mountain;
  if (terrain === FOG_OBSTACLE) return ICONS.unknown;
  if (sets.generals.has(tile)) return ICONS.crown;
  return sets.cities.has(tile) ? ICONS.city : undefined;
}

function drawText(context: CanvasRenderingContext2D, text: string, size: number) {
  context.font = `700 ${size}px Quicksand, sans-serif`;
  context.lineWidth = size / 5;
  context.strokeStyle = BOARD.outline;
  context.strokeText(text, 16, 16, 30);
  context.fillStyle = BOARD.mark;
  context.fillText(text, 16, 16, 30);
}

/** Returns the width of a border in units of the tile: two pixels of the screen at every zoom. */
function line(cell: number): number {
  return (2 * 32) / cell;
}

const isFog = (terrain: number | undefined) =>
  terrain === undefined || terrain === FOG || terrain === FOG_OBSTACLE;

function drawGround(
  context: CanvasRenderingContext2D,
  board: Frame,
  tile: number,
  colors: string[],
  sets: Sets,
) {
  context.fillStyle = background(board, tile, colors, sets);
  context.fillRect(0, 0, 32, 32);
  const terrain = board.terrain[tile];
  if (!isFog(terrain) && terrain !== MOUNTAIN && sets.reachable.has(tile)) {
    context.fillStyle = BOARD.reachable;
    context.fillRect(0, 0, 32, 32);
  }
}

/** Draws the grid and the icon of a tile, after the ground of all tiles, which would cover them. */
function drawFeatures(
  context: CanvasRenderingContext2D,
  board: Frame,
  tile: number,
  cell: number,
  sets: Sets,
) {
  context.strokeStyle = BOARD.line;
  if (!isFog(board.terrain[tile])) {
    context.lineWidth = line(cell);
    context.strokeRect(0, 0, 32, 32);
  }
  const shape = icon(board, tile, sets);
  if (shape) {
    context.lineWidth = 0.9;
    context.stroke(shape);
  }
}

/** Draws a triangle that points along the x axis. It is hollow if only half of the army moves. */
function drawTriangle(
  context: CanvasRenderingContext2D,
  { tip, size, half }: { tip: number; size: number; half: boolean },
  color: string,
  outline: string,
) {
  const back = tip - 1.5 * size;
  context.beginPath();
  context.moveTo(back, -size);
  context.lineTo(tip, 0);
  context.lineTo(back, size);
  context.closePath();
  const ring = half ? 0.8 + 0.2 * size : 0;
  context.lineWidth = ring + 2;
  context.strokeStyle = outline;
  context.stroke();
  context.lineWidth = ring;
  context.strokeStyle = context.fillStyle = color;
  if (half) context.stroke();
  else context.fill();
}

/** Moves the origin to the edge that an army crosses, with the x axis in its direction. */
function faceEdge(context: CanvasRenderingContext2D, board: Frame, { start, end }: Attack) {
  const dx = (end % board.width) - (start % board.width);
  const dy = Math.floor(end / board.width) - Math.floor(start / board.width);
  context.translate(16 + 16 * dx, 16 + 16 * dy);
  context.rotate(Math.atan2(dy, dx));
}

/** Draws a queued move of the user, inside the tile that the army leaves, as on the site. */
function drawOrder(context: CanvasRenderingContext2D, board: Frame, attack: Attack) {
  faceEdge(context, board, attack);
  context.beginPath();
  context.moveTo(-11, 0);
  context.lineTo(-7, 0);
  for (const [width, color] of [
    [3.8, BOARD.outline],
    [1.8, BOARD.mark],
  ] as const) {
    context.lineWidth = width;
    context.strokeStyle = color;
    context.stroke();
  }
  drawTriangle(context, { tip: -1.5, size: 3.6, half: attack.half }, BOARD.mark, BOARD.outline);
}

/** Moves the origin to the corner of a tile while it draws there. */
type At = (tile: number, draw: () => void) => void;

/** How many tiles of each bot have a percentage. More of them would fill the board. */
const NAMED_GUESSES = 3;

/**
 * Shows where each bot expects a general. Fog has a tint, strongest on the likeliest tile, so the
 * shape of a vague guess stays visible. A tint would dirty the colors of tiles in sight, so these
 * only have a label.
 */
function drawGuesses(
  context: CanvasRenderingContext2D,
  board: Frame,
  bots: Thoughts[],
  { cell, size }: { cell: number; size: number },
  at: At,
) {
  const guesses = new Map<number, { strength: number; chance: number; isNamed: boolean }>();
  for (const { general } of bots) {
    const likely = [...general.entries()]
      .filter(([, chance]) => chance >= SHOWN_CHANCE)
      .toSorted(([, one], [, other]) => other - one);
    const most = likely[0]?.[1] ?? 1;
    for (const [rank, [tile, chance]] of likely.entries()) {
      const strength = chance / most;
      if (strength <= (guesses.get(tile)?.strength ?? 0)) continue;
      guesses.set(tile, { strength, chance, isNamed: rank < NAMED_GUESSES });
    }
  }
  for (const [tile, { strength, chance, isNamed }] of guesses) {
    at(tile, () => {
      const percent = `${Math.round(100 * chance)}%`;
      context.fillStyle = BOARD.thought;
      if (isFog(board.terrain[tile])) {
        context.globalAlpha = 0.15 + 0.5 * strength;
        context.fillRect(0, 0, 32, 32);
        context.globalAlpha = 1;
        if (isNamed) drawText(context, percent, size);
      } else if (isNamed) {
        const inset = line(cell);
        const top = (Math.round((22 * cell) / 32) * 32) / cell;
        context.fillRect(inset, top, 32 - 2 * inset, 32 - inset - top);
        // The strip shrinks with the tile, so its text cannot stop at the smallest size.
        context.font = `700 ${Math.min((2 / 3) * size, 8)}px Quicksand, sans-serif`;
        context.fillStyle = BOARD.mark;
        context.fillText(percent, 16, 27.5);
      }
    });
  }
}

/** Draws a pause in the corner of the general, as tall as the chance to make no move. */
function drawPause(context: CanvasRenderingContext2D, chance: number, color: string) {
  const height = 4 + 8 * chance;
  context.lineWidth = 2;
  context.strokeStyle = BOARD.mark;
  context.fillStyle = color;
  for (const x of [23, 27.5]) {
    context.strokeRect(x, 3, 2, height);
    context.fillRect(x, 3, 2, height);
  }
}

/**
 * Draws a dot on each border that the army of a plan crosses after its next move. A later dot is
 * smaller. An army that comes back over a border has one dot there until it crosses.
 */
function drawPath(
  context: CanvasRenderingContext2D,
  board: Frame,
  { moves, path = [] }: Thoughts,
  at: At,
) {
  const crossed = new Set<string>();
  for (const [step, end] of path.slice(1).entries()) {
    const start = path[step] ?? end;
    const border = `${Math.min(start, end)} ${Math.max(start, end)}`;
    if (crossed.has(border)) continue;
    crossed.add(border);
    // A triangle marks the next move, unless the bot waits.
    if (step === 0 && moves[0]?.attack) continue;
    at(start, () => {
      faceEdge(context, board, { start, end, half: false });
      context.beginPath();
      context.arc(0, 0, Math.max(4.4 - 0.2 * step, 2.4), 0, 2 * Math.PI);
      context.lineWidth = 2;
      context.strokeStyle = BOARD.mark;
      context.stroke();
      context.fillStyle = BOARD.thought;
      context.fill();
    });
  }
}

/**
 * Draws what each bot may do next. If the search chose another move than the network, the favorite
 * of the network is gray and as large as the network likes it.
 */
function drawMoves(
  context: CanvasRenderingContext2D,
  board: Frame,
  bots: Marks["thoughts"],
  at: At,
) {
  for (const [player, { moves }] of bots ?? []) {
    // A full and a half move over the same edge are one triangle.
    const options = new Map<
      string,
      { attack: Attack | null; chance: number; half: number; prior: number }
    >();
    for (const { attack, chance, prior } of moves) {
      const key = attack ? `${attack.start} ${attack.end}` : "";
      const option = options.get(key) ?? { attack, chance: 0, half: 0, prior: 0 };
      option.chance += chance;
      option.prior += prior ?? 0;
      if (attack?.half) option.half += chance;
      options.set(key, option);
    }
    const ranked = [...options.values()].toSorted((one, other) => other.chance - one.chance);
    const favorite = ranked.toSorted((one, other) => other.prior - one.prior)[0];
    const overruled = favorite?.prior && favorite !== ranked[0] ? favorite : undefined;
    const home = board.generals[player] ?? -1;
    for (const option of ranked) {
      const { attack } = option;
      const chance = option === overruled ? option.prior : option.chance;
      const color = option === overruled ? BOARD.overruled : BOARD.thought;
      if (chance < SHOWN_CHANCE) continue;
      if (attack) {
        const isMet = options.has(`${attack.end} ${attack.start}`);
        const size = 2.5 + 5.5 * chance;
        const half = 2 * option.half > option.chance;
        at(attack.start, () => {
          faceEdge(context, board, attack);
          // An option in the other direction needs the other half of the edge.
          if (isMet) context.translate(0, 8);
          drawTriangle(context, { tip: 0.75 * size, size, half }, color, BOARD.mark);
        });
      } else if (home >= 0) at(home, () => drawPause(context, chance, color));
    }
  }
}

/** Shows which army the user holds, with the glow of the site. */
function drawSelection(context: CanvasRenderingContext2D, cell: number) {
  context.lineWidth = line(cell);
  context.strokeStyle = BOARD.mark;
  context.shadowColor = BOARD.mark;
  // The blur is in pixels of the canvas, whatever the scale.
  context.shadowBlur = 0.4 * cell;
  context.strokeRect(0, 0, 32, 32);
}

/** Draws the board, and what lies over it, on a canvas with `ratio` pixels per CSS pixel. */
export function drawBoard(
  context: CanvasRenderingContext2D,
  board: Frame,
  colors: string[],
  { cursor, queue = [], thoughts = [] }: Marks,
  camera: Camera,
  ratio: number,
) {
  const sets: Sets = {
    cities: new Set(board.cities),
    reachable: new Set(cursor ? neighbors(board, cursor.tile) : []),
    generals: new Set(board.generals),
  };
  const { x, y, cell } = camera;
  const size = numberSize(cell, ratio);
  context.save();
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.lineJoin = "round";
  context.translate(x, y);
  context.scale(cell / 32, cell / 32);
  const at: At = (tile, draw) => {
    context.save();
    context.translate((tile % board.width) * 32, Math.floor(tile / board.width) * 32);
    draw();
    context.restore();
  };
  for (const tile of board.terrain.keys()) {
    at(tile, () => drawGround(context, board, tile, colors, sets));
  }
  for (const tile of board.terrain.keys()) {
    at(tile, () => drawFeatures(context, board, tile, cell, sets));
  }
  const reports = thoughts.map(([, each]) => each);
  if (reports.length) drawGuesses(context, board, reports, { cell, size }, at);
  if (cursor) at(cursor.tile, () => drawSelection(context, cell));
  for (const [tile, army] of board.armies.entries()) {
    // The site also replaces the number, because the next move takes half of it.
    if (cursor?.half && tile === cursor.tile) at(tile, () => drawText(context, "50%", size));
    else if (army) at(tile, () => drawText(context, String(army), size));
  }
  for (const report of reports) drawPath(context, board, report, at);
  drawMoves(context, board, thoughts, at);
  for (const order of queue) at(order.start, () => drawOrder(context, board, order));
  context.restore();
}
