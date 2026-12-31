import { FOG, FOG_OBSTACLE, MOUNTAIN, neighbors } from "./board.ts";
import type { Attack, Cursor } from "./cursor.ts";
import type { Frame } from "./frame.ts";
import { BOARD } from "./theme.ts";

/** What a bot reports about its last decision. */
export type Thoughts = {
  turn: number;
  /** The chance that the bot wins. */
  win: number;
  /** How likely each tile is to hold the general of the opponent. */
  general: number[];
  /** The best moves. No attack means to wait. */
  moves: { attack: Attack | null; chance: number }[];
};

/** What lies over the board. */
export type Marks = {
  cursor?: Cursor | undefined;
  queue?: Attack[];
  /** The tile under the mouse, if a click there does something. */
  hover?: number | undefined;
  /** What bots think, by player. */
  thoughts?: [player: number, thoughts: Thoughts][];
};

/** Where the map's top left corner is on the canvas, and how wide a tile is. */
export type Camera = { x: number; y: number; cell: number };

// Icons are strokes on a tile of 32 units.
const ICONS = {
  crown: new Path2D(
    "M9 25V20H23V25ZM9 20L7 11L12.5 15.5L16 8L19.5 15.5L25 11L23 20M7 11a1.5 1.5 0 1 1 .01 0" +
      "M16 8a1.5 1.5 0 1 1 .01 0M25 11a1.5 1.5 0 1 1 .01 0",
  ),
  city: new Path2D(
    "M16 4V7M11 13a5 6 0 0 1 10 0ZM12 13V18M16 13V18M20 13V18M5 21L8 18H24L27 21Z" +
      "M7 21V27H13V25.5a3 3 0 0 1 6 0V27H25V21",
  ),
  mountain: new Path2D("M5 25L13 9L19 21M17 17L20 13L27 25"),
  /** Something under the fog that armies cannot cross, which can be a city. */
  unknown: new Path2D(
    "M5 25L13 9L19 21M17 17L20 13L27 25M17.5 7.5a2 2 0 1 1 3 1.7q-1 .6-1 1.8M19.5 12.6v.4",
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

function drawText(context: CanvasRenderingContext2D, text: string) {
  context.font = "700 13px Quicksand, sans-serif";
  context.lineWidth = 2.5;
  context.strokeStyle = BOARD.outline;
  context.strokeText(text, 16, 16, 30);
  context.fillStyle = BOARD.mark;
  context.fillText(text, 16, 16, 30);
}

/** Returns the width of a border: a whole number of pixels, which grows with the tile. */
function line(cell: number): number {
  return (Math.max(1, Math.round(cell / 32)) * 32) / cell;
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
    // The middle of an odd line belongs in the middle of a pixel, or it blurs over two.
    const isOdd = Math.round((line(cell) * cell) / 32) % 2 === 1;
    const shift = isOdd ? -16 / cell : 0;
    context.strokeRect(shift, shift, 32, 32);
  }
  const shape = icon(board, tile, sets);
  if (shape) {
    context.lineWidth = 1.2;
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
  cell: number,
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
        if (isNamed) drawText(context, percent);
      } else if (isNamed) {
        const inset = line(cell);
        const top = (Math.round((22 * cell) / 32) * 32) / cell;
        context.fillRect(inset, top, 32 - 2 * inset, 32 - inset - top);
        context.font = "700 8px Quicksand, sans-serif";
        context.fillStyle = BOARD.mark;
        context.fillText(percent, 16, 27.5);
      }
    });
  }
}

/** Draws a pause in the corner of the general, as tall as the chance to make no move. */
function drawPause(context: CanvasRenderingContext2D, chance: number) {
  const height = 4 + 8 * chance;
  context.lineWidth = 2;
  context.strokeStyle = BOARD.mark;
  context.fillStyle = BOARD.thought;
  for (const x of [23, 27.5]) {
    context.strokeRect(x, 3, 2, height);
    context.fillRect(x, 3, 2, height);
  }
}

/** Draws what each bot may do next. */
function drawMoves(
  context: CanvasRenderingContext2D,
  board: Frame,
  bots: Marks["thoughts"],
  at: At,
) {
  for (const [player, { moves }] of bots ?? []) {
    // A full and a half move over the same edge are one triangle.
    const options = new Map<string, { attack: Attack | null; chance: number; half: number }>();
    for (const { attack, chance } of moves) {
      const key = attack ? `${attack.start} ${attack.end}` : "";
      const option = options.get(key) ?? { attack, chance: 0, half: 0 };
      option.chance += chance;
      if (attack?.half) option.half += chance;
      options.set(key, option);
    }
    const home = board.generals[player] ?? -1;
    for (const option of options.values()) {
      const { attack, chance } = option;
      if (chance < SHOWN_CHANCE) continue;
      if (attack) {
        const isMet = options.has(`${attack.end} ${attack.start}`);
        const size = 2.5 + 5.5 * chance;
        const half = 2 * option.half > chance;
        at(attack.start, () => {
          faceEdge(context, board, attack);
          // An option in the other direction needs the other half of the edge.
          if (isMet) context.translate(0, 8);
          drawTriangle(context, { tip: 0.75 * size, size, half }, BOARD.thought, BOARD.mark);
        });
      } else if (home >= 0) at(home, () => drawPause(context, chance));
    }
  }
}

/** Shows which army the user holds, with the glow of the site. */
function drawSelection(context: CanvasRenderingContext2D, cell: number) {
  context.lineWidth = 2 * line(cell);
  context.strokeStyle = BOARD.mark;
  context.shadowColor = BOARD.mark;
  // The blur is in pixels of the canvas, whatever the scale.
  context.shadowBlur = 0.4 * cell;
  context.strokeRect(0, 0, 32, 32);
}

/** Frames the tile that a click would select or move to. */
function drawHover(context: CanvasRenderingContext2D, cell: number) {
  context.lineWidth = 2 * line(cell);
  context.strokeStyle = BOARD.mark;
  context.strokeRect(0, 0, 32, 32);
}

/** Draws the board, and what lies over it, on a canvas of device pixels. */
export function drawBoard(
  context: CanvasRenderingContext2D,
  board: Frame,
  colors: string[],
  { cursor, queue = [], hover, thoughts = [] }: Marks,
  camera: Camera,
) {
  const sets: Sets = {
    cities: new Set(board.cities),
    reachable: new Set(cursor ? neighbors(board, cursor.tile) : []),
    generals: new Set(board.generals),
  };
  const { x, y, cell } = camera;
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
  if (reports.length) drawGuesses(context, board, reports, cell, at);
  if (cursor) at(cursor.tile, () => drawSelection(context, cell));
  for (const [tile, army] of board.armies.entries()) {
    // The site also replaces the number, because the next move takes half of it.
    if (cursor?.half && tile === cursor.tile) at(tile, () => drawText(context, "50%"));
    else if (army) at(tile, () => drawText(context, String(army)));
  }
  drawMoves(context, board, thoughts, at);
  for (const order of queue) at(order.start, () => drawOrder(context, board, order));
  if (hover !== undefined && hover !== cursor?.tile) at(hover, () => drawHover(context, cell));
  context.restore();
}
