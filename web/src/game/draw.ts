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

const ARROWS = [
  { x: 0.87, y: 0.5, angle: 0 },
  { x: 0.5, y: 0.88, angle: Math.PI / 2 },
  { x: 0.12, y: 0.5, angle: Math.PI },
  { x: 0.5, y: 0.12, angle: -Math.PI / 2 },
];
const ARROW = new Path2D("M-4 -3.5L3 0L-4 3.5Z");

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

function drawText(context: CanvasRenderingContext2D, text: string, y = 16) {
  context.lineWidth = 2.5;
  context.strokeStyle = BOARD.outline;
  context.strokeText(text, 16, y, 30);
  context.fillStyle = BOARD.mark;
  context.fillText(text, 16, y, 30);
}

/** Returns the width of a border: a whole number of pixels, which grows with the tile. */
function line(cell: number): number {
  return (Math.max(1, Math.round(cell / 32)) * 32) / cell;
}

function drawTile(
  context: CanvasRenderingContext2D,
  board: Frame,
  tile: number,
  colors: string[],
  cell: number,
  sets: Sets,
) {
  context.fillStyle = background(board, tile, colors, sets);
  context.fillRect(0, 0, 32, 32);
  const terrain = board.terrain[tile] ?? FOG;
  if (terrain !== FOG && terrain !== FOG_OBSTACLE) {
    context.lineWidth = line(cell);
    context.strokeStyle = BOARD.line;
    context.strokeRect(0, 0, 32, 32);
  }
  if (terrain !== MOUNTAIN && sets.reachable.has(tile)) {
    context.fillStyle = BOARD.reachable;
    context.fillRect(0, 0, 32, 32);
  }
  const shape = icon(board, tile, sets);
  if (shape) {
    context.lineWidth = 1.2;
    context.strokeStyle = BOARD.line;
    context.stroke(shape);
  }
}

function drawArrow(
  context: CanvasRenderingContext2D,
  board: Frame,
  { start, end }: Pick<Attack, "start" | "end">,
  color: string,
  outline: string,
) {
  if (board.width <= 0) return;
  const dr = Math.floor(end / board.width) - Math.floor(start / board.width);
  const dc = (end % board.width) - (start % board.width);
  const dir =
    dr === 0 && dc === 1
      ? 0
      : dr === 1 && dc === 0
        ? 1
        : dr === 0 && dc === -1
          ? 2
          : dr === -1 && dc === 0
            ? 3
            : -1;
  const arrow = ARROWS[dir];
  if (!arrow) return;
  context.translate(arrow.x * 32, arrow.y * 32);
  context.rotate(arrow.angle);
  context.lineWidth = 1.5;
  context.strokeStyle = outline;
  context.stroke(ARROW);
  context.fillStyle = color;
  context.fill(ARROW);
}

/** Moves the origin to the corner of a tile while it draws there. */
type At = (tile: number, draw: () => void) => void;

/** What an arrow or a pause stands for: the ways to make one move, with their chances together. */
type Option = { chance: number; half: number };

/**
 * Tints where a general may be. A tile that several bots suspect shows the highest chance, and a
 * tile with an army keeps its number instead of a percentage.
 */
function drawGuesses(
  context: CanvasRenderingContext2D,
  board: Frame,
  thoughts: Thoughts[],
  at: At,
) {
  for (const tile of board.terrain.keys()) {
    const chance = Math.max(...thoughts.map(({ general }) => general[tile] ?? 0));
    if (chance < SHOWN_CHANCE) continue;
    at(tile, () => {
      // Even a certain guess leaves the owner and the crown of the tile visible.
      context.globalAlpha = 0.25 + 0.45 * chance;
      context.fillStyle = BOARD.thought;
      context.fillRect(0, 0, 32, 32);
      context.globalAlpha = 1;
      if (!board.armies[tile]) drawText(context, `${Math.round(100 * chance)}%`);
    });
  }
}

/**
 * Draws a move as a wedge on the edge that the army crosses. Its width is the chance, so a certain
 * move spans the edge. It is hollow if the bot rather moves half of the army.
 */
function drawWedge(
  context: CanvasRenderingContext2D,
  board: Frame,
  { start, end }: Pick<Attack, "start" | "end">,
  { chance, half }: Option,
) {
  const [dx, dy] = [
    (end % board.width) - (start % board.width),
    Math.floor(end / board.width) - Math.floor(start / board.width),
  ];
  if (Math.abs(dx) + Math.abs(dy) !== 1) return;
  const isHalf = 2 * half > chance;
  context.translate(16 + 16 * dx, 16 + 16 * dy);
  context.rotate(Math.atan2(dy, dx));
  const width = 2.5 + 11.5 * chance;
  context.beginPath();
  context.moveTo(-7, -width);
  context.lineTo(0, 0);
  context.lineTo(-7, width);
  context.closePath();
  context.lineWidth = 2;
  context.strokeStyle = isHalf ? BOARD.thought : BOARD.mark;
  context.stroke();
  context.fillStyle = isHalf ? BOARD.mark : BOARD.thought;
  context.fill();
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
    // A full and a half move over the same edge are one arrow.
    const options = new Map<string, Option & { attack: Attack | null }>();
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
      if (attack) at(attack.start, () => drawWedge(context, board, attack, option));
      else if (home >= 0) at(home, () => drawPause(context, chance));
    }
  }
}

function drawOrders(
  context: CanvasRenderingContext2D,
  board: Frame,
  queue: Attack[],
  cursor: Cursor | undefined,
  cell: number,
  at: At,
) {
  for (const { start, end } of queue) {
    at(start, () => drawArrow(context, board, { start, end }, BOARD.mark, BOARD.outline));
  }

  if (!cursor) return;
  at(cursor.tile, () => {
    context.lineWidth = 2 * line(cell);
    context.strokeStyle = BOARD.mark;
    context.strokeRect(0, 0, 32, 32);
    if (cursor.half) drawText(context, "50%", 26);
  });
}

/** Draws the board, and what lies over it, on a canvas of device pixels. */
export function drawBoard(
  context: CanvasRenderingContext2D,
  board: Frame,
  colors: string[],
  { cursor, queue = [], thoughts = [] }: Marks,
  camera: Camera,
) {
  const sets: Sets = {
    cities: new Set(board.cities),
    reachable: new Set(cursor ? neighbors(board, cursor.tile) : []),
    generals: new Set(board.generals),
  };
  const { x, y, cell } = camera;
  context.save();
  context.font = "700 13px Quicksand, sans-serif";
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
    at(tile, () => drawTile(context, board, tile, colors, cell, sets));
  }
  const reports = thoughts.map(([, each]) => each);
  if (reports.length) drawGuesses(context, board, reports, at);
  for (const [tile, army] of board.armies.entries()) {
    if (army) at(tile, () => drawText(context, String(army)));
  }
  drawMoves(context, board, thoughts, at);
  drawOrders(context, board, queue, cursor, cell, at);
  context.restore();
}
