import type { Live } from "./game/live.svelte.ts";
import type { Playback } from "./game/playback.svelte.ts";

/** What the keys do to the map. The map component has these functions. */
type Camera = {
  fit: () => void;
  zoom: (factor: number) => void;
  setZoom: (preset: 1 | 2 | 3) => void;
  centerOn: (tile: number) => void;
};

/** One line of the controls, and what it does. */
type Key<Target> = {
  /** The keys as the site names them. */
  label: string;
  does: string;
  codes: string[];
  run: (target: Target, event: KeyboardEvent) => void;
};

const DIRECTIONS: Record<string, [number, number]> = {
  KeyW: [0, -1],
  ArrowUp: [0, -1],
  KeyI: [0, -1],
  KeyA: [-1, 0],
  ArrowLeft: [-1, 0],
  KeyJ: [-1, 0],
  KeyS: [0, 1],
  ArrowDown: [0, 1],
  KeyK: [0, 1],
  KeyD: [1, 0],
  ArrowRight: [1, 0],
  KeyL: [1, 0],
};
const MOVES = ["KeyW", "KeyA", "KeyS", "KeyD", "ArrowUp", "ArrowLeft", "ArrowDown", "ArrowRight"];

function moveBy(live: Live, event: KeyboardEvent, onlyCursor: boolean) {
  live.move(...(DIRECTIONS[event.code] ?? [0, 0]), onlyCursor);
}

/** How many updates an arrow key steps over: half a turn, five turns or a round. */
function stride(event: KeyboardEvent): number {
  if (event.ctrlKey) return 50;
  return event.shiftKey ? 10 : 1;
}

export const MAP_KEYS: Key<Camera>[] = [
  { label: "C", does: "Center the map", codes: ["KeyC"], run: (map) => map.fit() },
  { label: "9", does: "Zoom out", codes: ["Digit9"], run: (map) => map.zoom(1 / 1.2) },
  { label: "0", does: "Zoom in", codes: ["Digit0"], run: (map) => map.zoom(1.2) },
  {
    label: "1 2 3",
    does: "Zoom to a preset",
    codes: ["Digit1", "Digit2", "Digit3"],
    run: (map, { code }) => map.setZoom(code === "Digit1" ? 1 : code === "Digit2" ? 2 : 3),
  },
];

export type Playing = { live: Live; map: Camera; askSurrender: () => void };

export const PLAY_KEYS: Key<Playing>[] = [
  {
    label: "W A S D",
    does: "Move the army. The arrow keys also work. Hold Shift to move only the selection",
    codes: MOVES,
    run: ({ live }, event) => moveBy(live, event, event.shiftKey),
  },
  {
    label: "I J K L",
    does: "Move only the selection",
    codes: ["KeyI", "KeyJ", "KeyK", "KeyL"],
    run: ({ live }, event) => moveBy(live, event, true),
  },
  {
    label: "Z",
    does: "Move half of the army, or click the tile again",
    codes: ["KeyZ"],
    run: ({ live }) => live.toggleHalf(),
  },
  { label: "E", does: "Undo the last move", codes: ["KeyE"], run: ({ live }) => live.undo() },
  { label: "Q", does: "Clear all queued moves", codes: ["KeyQ"], run: ({ live }) => live.clear() },
  { label: "Space", does: "Deselect", codes: ["Space"], run: ({ live }) => live.deselect() },
  {
    label: "G",
    does: "Select your general and center on it",
    codes: ["KeyG"],
    run: ({ live, map }) => {
      live.selectHome();
      if (live.home !== undefined) map.centerOn(live.home);
    },
  },
  {
    label: "H",
    does: "Select your general",
    codes: ["KeyH"],
    run: ({ live }) => live.selectHome(),
  },
  {
    label: "Esc",
    does: "Surrender",
    codes: ["Escape"],
    run: ({ askSurrender }) => askSurrender(),
  },
];

export const REPLAY_KEYS: Key<{ playback: Playback; exit: () => void }>[] = [
  { label: "Esc", does: "Exit replay", codes: ["Escape"], run: ({ exit }) => exit() },
  {
    label: "P",
    does: "Cycle through player views and the full map",
    codes: ["KeyP"],
    run: ({ playback }) => playback.cyclePov(),
  },
  {
    label: "Space",
    does: "Toggle auto play",
    codes: ["Space"],
    run: ({ playback }) => playback.toggle(),
  },
  {
    label: "\u2190",
    does: "Back. Hold Shift for 5 turns or Ctrl for 25",
    codes: ["ArrowLeft", "KeyA"],
    run: ({ playback }, event) => playback.step(-stride(event)),
  },
  {
    label: "\u2192",
    does: "Next move, also with Shift or Ctrl",
    codes: ["ArrowRight", "KeyD"],
    run: ({ playback }, event) => playback.step(stride(event)),
  },
];

/** Runs the key that an event names, unless a dialog or a control needs it. */
export function press<Target>(keys: Key<Target>[], target: Target, event: KeyboardEvent) {
  if (event.defaultPrevented || event.altKey || event.metaKey) return;
  if (document.querySelector("dialog[open]")) return;
  const element = event.target;
  if (element instanceof HTMLElement) {
    if (
      element.isContentEditable ||
      element.matches("input:not([type=checkbox]), textarea, select")
    )
      return;
    if (event.code === "Space" && element.matches("button, [type=checkbox]")) return;
  }
  // Only the strides of a replay use Ctrl. The browser keeps the rest, such as Ctrl+C.
  if (event.ctrlKey && !event.code.startsWith("Arrow")) return;
  const key = keys.find(({ codes }) => codes.includes(event.code));
  if (!key) return;
  event.preventDefault();
  key.run(target, event);
}
