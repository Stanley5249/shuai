<script lang="ts">
  import { untrack } from "svelte";
  import { devicePixelRatio, innerHeight, innerWidth } from "svelte/reactivity/window";
  import { drawBoard } from "../game/draw.ts";
  import type { Camera, Marks } from "../game/draw.ts";
  import type { Frame } from "../game/frame.ts";

  type Props = {
    board: Frame;
    /** Each player's color. */
    colors: string[];
    marks: Marks;
    onpick?: ((tile: number) => void) | undefined;
  };
  let { board, colors, marks, onpick }: Props = $props();

  const ZOOM = { min: 10, max: 80 };
  /** Larger tiles only make the way of the mouse longer. */
  const LARGEST_FIT = 48;
  const ZOOM_PRESETS: Record<1 | 2 | 3, number> = { 1: 24, 2: 36, 3: 52 };
  /** How far the pointer moves, in pixels, before a click becomes a drag. */
  const DRAG = 5;

  let canvas: HTMLCanvasElement;
  /** Fills what the controls leave free. The map starts there, and can move under them. */
  let stage = $state<HTMLElement>();
  let size = $state<DOMRectReadOnly>();
  const free = $derived(size && stage ? stage.getBoundingClientRect() : new DOMRect());
  const center = $derived({ x: free.x + free.width / 2, y: free.y + free.height / 2 });
  const width = $derived(innerWidth.current ?? 0);
  const height = $derived(innerHeight.current ?? 0);
  /** Device pixels per CSS pixel. It also changes with the zoom of the browser. */
  const ratio = $derived(devicePixelRatio.current ?? 1);
  /** Where the user moved the map, or `undefined` to fit it on the stage. */
  let moved = $state.raw<Camera>();
  let drag: { x: number; y: number; camera: Camera; moving: boolean } | undefined;
  let frame = 0;

  const fitted = $derived.by((): Camera => {
    const boardW = Math.max(board.width, 1);
    const boardH = Math.max(board.height, 1);
    const largest = Math.floor(Math.min(free.width / boardW, free.height / boardH));
    const cell = Math.min(Math.max(largest, ZOOM.min), LARGEST_FIT);
    const spare = free.right - boardW * cell;
    return {
      // In the middle of the window, or as near as the blocks beside it allow.
      x: Math.max(free.x, Math.min((width - boardW * cell) / 2, spare)),
      y: center.y - (boardH * cell) / 2,
      cell,
    };
  });
  const camera = $derived(moved ?? fitted);

  export function fit() {
    moved = undefined;
  }

  export function centerOn(tile: number) {
    const { cell } = camera;
    moved = {
      x: center.x - ((tile % board.width) + 0.5) * cell,
      y: center.y - (Math.floor(tile / board.width) + 0.5) * cell,
      cell,
    };
  }

  export function zoom(factor: number, x = center.x, y = center.y) {
    const wanted = factor > 1 ? Math.ceil(camera.cell * factor) : Math.floor(camera.cell * factor);
    const cell = Math.min(Math.max(wanted, ZOOM.min), ZOOM.max);
    const scale = cell / camera.cell;
    moved = { x: x - (x - camera.x) * scale, y: y - (y - camera.y) * scale, cell };
  }

  export function setZoom(preset: 1 | 2 | 3) {
    const cell = ZOOM_PRESETS[preset];
    const scale = cell / camera.cell;
    moved = {
      x: center.x - (center.x - camera.x) * scale,
      y: center.y - (center.y - camera.y) * scale,
      cell,
    };
  }

  function render() {
    frame = 0;
    const context = canvas.getContext("2d");
    if (!context) return;
    context.clearRect(0, 0, canvas.width, canvas.height);
    const { x, y, cell } = camera;
    const scaled = { x: x * ratio, y: y * ratio, cell: cell * ratio };
    drawBoard(context, board, colors, marks, scaled);
  }

  function scheduleRender() {
    if (frame) return;
    frame = requestAnimationFrame(render);
  }

  // Only reallocate the canvas backing buffer when the viewport or DPI changes.
  $effect(() => {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    untrack(scheduleRender);
  });

  // Redraw on any change without reallocating the canvas.
  $effect(() => {
    const tracked = [board, colors, marks, camera];
    if (tracked.length > 0) scheduleRender();
    return () => {
      if (frame) {
        cancelAnimationFrame(frame);
        frame = 0;
      }
    };
  });

  function pointerdown(event: PointerEvent) {
    canvas.setPointerCapture(event.pointerId);
    drag = { x: event.clientX, y: event.clientY, camera, moving: false };
  }

  function pointermove(event: PointerEvent) {
    if (!drag) return;
    const [x, y] = [event.clientX - drag.x, event.clientY - drag.y];
    drag.moving ||= Math.hypot(x, y) > DRAG;
    if (drag.moving) moved = { ...drag.camera, x: drag.camera.x + x, y: drag.camera.y + y };
  }

  function pointerup(event: PointerEvent) {
    const clicked = drag?.moving === false;
    drag = undefined;
    if (!clicked) return;
    const column = Math.floor((event.clientX - camera.x) / camera.cell);
    const row = Math.floor((event.clientY - camera.y) / camera.cell);
    const inside = column >= 0 && column < board.width && row >= 0 && row < board.height;
    if (inside) onpick?.(row * board.width + column);
  }

  function wheel(event: WheelEvent) {
    event.preventDefault();
    zoom(event.deltaY < 0 ? 1.1 : 1 / 1.1, event.clientX, event.clientY);
  }
</script>

<div class="stage" bind:this={stage} bind:contentRect={size}></div>
<canvas
  bind:this={canvas}
  onpointerdown={pointerdown}
  onpointermove={pointermove}
  onpointerup={pointerup}
  onpointercancel={() => (drag = undefined)}
  onwheel={wheel}
></canvas>

<style>
  .stage {
    grid-row: 1;
    grid-column: 2;
    margin: var(--space-2);
  }

  /* There is no room between the turn and the players, so the map goes below them. */
  @media (width < 900px) {
    .stage {
      grid-column: 1 / -1;
      margin-top: var(--space-players);
    }
  }

  canvas {
    grid-row: 1 / -1;
    grid-column: 1 / -1;
    width: 100%;
    height: 100%;
    touch-action: none;
  }
</style>
