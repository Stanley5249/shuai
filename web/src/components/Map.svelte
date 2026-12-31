<script lang="ts">
  import { devicePixelRatio } from "svelte/reactivity/window";
  import { drawBoard } from "../game/draw.ts";
  import type { Camera, Marks } from "../game/draw.ts";
  import type { Frame } from "../game/frame.ts";

  type Props = {
    board: Frame;
    /** Each player's color. */
    colors: string[];
    marks: Marks;
    onpick?: ((tile: number) => void) | undefined;
    canPick?: ((tile: number) => boolean) | undefined;
  };
  let { board, colors, marks, onpick, canPick }: Props = $props();

  const ZOOM = { min: 5, max: 80 };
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
  /** The size of the canvas. Unlike `innerWidth`, it keeps the fraction of a CSS pixel. */
  let area = $state<DOMRectReadOnly>();
  /** Device pixels per CSS pixel. It also changes with the zoom of the browser. */
  const ratio = $derived(devicePixelRatio.current ?? 1);
  /** Where the user moved the map, or `undefined` to fit it on the stage. */
  let moved = $state.raw<Camera>();
  let drag: { x: number; y: number; camera: Camera } | undefined;
  let isMoving = $state(false);
  /** Where the mouse is over the map. A finger does not hover. */
  let pointer = $state.raw<{ x: number; y: number }>();
  const fitted = $derived.by((): Camera => {
    const boardW = Math.max(board.width, 1);
    const boardH = Math.max(board.height, 1);
    const largest = Math.floor(Math.min(free.width / boardW, free.height / boardH) * ratio) / ratio;
    const cell = Math.min(Math.max(largest, ZOOM.min), LARGEST_FIT);
    return {
      x: center.x - (boardW * cell) / 2,
      y: center.y - (boardH * cell) / 2,
      cell,
    };
  });
  const camera = $derived(moved ?? fitted);

  // Picking and drawing share tile boundaries at fractional browser zoom.
  const pixels = $derived({
    x: Math.round(camera.x * ratio),
    y: Math.round(camera.y * ratio),
    cell: Math.round(camera.cell * ratio),
  });

  function tileAt({ x, y }: { x: number; y: number }): number | undefined {
    const column = Math.floor((x * ratio - pixels.x) / pixels.cell);
    const row = Math.floor((y * ratio - pixels.y) / pixels.cell);
    const inside = column >= 0 && column < board.width && row >= 0 && row < board.height;
    return inside ? row * board.width + column : undefined;
  }

  /** Whether a click where the mouse is does something. */
  const isPickable = $derived.by(() => {
    const tile = pointer && !isMoving ? tileAt(pointer) : undefined;
    return tile !== undefined && canPick?.(tile);
  });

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

  /** Keeps a point in place. A tile of whole device pixels does not drift away from it. */
  function scaleTo(wanted: number, x: number, y: number) {
    const cell = Math.round(Math.min(Math.max(wanted, ZOOM.min), ZOOM.max) * ratio) / ratio;
    const scale = cell / camera.cell;
    moved = { x: x - (x - camera.x) * scale, y: y - (y - camera.y) * scale, cell };
  }

  export function zoom(factor: number, x = center.x, y = center.y) {
    const wanted = camera.cell * factor;
    scaleTo(factor > 1 ? Math.ceil(wanted) : Math.floor(wanted), x, y);
  }

  export function setZoom(preset: 1 | 2 | 3) {
    scaleTo(ZOOM_PRESETS[preset], center.x, center.y);
  }

  $effect(() => {
    const bufferWidth = Math.round((area?.width ?? 0) * ratio);
    const bufferHeight = Math.round((area?.height ?? 0) * ratio);
    const view = board;
    const palette = colors;
    const overlays = marks;
    const transform = pixels;
    const scale = ratio;
    function paint() {
      if (canvas.width !== bufferWidth) canvas.width = bufferWidth;
      if (canvas.height !== bufferHeight) canvas.height = bufferHeight;
      const context = canvas.getContext("2d");
      if (!context) return;
      context.clearRect(0, 0, canvas.width, canvas.height);
      drawBoard(context, view, palette, overlays, transform, scale);
    }

    const frame = requestAnimationFrame(paint);
    // A paused replay will not get another update when the font replaces its fallback.
    if (document.fonts.status === "loading") {
      document.fonts.addEventListener("loadingdone", paint, { once: true });
    }
    return () => {
      cancelAnimationFrame(frame);
      document.fonts.removeEventListener("loadingdone", paint);
    };
  });

  function pointerdown(event: PointerEvent) {
    // The right button belongs to the browser.
    if (event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
    drag = { x: event.clientX, y: event.clientY, camera };
  }

  function pointermove(event: PointerEvent) {
    pointer = event.pointerType === "touch" ? undefined : { x: event.clientX, y: event.clientY };
    if (!drag) return;
    const [x, y] = [event.clientX - drag.x, event.clientY - drag.y];
    isMoving ||= Math.hypot(x, y) > DRAG;
    if (isMoving) moved = { ...drag.camera, x: drag.camera.x + x, y: drag.camera.y + y };
  }

  function pointerup(event: PointerEvent) {
    const tile = drag && !isMoving ? tileAt({ x: event.clientX, y: event.clientY }) : undefined;
    stop();
    if (tile !== undefined) onpick?.(tile);
  }

  function stop() {
    drag = undefined;
    isMoving = false;
  }

  function wheel(event: WheelEvent) {
    event.preventDefault();
    zoom(event.deltaY < 0 ? 1.1 : 1 / 1.1, event.clientX, event.clientY);
  }
</script>

<div class="stage" bind:this={stage} bind:contentRect={size}></div>
<canvas
  bind:this={canvas}
  bind:contentRect={area}
  class={{ pickable: isPickable, dragged: isMoving }}
  onpointerdown={pointerdown}
  onpointermove={pointermove}
  onpointerup={pointerup}
  onpointercancel={stop}
  onpointerleave={() => (pointer = undefined)}
  onwheel={wheel}
></canvas>

<style>
  .stage {
    grid-row: 1;
    grid-column: 2;
    margin: var(--space-2);
  }

  /* There is no room between the turn and the players, so the map goes below them. */
  @media (width < 680px) {
    .stage {
      grid-column: 1 / -1;
      grid-row: 2;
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
