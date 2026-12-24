<script lang="ts">
  import type { Lab } from "../lab.svelte.ts";
  import Segments from "./Segments.svelte";

  let { lab }: { lab: Lab } = $props();

  /** The site plays two turns a second, which is 1x here. */
  const SPEEDS = [0.5, 1, 2, 5, 10, 25];
  let speed = $state(1);
  const { turn, end } = $derived(lab.view);

  $effect(() => {
    if (!lab.playing) return;
    const timer = setInterval(() => lab.tick(), 500 / speed);
    return () => clearInterval(timer);
  });
</script>

<footer>
  <Segments
    label="Speed"
    options={SPEEDS}
    suffix="x"
    selected={speed}
    onselect={(option) => (speed = option)}
  />
  <div class="segments controls">
    <input
      type="range"
      aria-label="Turn"
      min="0"
      max={end}
      value={turn}
      oninput={(event) => lab.seek(event.currentTarget.valueAsNumber)}
    />
    <button disabled={turn === 0} onclick={() => lab.step(-1)}><b>[,]</b><br />Back</button>
    <button class={{ inverted: lab.playing }} onclick={() => lab.togglePlaying()}>
      <b>[space]</b><br />{lab.playing ? "Pause" : "Play"}
    </button>
    <button disabled={lab.isOver} onclick={() => lab.step(1)}><b>[.]</b><br />Next</button>
  </div>
</footer>

<style>
  footer {
    position: fixed;
    right: 0;
    bottom: 0;
    left: 0;
    display: flex;
    flex-wrap: wrap-reverse;
    gap: 5px 10px;
    align-items: end;
    justify-content: center;
    pointer-events: none;
  }

  footer > :global(*) {
    pointer-events: auto;
  }

  .controls {
    width: min(350px, 100vw);
    font-size: var(--title);
  }

  .controls button {
    flex: 1;
  }

  input {
    width: 100%;
    height: 4px;
    margin: 15px 10px 10px;
    appearance: none;
    background: #ddd;
    border-radius: 8px;
    cursor: pointer;
  }

  input::-webkit-slider-thumb {
    width: 12px;
    height: 18px;
    appearance: none;
    background: white;
    border: 1px solid var(--accent);
    border-radius: 4px;
  }

  input::-moz-range-thumb {
    box-sizing: border-box;
    width: 12px;
    height: 18px;
    background: white;
    border: 1px solid var(--accent);
    border-radius: 4px;
  }
</style>
