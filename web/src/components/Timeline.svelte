<script lang="ts">
  import type { Lab } from "../lab.svelte.ts";
  import { formatTurn } from "../turn.ts";
  import Tabs from "./Tabs.svelte";
  import TurnJump from "./TurnJump.svelte";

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

<footer class="block">
  <div class="time">
    <TurnJump {lab} />
    <input
      type="range"
      aria-label="Turn"
      min="0"
      max={end}
      value={turn}
      oninput={(event) => lab.seek(event.currentTarget.valueAsNumber)}
    />
    <output class="number" aria-label="Last turn">{formatTurn(end)}</output>
  </div>
  <Tabs
    label="Speed"
    options={SPEEDS}
    suffix="x"
    selected={speed}
    onselect={(option) => (speed = option)}
  />
  <!-- With a tile selected, the arrows move its army instead. -->
  <div class="joined">
    <button disabled={turn === 0} onclick={() => lab.step(-1)}>
      <kbd>[{lab.cursor ? "," : "\u2190"}]</kbd><span>Back</span>
    </button>
    <button onclick={() => lab.togglePlaying()}>
      <kbd>[spacebar]</kbd><span>{lab.playing ? "Pause" : "Play"}</span>
    </button>
    <button disabled={lab.isOver} onclick={() => lab.step(1)}>
      <kbd>[{lab.cursor ? "." : "\u2192"}]</kbd><span>Next</span>
    </button>
    <button class={{ inverted: lab.isPast }} disabled={!lab.isPast} onclick={() => lab.branch()}>
      <kbd>[B]</kbd><span>Branch Here</span>
    </button>
  </div>
</footer>

<style>
  footer {
    display: grid;
    grid-template-columns: auto auto;
    grid-area: bar;
    gap: var(--space-1) var(--space-3);
    align-items: center;
    justify-self: center;
  }

  .time {
    display: flex;
    grid-column: 1 / -1;
    gap: var(--space-2);
    align-items: center;
  }

  .time > input {
    flex: 1;
  }
</style>
