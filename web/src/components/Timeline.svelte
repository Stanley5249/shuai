<script lang="ts">
  import type { Lab } from "../lab.svelte.ts";
  import Tabs from "./Tabs.svelte";

  let { lab }: { lab: Lab } = $props();

  /** The site plays two turns a second, which is 1x here. */
  const SPEEDS = [0.5, 1, 2, 5, 10, 25];
  let speed = $state(1);

  $effect(() => {
    if (!lab.playing) return;
    const timer = setInterval(() => lab.tick(), 500 / speed);
    return () => clearInterval(timer);
  });
</script>

<footer>
  <Tabs
    label="Speed"
    options={SPEEDS}
    suffix="x"
    selected={speed}
    onselect={(option) => (speed = option)}
  />
  <!-- With a tile selected, the arrows move its army instead. -->
  <div class="joined">
    <button disabled={lab.view.turn === 0} onclick={() => lab.step(-1)}>
      <kbd>[{lab.cursor ? "," : "\u2190"}]</kbd><span>Back</span>
    </button>
    <button
      class={{ inverted: lab.playing }}
      aria-pressed={lab.playing}
      onclick={() => lab.togglePlaying()}
    >
      <kbd>[spacebar]</kbd><span>Toggle Auto Play</span>
    </button>
    <button disabled={lab.isOver} onclick={() => lab.step(1)}>
      <kbd>[{lab.cursor ? "." : "\u2192"}]</kbd><span>Next Move</span>
    </button>
  </div>
</footer>

<style>
  footer {
    display: flex;
    flex-wrap: wrap;
    grid-area: timeline;
    gap: var(--space-1) var(--space-2);
    align-items: end;
    justify-content: center;
  }
</style>
