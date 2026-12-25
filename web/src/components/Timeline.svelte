<script lang="ts">
  import type { Lab } from "../lab.svelte.ts";
  import { formatTurn } from "../turn.ts";
  import Tabs from "./Tabs.svelte";

  let { lab }: { lab: Lab } = $props();

  /** The site plays two ticks a second, which is 1x here. */
  const SPEEDS = [0.5, 1, 2, 5, 10, 25];
  const { turn, end } = $derived(lab.view);
</script>

<footer class="block">
  <div class="time">
    <span>0</span>
    <input
      type="range"
      aria-label="Replay position"
      aria-valuetext={`Turn ${formatTurn(turn)} of ${formatTurn(end)}`}
      onpointerup={(event) => event.currentTarget.blur()}
      disabled={lab.resuming}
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
    selected={lab.speed}
    onselect={(option) => (lab.speed = option)}
  />
  <div class="joined">
    <button disabled={lab.resuming || turn === 0} onclick={() => lab.step(-1)}>
      <kbd>[&larr;]</kbd><span>Back</span>
    </button>
    <button disabled={lab.resuming || end === 0} onclick={() => lab.togglePlaying()}>
      <kbd>[Space]</kbd><span>{lab.playing ? "Pause" : lab.isPast ? "Play" : "Restart"}</span>
    </button>
    <button disabled={lab.resuming || !lab.isPast} onclick={() => lab.step(1)}>
      <kbd>[&rarr;]</kbd><span>Next</span>
    </button>
    {#if !lab.isOver}
      <button disabled={lab.resuming} class="inverted" onclick={() => void lab.resumePlay()}>
        <span>
          {lab.resuming ? "Restoring game..." : lab.isPast ? "Play From Here" : "Resume Play"}
        </span>
      </button>
    {/if}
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
