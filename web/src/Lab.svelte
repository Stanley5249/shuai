<script lang="ts">
  import Leaderboard from "./components/Leaderboard.svelte";
  import GameMap from "./components/Map.svelte";
  import Timeline from "./components/Timeline.svelte";
  import type { Lab } from "./lab.svelte.ts";
  import { colorOf } from "./theme.ts";

  type Props = { lab: Lab; onsetup: () => void };
  let { lab, onsetup }: Props = $props();
  let map = $state<GameMap>();

  const { view, start } = $derived(lab);
  const winners = $derived(
    start.usernames.filter((_name, player) => view.teams[player] === view.winning_team),
  );

  function save() {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([lab.record()]));
    link.download = `${start.id}.gior`;
    link.click();
    URL.revokeObjectURL(link.href);
  }

  function arrow(columns: number, rows: number) {
    if (lab.cursor) lab.move(columns, rows);
    else if (columns !== 0) lab.step(columns);
  }

  function goHome() {
    const home = lab.selectHome();
    if (home !== undefined) map?.centerOn(home);
  }

  // Moves and view use the site's keys. The arrows walk through time without a selection.
  const KEYS: Record<string, () => void> = {
    KeyW: () => lab.move(0, -1),
    KeyA: () => lab.move(-1, 0),
    KeyS: () => lab.move(0, 1),
    KeyD: () => lab.move(1, 0),
    ArrowUp: () => arrow(0, -1),
    ArrowLeft: () => arrow(-1, 0),
    ArrowDown: () => arrow(0, 1),
    ArrowRight: () => arrow(1, 0),
    KeyZ: () => lab.toggleHalf(),
    KeyE: () => lab.command("undo"),
    KeyQ: () => lab.command("clear"),
    KeyG: goHome,
    KeyH: () => lab.selectHome(),
    Escape: () => (lab.cursor = undefined),
    Digit0: () => map?.zoom(1.2),
    Digit9: () => map?.zoom(1 / 1.2),
    KeyC: () => map?.fit(),
    KeyT: () => {
      if (lab.canThink) lab.toggleThoughts();
    },
    Space: () => lab.togglePlaying(),
    Comma: () => lab.step(-1),
    Period: () => lab.step(1),
    KeyB: () => {
      if (lab.isPast) lab.branch();
    },
  };

  function keydown(event: KeyboardEvent) {
    const typing = event.target instanceof Element && event.target.closest("dialog, form, select");
    if (typing || event.ctrlKey || event.metaKey || event.altKey) return;
    const act = KEYS[event.code];
    if (!act) return;
    event.preventDefault();
    act();
  }
</script>

<svelte:window onkeydown={keydown} />

<main>
  <GameMap
    bind:this={map}
    board={view}
    colors={start.colors.map(colorOf)}
    cursor={lab.cursor}
    thoughts={lab.thoughts}
    onpick={(tile) => lab.click(tile)}
  />
  <nav>
    <button onclick={onsetup}>New Game</button>
    <button onclick={save}>Save Replay</button>
    {#if lab.canThink}
      <button onclick={() => lab.toggleThoughts()}>
        {lab.thinks ? "Hide Thoughts" : "Show Thoughts"}
      </button>
    {/if}
    <!-- The last one, so that nothing moves when it changes. -->
    {#if lab.isOver}
      <output class="block">{winners.join(", ")} won</output>
    {:else if lab.human !== undefined && !lab.isPast}
      <button onclick={() => lab.command("surrender")}>Surrender</button>
    {/if}
  </nav>
  <Leaderboard {lab} />
  <Timeline {lab} />
</main>

<style>
  main {
    display: grid;
    grid-template:
      "nav stage players" minmax(0, 1fr)
      "bar bar bar" auto / auto minmax(0, 1fr) auto;
    gap: var(--space-2);
    height: 100%;
  }

  nav {
    display: grid;
    grid-area: nav;
    gap: var(--space-1);
    align-self: start;
  }
</style>
