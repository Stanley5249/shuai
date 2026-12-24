<script lang="ts">
  import GameOver from "./components/GameOver.svelte";
  import Leaderboard from "./components/Leaderboard.svelte";
  import GameMap from "./components/Map.svelte";
  import Timeline from "./components/Timeline.svelte";
  import TurnJump from "./components/TurnJump.svelte";
  import type { Lab } from "./lab.svelte.ts";
  import { colorOf } from "./theme.ts";
  import { formatTurn } from "./turn.ts";

  type Props = { lab: Lab; onsetup: () => void };
  let { lab, onsetup }: Props = $props();
  let map = $state<GameMap>();

  const { view, start } = $derived(lab);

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
    onpick={(tile) => lab.click(tile)}
  />
  <nav>
    <output class="block">Turn {formatTurn(view.turn)}</output>
    <TurnJump {lab} />
    <button
      class={{ inverted: lab.byRound }}
      title="A round is 25 turns"
      onclick={() => (lab.byRound = !lab.byRound)}
    >
      {lab.byRound ? "Step by Round" : "Step by Turn"}
    </button>
    <button onclick={onsetup}>New Game</button>
    <button onclick={save}>Save Replay</button>
    <!-- The last one, so that nothing moves when it appears. -->
    {#if lab.isPast}<button onclick={() => lab.branch()}>Branch Here</button>{/if}
  </nav>
  {#if lab.human !== undefined}
    <!-- Keeps its place without the button, so that the map keeps its size. -->
    <div class="top">
      {#if !lab.isPast && !lab.isOver}
        <button onclick={() => lab.command("surrender")}>Surrender</button>
      {/if}
    </div>
  {/if}
  <Leaderboard {lab} />
  <Timeline {lab} />
</main>
<GameOver {lab} {onsetup} />

<style>
  main {
    display: grid;
    grid-template:
      "nav top players" auto
      "nav stage players" minmax(0, 1fr)
      "nav timeline players" auto / auto minmax(0, 1fr) auto;
    gap: 0 var(--space-2);
    height: 100%;
  }

  nav {
    display: grid;
    grid-area: nav;
    gap: var(--space-1);
    align-self: start;
    justify-items: start;
  }

  .top {
    grid-area: top;
    justify-self: center;
    min-height: var(--size-top);
  }

  @media (width <= 900px) {
    main {
      grid-template:
        "players" auto
        "nav" auto
        "top" auto
        "stage" minmax(0, 1fr)
        "timeline" auto / minmax(0, 1fr);
    }

    /* Below the table, because its columns need the width of a phone. */
    nav {
      display: flex;
      flex-wrap: wrap;
      margin-top: var(--space-1);
    }

    .top {
      margin-top: var(--space-1);
    }
  }
</style>
