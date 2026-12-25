<script lang="ts">
  import Leaderboard from "./components/Leaderboard.svelte";
  import GameMap from "./components/Map.svelte";
  import Tabs from "./components/Tabs.svelte";
  import Timeline from "./components/Timeline.svelte";
  import TurnJump from "./components/TurnJump.svelte";
  import type { Lab } from "./lab.svelte.ts";
  import { colorOf } from "./theme.ts";
  import { formatTurn } from "./turn.ts";

  type Props = { lab: Lab; onsetup: () => void };
  let { lab, onsetup }: Props = $props();
  let map = $state<GameMap>();
  let confirmSurrender = $state<HTMLDialogElement>();

  /** Official speed presets for bot-vs-bot play. */
  const SPECTATE_SPEEDS = [1, 2, 5, 10, 25];

  const { view, start } = $derived(lab);
  const winners = $derived(
    start.usernames.filter((_name, player) => view.teams[player] === view.winning_team),
  );
  const humanPlayer = $derived(lab.mode === "play" ? lab.human : undefined);
  const isHumanAlive = $derived(
    humanPlayer !== undefined &&
      !view.scores.some((score) => score.i === humanPlayer && score.dead),
  );
  const modeLabel = $derived(
    lab.mode === "replay" ? "Replay" : lab.isOver ? "Game Over" : "Playing",
  );

  // Sequential clock loop: waits for each worker tick to complete so frames never pile up.
  $effect(() => {
    if (!lab.playing) return;
    const interval = 500 / lab.speed;
    let timer = 0;
    let stopped = false;

    function schedule(delay: number) {
      timer = window.setTimeout(() => {
        void step().catch(lab.fail);
      }, delay);
    }

    async function step() {
      const started = performance.now();
      await lab.tick();
      if (stopped || !lab.playing) return;
      schedule(Math.max(0, interval - (performance.now() - started)));
    }

    schedule(interval);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  });

  async function save() {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([await lab.record()]));
    link.download = `${start.id}.gior`;
    link.click();
    URL.revokeObjectURL(link.href);
  }

  function goHome() {
    const home = lab.selectHome();
    if (home !== undefined) map?.centerOn(home);
  }

  function askSurrender() {
    if (!isHumanAlive || lab.mode !== "play" || lab.isOver) return;
    if (confirmSurrender?.open) {
      confirmSurrender.close();
    } else {
      confirmSurrender?.showModal();
    }
  }

  function doSurrender() {
    confirmSurrender?.close();
    lab.command("surrender");
  }

  function moveOrStep(columns: number, rows: number, selectionOnly: boolean) {
    if (selectionOnly) lab.stepCursor(columns, rows);
    else lab.move(columns, rows);
  }

  function replayStep(event: KeyboardEvent): number {
    if (event.ctrlKey) return 50;
    if (event.shiftKey) return 10;
    return 1;
  }

  /**
   * Exact official generals.io key bindings (module 1085 of v31.4.6):
   * - Play mode: WASD/Arrows move (Shift+dir or IJKL moves selection only), Space deselects,
   *   Z toggles 50%, E undoes, Q clears queue, G centers general, H selects general, Esc surrenders,
   *   0/9 zoom in/out, 1/2/3 zoom presets, C centers & fits map.
   * - Replay mode: Space toggles autoplay, Left/Right (or A/D) steps replay (Shift=5 turns, Ctrl=round),
   *   0/9/1/2/3/C zoom & fit map.
   */
  function keydown(event: KeyboardEvent) {
    if (confirmSurrender?.open) {
      if (event.code === "Escape") {
        event.preventDefault();
        confirmSurrender.close();
      } else if (event.code === "Enter") {
        event.preventDefault();
        doSurrender();
      }
      return;
    }

    const typing =
      event.target instanceof Element &&
      event.target.closest("dialog, form, input, select, textarea");
    if (typing || event.metaKey || event.altKey || lab.resuming) return;

    // Map camera keys work in both play and replay modes.
    if (!event.ctrlKey) {
      if (event.code === "Digit0") {
        event.preventDefault();
        map?.zoom(1.2);
        return;
      }
      if (event.code === "Digit9") {
        event.preventDefault();
        map?.zoom(1 / 1.2);
        return;
      }
      if (event.code === "Digit1") {
        event.preventDefault();
        map?.setZoom(1);
        return;
      }
      if (event.code === "Digit2") {
        event.preventDefault();
        map?.setZoom(2);
        return;
      }
      if (event.code === "Digit3") {
        event.preventDefault();
        map?.setZoom(3);
        return;
      }
      if (event.code === "KeyC") {
        event.preventDefault();
        map?.fit();
        return;
      }
    }

    if (lab.mode === "replay") {
      if (event.code === "Space" && !event.ctrlKey) {
        event.preventDefault();
        lab.togglePlaying();
      } else if (event.code === "ArrowLeft" || event.code === "KeyA") {
        event.preventDefault();
        lab.step(-replayStep(event));
      } else if (event.code === "ArrowRight" || event.code === "KeyD") {
        event.preventDefault();
        lab.step(replayStep(event));
      }
      return;
    }

    // Play mode bindings (exact official generals.io).
    if (event.ctrlKey) return;
    switch (event.code) {
      case "KeyW":
      case "ArrowUp":
        event.preventDefault();
        moveOrStep(0, -1, event.shiftKey);
        break;
      case "KeyS":
      case "ArrowDown":
        event.preventDefault();
        moveOrStep(0, 1, event.shiftKey);
        break;
      case "KeyA":
      case "ArrowLeft":
        event.preventDefault();
        moveOrStep(-1, 0, event.shiftKey);
        break;
      case "KeyD":
      case "ArrowRight":
        event.preventDefault();
        moveOrStep(1, 0, event.shiftKey);
        break;
      case "KeyI":
        event.preventDefault();
        lab.stepCursor(0, -1);
        break;
      case "KeyK":
        event.preventDefault();
        lab.stepCursor(0, 1);
        break;
      case "KeyJ":
        event.preventDefault();
        lab.stepCursor(-1, 0);
        break;
      case "KeyL":
        event.preventDefault();
        lab.stepCursor(1, 0);
        break;
      case "Space":
        event.preventDefault();
        lab.cursor = undefined;
        break;
      case "KeyZ":
        event.preventDefault();
        lab.toggleHalf();
        break;
      case "KeyE":
        event.preventDefault();
        lab.command("undo");
        break;
      case "KeyQ":
        event.preventDefault();
        lab.command("clear");
        break;
      case "KeyG":
        event.preventDefault();
        goHome();
        break;
      case "KeyH":
        event.preventDefault();
        lab.selectHome();
        break;
      case "Escape":
        event.preventDefault();
        askSurrender();
        break;
    }
  }
</script>

<svelte:window onkeydown={keydown} />

<main>
  <GameMap
    bind:this={map}
    board={view}
    colors={start.colors.map(colorOf)}
    cursor={lab.mode === "play" ? lab.cursor : undefined}
    thoughts={lab.thoughts}
    onpick={(tile) => lab.click(tile)}
  />
  <nav>
    <header class="block hud">
      <div class="turn-row">
        {#if lab.mode === "replay"}
          <TurnJump {lab} />
          <span class="muted">/ {formatTurn(view.end)}</span>
        {:else}
          <span class="turn-label">
            Turn <strong class="number">{formatTurn(view.turn)}</strong>
          </span>
        {/if}
      </div>
      <div class="state-row">
        <span class={{ badge: true, inverted: lab.mode === "replay" }}>{modeLabel}</span>
        {#if humanPlayer !== undefined}
          <span class="role-chip">
            <span class="swatch" style:--player={colorOf(start.colors[humanPlayer])}></span>
            <span>{lab.roleOf(humanPlayer)}</span>
          </span>
        {:else}
          <span class="muted">Spectating</span>
        {/if}
      </div>
    </header>

    {#if lab.error}
      <div class="block" role="alert">
        <p class="error">{lab.error}</p>
        <button onclick={() => location.reload()}>Reload Lab</button>
      </div>
    {/if}
    <button disabled={lab.resuming} onclick={onsetup}>New Game</button>
    {#if lab.isOver}
      <output class="block">{winners.join(", ")} won</output>
      {#if lab.mode === "play"}
        <button class="inverted" onclick={() => lab.enterReplay(0)}>Watch Replay</button>
      {/if}
    {:else if lab.mode === "play"}
      <button onclick={() => lab.enterReplay()}>Pause &amp; Replay</button>
    {/if}
    <button onclick={() => void save().catch(lab.fail)}>Save Replay</button>
    {#if lab.canThink}
      <button onclick={() => lab.toggleThoughts()}>
        {lab.thinks ? "Hide Thoughts" : "Show Thoughts"}
      </button>
    {/if}
    {#if lab.mode === "play" && isHumanAlive && !lab.isOver}
      <button onclick={askSurrender}>Surrender</button>
    {/if}
  </nav>
  <Leaderboard {lab} />
  {#if lab.mode === "replay"}
    <Timeline {lab} />
  {:else if humanPlayer === undefined && !lab.isOver}
    <footer class="block spectate-bar">
      <Tabs
        label="Speed"
        options={SPECTATE_SPEEDS}
        suffix="x"
        selected={lab.speed}
        onselect={(option) => (lab.speed = option)}
      />
    </footer>
  {/if}
</main>

<dialog bind:this={confirmSurrender} class="sheet" aria-labelledby="surrender-title">
  <h2 id="surrender-title">Surrender?</h2>
  <form method="dialog">
    <p>Are you sure you want to surrender this match?</p>
  </form>
  <footer>
    <button type="button" onclick={() => confirmSurrender?.close()}>Cancel</button>
    <button type="button" class="inverted" onclick={doSurrender}>Surrender</button>
  </footer>
</dialog>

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

  .hud {
    display: grid;
    gap: var(--space-1);
  }

  .turn-row,
  .state-row {
    display: flex;
    gap: var(--space-2);
    align-items: center;
    justify-content: space-between;
  }

  .spectate-bar {
    grid-area: bar;
    justify-self: center;
  }

  dialog[open] {
    display: grid;
    grid-template: auto auto auto / minmax(0, 1fr);
  }

  dialog footer {
    display: flex;
    gap: var(--space-2);
    justify-content: center;
  }
</style>
