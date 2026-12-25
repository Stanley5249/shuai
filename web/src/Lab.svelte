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
  let confirmSurrender: HTMLDialogElement;
  let controls: HTMLDialogElement;
  let dialogOpen = $state(false);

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
    if (!lab.playing || dialogOpen) return;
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
    showDialog(confirmSurrender);
  }

  function showDialog(dialog: HTMLDialogElement) {
    dialogOpen = true;
    dialog.showModal();
  }

  function doSurrender() {
    confirmSurrender.close();
    lab.command("surrender");
  }

  const directions: Record<string, [number, number]> = {
    KeyW: [0, -1],
    ArrowUp: [0, -1],
    KeyI: [0, -1],
    KeyS: [0, 1],
    ArrowDown: [0, 1],
    KeyK: [0, 1],
    KeyA: [-1, 0],
    ArrowLeft: [-1, 0],
    KeyJ: [-1, 0],
    KeyD: [1, 0],
    ArrowRight: [1, 0],
    KeyL: [1, 0],
  };

  function replayStep(event: KeyboardEvent): number {
    if (event.ctrlKey) return 50;
    if (event.shiftKey) return 10;
    return 1;
  }

  // After a pointer click, Space belongs to the game. Tab still focuses controls.
  function releasePointerFocus(event: MouseEvent) {
    if (event.detail && event.target instanceof Element) {
      const target = event.target.closest("button, input[type=checkbox]");
      if (target instanceof HTMLElement && target === document.activeElement) target.blur();
    }
  }

  function keydown(event: KeyboardEvent) {
    if (dialogOpen || event.defaultPrevented) return;
    const typing =
      event.target instanceof Element &&
      event.target.closest("dialog, form, input, select, textarea");
    if (typing || event.metaKey || event.altKey || lab.resuming) return;

    if (event.key === "?") {
      event.preventDefault();
      showDialog(controls);
      return;
    }
    if (
      event.code === "Space" &&
      event.target instanceof HTMLButtonElement &&
      event.target.matches(":focus-visible")
    )
      return;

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

    if (event.ctrlKey) return;
    const direction = directions[event.code];
    if (direction) {
      event.preventDefault();
      if (event.shiftKey || ["KeyI", "KeyJ", "KeyK", "KeyL"].includes(event.code)) {
        lab.stepCursor(...direction);
      } else {
        lab.move(...direction);
      }
      return;
    }
    switch (event.code) {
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

<svelte:window onkeydown={keydown} onclick={releasePointerFocus} />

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
        {:else}
          <span class="turn-label">
            Turn <strong class="turn-number">{formatTurn(view.turn)}</strong>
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
        {:else if lab.viewer !== undefined}
          <span class="role-chip">
            <span class="swatch" style:--player={colorOf(start.colors[lab.viewer])}></span>POV
          </span>
        {:else}
          <span>Full Map</span>
        {/if}
      </div>
    </header>

    {#if lab.error}
      <div class="block" role="alert">
        <p class="error">{lab.error}</p>
        <button onclick={() => location.reload()}>Reload Lab</button>
      </div>
    {/if}

    {#if lab.isOver}
      <output class="block">{winners.join(", ")} won</output>
      {#if lab.mode === "play"}
        <button class="inverted" onclick={() => lab.enterReplay(0)}>Watch Replay</button>
      {/if}
    {:else if lab.mode === "play"}
      <button onclick={() => lab.enterReplay()}>Pause &amp; Replay</button>
    {/if}

    {#if lab.canThink}
      <button onclick={() => lab.toggleThoughts()}>
        {lab.thinks ? "Hide Thoughts" : "Show Thoughts"}
      </button>
    {/if}
    <button onclick={() => showDialog(controls)}>Controls <kbd>?</kbd></button>
    <div class="actions">
      <button onclick={() => void save().catch(lab.fail)}>Save Replay</button>
      <button disabled={lab.resuming} onclick={onsetup}>New Game</button>
    </div>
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

<dialog
  bind:this={controls}
  onclose={() => (dialogOpen = false)}
  class="sheet"
  aria-labelledby="controls-title"
>
  <h2 id="controls-title">{lab.mode === "play" ? "Play" : "Replay"} Controls</h2>
  <form method="dialog">
    <dl>
      {#if lab.mode === "play"}
        <dt>WASD or arrows</dt>
        <dd>Move armies</dd>
        <dt>Shift + direction or IJKL</dt>
        <dd>Move selection only</dd>
        <dt>Z</dt>
        <dd>Toggle half army</dd>
        <dt>E / Q</dt>
        <dd>Undo last move / clear queue</dd>
        <dt>Space</dt>
        <dd>Deselect</dd>
        <dt>H / G</dt>
        <dd>Select general / center on general</dd>
        <dt>Esc</dt>
        <dd>Open surrender dialog</dd>
      {:else}
        <dt>Space</dt>
        <dd>Play or pause</dd>
        <dt>Left / Right</dt>
        <dd>Step half a turn</dd>
        <dt>Shift + Left / Right</dt>
        <dd>Jump 5 turns</dd>
        <dt>Ctrl + Left / Right</dt>
        <dd>Jump one round</dd>
        <dt>Turn field</dt>
        <dd>Enter 12. for turn 12 and a half</dd>
      {/if}
      <dt>Drag / scroll</dt>
      <dd>Pan / zoom</dd>
      <dt>0 / 9</dt>
      <dd>Zoom in / out</dd>
      <dt>1 / 2 / 3</dt>
      <dd>Set zoom level</dd>
      <dt>C</dt>
      <dd>Fit map</dd>
    </dl>
  </form>
  <footer><button class="inverted" onclick={() => controls.close()}>Close</button></footer>
</dialog>

<dialog
  onclose={() => (dialogOpen = false)}
  bind:this={confirmSurrender}
  class="sheet"
  aria-labelledby="surrender-title"
>
  <h2 id="surrender-title">Surrender?</h2>
  <form method="dialog">
    <p>Are you sure you want to surrender this match?</p>
  </form>
  <footer>
    <button type="button" onclick={() => confirmSurrender.close()}>Cancel</button>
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

  dl {
    display: grid;
    grid-template-columns: auto 1fr;
    gap: var(--space-2) var(--space-3);
  }

  .actions {
    display: grid;
    gap: var(--space-1);
    margin-block: var(--space-2);
  }

  nav {
    display: grid;
    grid-area: nav;
    gap: var(--space-1);
    align-self: start;
    max-height: 100%;
    overflow-y: auto;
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
    grid-template: auto minmax(0, 1fr) auto / minmax(0, 1fr);
  }

  dialog form {
    overflow: auto;
  }

  dialog footer {
    display: flex;
    gap: var(--space-2);
    justify-content: center;
  }
</style>
