<script lang="ts">
  import { BoardReader, hideFrom } from "../board.ts";
  import type { Board } from "../board.ts";
  import GameMap from "../components/Map.svelte";
  import Leaderboard from "../components/Leaderboard.svelte";
  import { COLORS, turnLabel } from "../names.ts";
  import type { GameUpdate, ReplayGame } from "../protocol.ts";
  import { navigate } from "../router.svelte.ts";
  import { loadReplay, opened } from "../replays.ts";

  let { id }: { id: string } = $props();

  /** Turns a second. The game itself makes 2 at normal speed. */
  const SPEEDS = [1, 2, 5, 10, 25, 50];

  type Frame = { update: GameUpdate; board: Board };

  let map = $state<GameMap>();
  let position = $state(0);
  let playing = $state(false);
  let speed = $state(5);
  let perspective = $state<number>();

  let replay = $state.raw<ReplayGame & { frames: Frame[] }>();

  // App makes a new page for each replay.
  // svelte-ignore state_referenced_locally
  const loading = load(opened.get(id));

  async function load(known: ReplayGame | undefined) {
    const game = known ?? (await loadReplay(fetch(`/api/replays/${encodeURIComponent(id)}`)));
    const reader = new BoardReader();
    replay = {
      ...game,
      frames: game.updates.map((update) => ({ update, board: reader.read(update) })),
    };
  }

  const last = $derived((replay?.frames.length ?? 1) - 1);
  const frame = $derived(replay?.frames[position]);
  const board = $derived(
    frame && replay && perspective !== undefined
      ? hideFrom(frame.board, perspective, replay.teams)
      : frame?.board,
  );

  function jump(to: number) {
    position = Math.min(Math.max(to, 0), last);
    if (position === last) playing = false;
  }

  function step(turns: number) {
    playing = false;
    jump(position + turns);
  }

  function togglePlaying() {
    if (!playing && position === last) position = 0;
    playing = !playing;
  }

  $effect(() => {
    if (!playing) return;
    const timer = setInterval(() => jump(position + 1), 1000 / speed);
    return () => clearInterval(timer);
  });

  // The site's default keys. Shift steps by 5 turns and Ctrl by a round.
  function keydown(event: KeyboardEvent) {
    if (event.target instanceof HTMLInputElement && event.target.type === "number") return;
    const turns = event.ctrlKey ? 50 : event.shiftKey ? 10 : 1;
    const keys: Record<string, () => void> = {
      ArrowLeft: () => step(-turns),
      KeyA: () => step(-turns),
      ArrowRight: () => step(turns),
      KeyD: () => step(turns),
      Space: togglePlaying,
      Digit0: () => map?.zoom(1.2),
      Digit9: () => map?.zoom(1 / 1.2),
      KeyC: () => map?.fit(),
    };
    const act = keys[event.code];
    if (!act) return;
    event.preventDefault();
    act();
  }
</script>

<svelte:window onkeydown={keydown} />

{#await loading}
  <main class="page"><h1>Loading...</h1></main>
{:catch error}
  <main class="page">
    <p role="alert">{error instanceof Error ? error.message : String(error)}</p>
    <button onclick={() => navigate("/replays")}>Back</button>
  </main>
{/await}

{#if replay && frame && board}
  <GameMap bind:this={map} {board} colors={COLORS} />
  <div class="turn-counter">{turnLabel(frame.update.turn)}</div>
  <Leaderboard
    scores={frame.update.scores}
    usernames={replay.usernames}
    teams={replay.teams}
    {perspective}
    onperspective={(team) => (perspective = team)}
  />
  <button class="small exit" onclick={() => navigate("/replays")}>Exit</button>

  <div class="controls">
    <input
      type="range"
      aria-label="Turn"
      min="0"
      max={last}
      value={position}
      oninput={(event) => jump(event.currentTarget.valueAsNumber)}
    />
    <div class="speeds">
      {#each SPEEDS as option (option)}
        <button class={["tiny", { inverted: speed === option }]} onclick={() => (speed = option)}>
          {option / 2}x
        </button>
      {/each}
      <label>
        Turn
        <input
          type="number"
          min="0"
          max={Math.floor(last / 2)}
          value={Math.floor(position / 2)}
          onchange={(event) => jump(event.currentTarget.valueAsNumber * 2 || 0)}
        />
      </label>
    </div>
    <div class="steps">
      <button onclick={() => step(-1)}><b>[&larr;]</b><br />Back</button>
      <button class={{ inverted: playing }} onclick={togglePlaying}>
        <b>[space]</b><br />Toggle Auto Play
      </button>
      <button onclick={() => step(1)}><b>[&rarr;]</b><br />Next Move</button>
    </div>
  </div>
{/if}

<style>
  .exit {
    position: fixed;
    top: 0;
    left: 50%;
    z-index: 25;
    transform: translateX(-50%);
  }

  .controls {
    position: fixed;
    bottom: 0;
    left: 50%;
    z-index: 25;
    display: grid;
    gap: 5px;
    width: min(600px, 95vw);
    text-align: center;
    transform: translateX(-50%);
  }

  .steps button {
    margin: 0;
    padding: 10px;
    font-size: 18px;
    color: black;
    box-shadow: none;
  }

  .steps button.inverted {
    color: white;
  }

  input[type="range"] {
    accent-color: teal;
  }

  input[type="number"] {
    width: 50px;
    padding: 3px;
    font-size: 14px;
  }

  .speeds label {
    padding: 4px 10px;
    font-size: 14px;
    color: black;
    background: white;
  }
</style>
