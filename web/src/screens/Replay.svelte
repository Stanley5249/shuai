<script lang="ts">
  import { router } from "../route.svelte.ts";
  import Board from "../components/Board.svelte";
  import type GameMap from "../components/Map.svelte";
  import Thoughts from "../components/Thoughts.svelte";
  import { Playback } from "../game/playback.svelte.ts";
  import type { Replay } from "../game/playback.svelte.ts";
  import { formatTurn, parseTurn } from "../game/turn.ts";
  import { MAP_KEYS, press, REPLAY_KEYS } from "../keys.ts";

  let { replay }: { replay: Replay } = $props();

  /** The site plays two updates a second, which is 1x here. */
  const UPDATE = 500;
  const SPEEDS = [0.5, 1, 2, 5, 10, 25];
  // The page makes a new component for another replay.
  // svelte-ignore state_referenced_locally
  const playback = new Playback(replay);
  let map = $state<GameMap>();
  let jump = $state<HTMLInputElement>();
  let controls = $state<"compact" | "options" | "hidden">("compact");
  const hidden = $derived(controls === "hidden");
  let showsThoughts = $state(false);

  const thoughts = $derived(
    showsThoughts && !hidden
      ? playback.thoughts.filter(
          ([player]) => playback.pov === undefined || playback.pov === player,
        )
      : [],
  );

  $effect(() => {
    if (!playback.isPlaying) return;
    const timer = setInterval(() => playback.tick(), UPDATE / playback.speed);
    return () => clearInterval(timer);
  });

  function keydown(event: KeyboardEvent) {
    if (map) press(MAP_KEYS, map, event);
    press(REPLAY_KEYS, { playback, exit: () => router.go("/replays") }, event);
  }

  function submit(event: SubmitEvent) {
    event.preventDefault();
    if (!jump) return;
    const turn = parseTurn(jump.value);
    if (turn === undefined) {
      jump.setCustomValidity("Enter a turn, such as 42. A dot after it adds half a turn.");
      jump.reportValidity();
      return;
    }
    playback.jump(turn);
    jump.value = "";
    // The keyboard goes back to the replay.
    jump.blur();
  }
</script>

<svelte:window onkeydown={keydown} />

<Board
  frame={playback.frame}
  usernames={replay.usernames}
  colors={replay.colors}
  marks={{ thoughts: thoughts.map(([, each]) => each) }}
  canLook
  bind:pov={playback.pov}
  bind:map
>
  {#snippet menu()}
    <button
      type="button"
      aria-label={hidden ? "Show Controls" : "Replay Options"}
      title={hidden ? "Show Controls" : "Replay options"}
      aria-expanded={controls === "options"}
      onclick={() => (controls = controls === "compact" ? "options" : "compact")}
    >
      {hidden ? "Show" : "Replay"}
      {#if !hidden}
        <svg
          class="chevron"
          viewBox="0 0 10 6"
          fill="none"
          stroke="currentColor"
          aria-hidden="true"
        >
          <path d="M1 1L5 5L9 1" stroke-width="1.5" stroke-linecap="round" />
        </svg>
      {/if}
    </button>
  {/snippet}
  {#snippet left()}
    {#if controls === "options"}
      <div class="options">
        <div class="block playback">
          <label for="speed">Speed</label>
          <select
            id="speed"
            bind:value={playback.speed}
            onchange={({ currentTarget }) => currentTarget.blur()}
          >
            {#each SPEEDS as speed (speed)}
              <option value={speed}>{speed}x</option>
            {/each}
          </select>
          <label for="step">Step by</label>
          <select
            id="step"
            bind:value={playback.stepSize}
            onchange={({ currentTarget }) => currentTarget.blur()}
          >
            <option value={1}>Move</option>
            <option value={2}>Turn</option>
            <option value={50}>Round</option>
          </select>
        </div>
        <form class="block jump" onsubmit={submit}>
          <label for="jump">Jump to turn:</label>
          <input
            bind:this={jump}
            id="jump"
            aria-label="Jump to turn"
            inputmode="decimal"
            autocomplete="off"
            placeholder={formatTurn(playback.frame.turn)}
            oninput={({ currentTarget }) => currentTarget.setCustomValidity("")}
          />
          <button aria-label="Jump">&rarr;</button>
        </form>

        {#if replay.thoughts.length}
          <button class="button compact" onclick={() => (showsThoughts = !showsThoughts)}>
            {showsThoughts ? "Hide" : "Show"} Bot Thoughts
          </button>
        {/if}
        <button class="button compact" onclick={() => (controls = "hidden")}>Hide Controls</button>
        <a class="button compact" href="/replays">Exit [Esc]</a>
      </div>
    {/if}
  {/snippet}
  {#snippet reports()}
    {#if !hidden && replay.thoughts.length && showsThoughts}
      {#if thoughts.length}
        <Thoughts {thoughts} usernames={replay.usernames} colors={replay.colors} />
      {:else}
        <span class="block estimate">No prediction</span>
      {/if}
    {/if}
  {/snippet}
  {#snippet bottom()}
    {#if !hidden}
      <div class="joined transport">
        <button type="button" title="Back [←]" onclick={() => playback.step(-1)}>Back</button>
        <button
          type="button"
          title="Play or pause [Space]"
          class={{ playing: playback.isPlaying }}
          onclick={() => playback.toggle()}
        >
          {playback.isPlaying ? "Pause" : playback.index === playback.last ? "Restart" : "Play"}
        </button>
        <button type="button" title="Next [→]" onclick={() => playback.step(1)}>Next</button>
      </div>
    {/if}
  {/snippet}
</Board>

<style>
  .playback {
    display: grid;
    grid-template-columns: 1fr auto;
    align-items: center;
    gap: var(--space-1);
  }
  .options {
    display: grid;
    width: var(--size-form);
    gap: var(--space-1);
  }
</style>
