<script lang="ts">
  import Board from "../components/Board.svelte";
  import type GameMap from "../components/Map.svelte";
  import Thoughts from "../components/Thoughts.svelte";
  import Tabs from "../components/Tabs.svelte";
  import { Playback } from "../game/playback.svelte.ts";
  import type { Replay } from "../game/playback.svelte.ts";
  import { formatTurn, parseTurn } from "../game/turn.ts";
  import { MAP_KEYS, press, REPLAY_KEYS } from "../keys.ts";
  import { settings } from "../settings.svelte.ts";

  let { replay }: { replay: Replay } = $props();

  /** The site plays two updates a second, which is 1x here. */
  const UPDATE = 500;
  const SPEEDS = [0.5, 1, 2, 5, 10, 25];

  // The page makes a new component for another replay.
  // svelte-ignore state_referenced_locally
  const playback = new Playback(replay);
  let map = $state<GameMap>();
  let pov = $state<number>();
  let jump: HTMLInputElement;

  const thoughts = $derived(
    settings.showsThoughts
      ? playback.thoughts.filter(([player]) => pov === undefined || pov === player)
      : [],
  );

  $effect(() => {
    if (!playback.isPlaying) return;
    const timer = setInterval(() => playback.tick(), UPDATE / playback.speed);
    return () => clearInterval(timer);
  });

  function keydown(event: KeyboardEvent) {
    if (map) press(MAP_KEYS, map, event);
    press(REPLAY_KEYS, playback, event);
  }

  function submit(event: SubmitEvent) {
    event.preventDefault();
    const turn = parseTurn(jump.value);
    if (turn === undefined) {
      jump.setCustomValidity("Enter a turn, such as 42. A dot after it adds half a turn.");
      jump.reportValidity();
      return;
    }
    playback.seek(turn - (replay.updates[0]?.turn ?? 0));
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
  bind:pov
  bind:map
>
  {#snippet left()}
    <form class="block" onsubmit={submit}>
      <label for="jump">Jump to turn:</label>
      <input
        bind:this={jump}
        id="jump"
        aria-label="Jump to turn"
        inputmode="decimal"
        autocomplete="off"
        placeholder={formatTurn(playback.frame.turn)}
        oninput={() => jump.setCustomValidity("")}
      />
      <button aria-label="Jump">&rarr;</button>
    </form>
    <a class="button" href="/replays">Exit</a>
  {/snippet}
  {#snippet bottom()}
    <Thoughts {thoughts} usernames={replay.usernames} colors={replay.colors} />
    {#if replay.thoughts.length > 0}
      <button
        class="button"
        type="button"
        onclick={() => (settings.showsThoughts = !settings.showsThoughts)}
      >
        {settings.showsThoughts ? "Hide" : "Show"} Bot Thoughts
      </button>
    {/if}
    <Tabs
      label="Speed"
      options={SPEEDS}
      suffix="x"
      selected={playback.speed}
      onselect={(speed) => (playback.speed = speed)}
    />
    <div class="joined">
      <button type="button" onclick={() => playback.step(-1)}><kbd>[&larr;]</kbd>Back</button>
      <button type="button" onclick={() => playback.toggle()}>
        <kbd>[spacebar]</kbd>Toggle Auto Play
      </button>
      <button type="button" onclick={() => playback.step(1)}><kbd>[&rarr;]</kbd>Next Move</button>
    </div>
  {/snippet}
</Board>

<style>
  input {
    width: var(--size-jump);
  }

  /* The players need the space. */
  @media (width < 500px) {
    label,
    form > button {
      display: none;
    }
  }
</style>
