<script lang="ts">
  import { router } from "../route.svelte.ts";
  import Board from "../components/Board.svelte";
  import type GameMap from "../components/Map.svelte";
  import Icon from "../components/Icon.svelte";
  import Tabs from "../components/Tabs.svelte";
  import Thoughts from "../components/Thoughts.svelte";
  import { Playback } from "../game/playback.svelte.ts";
  import type { Replay } from "../game/playback.svelte.ts";
  import { formatTurn, parseTurn } from "../game/turn.ts";
  import { MAP_KEYS, press, REPLAY_KEYS } from "../keys.ts";
  import { settings } from "../settings.svelte.ts";

  let { replay }: { replay: Replay } = $props();

  /** The site plays two updates a second, which is 1x here. */
  const UPDATE = 500;
  const SPEEDS = [0.5, 1, 2, 5, 10, 25];
  /** How many updates Back and Next cross. */
  const STEPS = { Move: 1, Turn: 2, Round: 50 } as const;
  const steps = Object.keys(STEPS) as (keyof typeof STEPS)[];
  // The page makes a new component for another replay.
  // svelte-ignore state_referenced_locally
  const playback = new Playback(replay);
  let map = $state<GameMap>();
  let jump = $state<HTMLInputElement>();
  let controls = $state<"dock" | "options" | "hidden">("dock");
  const hidden = $derived(controls === "hidden");
  const step = $derived(steps.find((name) => STEPS[name] === playback.stepSize) ?? "Move");
  const action = $derived.by(() => {
    if (playback.isPlaying) return { label: "Pause", icon: "pause" } as const;
    if (playback.index === playback.last) return { label: "Restart", icon: "restart" } as const;
    return { label: "Play", icon: "play" } as const;
  });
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

  function stepBy(name: keyof typeof STEPS) {
    playback.stepSize = STEPS[name];
  }

  function keydown(event: KeyboardEvent) {
    if (event.code === "Escape" && controls === "options") {
      event.preventDefault();
      controls = "dock";
      return;
    }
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
    controls = "dock";
  }
</script>

<svelte:head>
  <title>{replay.usernames.join(" vs ")} | shuai</title>
</svelte:head>
<svelte:window onkeydown={keydown} />

<Board
  frame={playback.frame}
  mode="Replay"
  usernames={replay.usernames}
  colors={replay.colors}
  marks={{ thoughts: thoughts.map(([, each]) => each), hidden: settings.hiddenLayers }}
  canLook
  bind:pov={playback.pov}
  bind:map
>
  {#snippet exit()}
    <a href="/replays" aria-label="Exit" title="Exit to the replays [Esc]"><Icon name="exit" /></a>
  {/snippet}
  {#snippet reports()}
    {#if !hidden && replay.thoughts.length}
      <Thoughts
        isShown={showsThoughts}
        ontoggle={() => (showsThoughts = !showsThoughts)}
        {thoughts}
        usernames={replay.usernames}
        colors={replay.colors}
      />
    {/if}
  {/snippet}
  {#snippet dock()}
    {#if controls === "options"}
      <div class="block options" id="options">
        <span>Speed</span>
        <Tabs
          label="Speed"
          options={SPEEDS}
          selected={playback.speed}
          suffix="x"
          onselect={(speed) => (playback.speed = speed)}
        />
        <span>Step by</span>
        <Tabs label="Step by" options={steps} selected={step} onselect={stepBy} />
        <label for="jump">Go to turn</label>
        <form onsubmit={submit}>
          <input
            bind:this={jump}
            id="jump"
            inputmode="decimal"
            autocomplete="off"
            placeholder={formatTurn(playback.frame.turn)}
            oninput={({ currentTarget }) => currentTarget.setCustomValidity("")}
          />
          <span class="muted">of {formatTurn(replay.updates[playback.last]?.turn ?? 0)}</span>
          <button class="link">Go</button>
          <button class="link hide" type="button" onclick={() => (controls = "hidden")}>
            Hide Controls
          </button>
        </form>
      </div>
    {/if}
    <div class="strip keys">
      {#if hidden}
        <button type="button" class="wide" onclick={() => (controls = "dock")}>
          Show Controls
        </button>
      {:else}
        <button
          type="button"
          aria-label="Back"
          title={`Back one ${step.toLowerCase()} [←]`}
          disabled={playback.index === 0}
          onclick={() => playback.step(-1)}
        >
          <Icon name="back" />
        </button>
        <button
          type="button"
          class="wide"
          aria-pressed={playback.isPlaying}
          title={`${action.label} [Space]`}
          onclick={() => playback.toggle()}
        >
          <Icon name={action.icon} />{action.label}
        </button>
        <button
          type="button"
          aria-label="Next"
          title={`Next ${step.toLowerCase()} [→]`}
          disabled={playback.index === playback.last}
          onclick={() => playback.step(1)}
        >
          <Icon name="next" />
        </button>
        <button
          type="button"
          class="options-key"
          aria-label="Replay Options"
          title="Speed, steps and turns"
          aria-expanded={controls === "options"}
          aria-controls="options"
          onclick={() => (controls = controls === "options" ? "dock" : "options")}
        >
          <Icon name="options" />{playback.speed}x
        </button>
      {/if}
    </div>
  {/snippet}
</Board>

<style>
  /* Over the map, so that the map keeps its place. */
  .options {
    position: absolute;
    bottom: var(--space-dock);
    display: grid;
    grid-template-columns: auto auto;
    align-items: center;
    justify-items: start;
    gap: var(--space-2);
    width: max-content;
    max-width: var(--size-options);
  }

  form {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
  }

  /* The names meet their controls at one line, as in the options of the site. */
  .options > :is(span, label) {
    justify-self: end;
  }

  .hide {
    margin-left: auto;
  }

  @media (width < 500px) {
    .options {
      grid-template-columns: minmax(0, 1fr);
      justify-items: center;
      gap: var(--space-1);
      width: var(--size-reports);
    }

    .options > :is(span, label) {
      justify-self: center;
    }
  }
</style>
