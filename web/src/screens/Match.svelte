<script lang="ts">
  import Board from "../components/Board.svelte";
  import Icon from "../components/Icon.svelte";
  import Dialog from "../components/Dialog.svelte";
  import type GameMap from "../components/Map.svelte";
  import Thoughts from "../components/Thoughts.svelte";
  import type { Live } from "../game/live.svelte.ts";
  import type { Room, Stage } from "../game/room.svelte.ts";
  import { MAP_KEYS, PLAY_KEYS, press } from "../keys.ts";
  import { settings } from "../settings.svelte.ts";

  type Props = { room: Room; stage: Extract<Stage, { live: Live }>; live: Live };
  let { room, stage, live }: Props = $props();

  let map = $state<GameMap>();
  let pov = $state<number>();
  let isSurrendering = $state(false);
  /** The stage whose message the user closed. */
  let dismissed = $state<Stage["name"]>("playing");

  const { usernames, playerColors } = $derived(live.start);
  const isPlaying = $derived(stage.name === "playing" && live.player !== undefined);
  const result = $derived(stage.name !== "playing" && dismissed !== stage.name ? stage : undefined);
  const mode = $derived.by(() => {
    if (isPlaying) return "Playing";
    if (stage.name === "over") return "Game Over";
    return "Watching";
  });
  const again = $derived(room.isSpectator ? "Watch Next" : "Play Again");
  const replay = $derived(`/replays/${encodeURIComponent(live.start.replay_id)}`);
  const thoughts = $derived(
    settings.showsThoughts
      ? [...live.thoughts].filter(([player]) => pov === undefined || pov === player)
      : [],
  );
  const marks = $derived({
    cursor: isPlaying ? live.cursor : undefined,
    queue: isPlaying ? live.queue : [],
    thoughts: result ? [] : thoughts.map(([, each]) => each),
    hidden: settings.hiddenLayers,
  });

  const cancel = () => (isSurrendering = false);
  const close = () => (dismissed = stage.name);

  function keydown(event: KeyboardEvent) {
    if (!map) return;
    press(MAP_KEYS, map, event);
    if (isPlaying) {
      press(PLAY_KEYS, { live, map, askSurrender: () => (isSurrendering = true) }, event);
    }
  }
</script>

<svelte:head>
  <title>{mode} | shuai</title>
</svelte:head>
<svelte:window onkeydown={keydown} />

{#snippet next()}
  <div class="strip keys">
    <button type="button" aria-pressed="true" class="wide" onclick={() => room.join()}>
      {again}
    </button>
    <a class="wide" href={replay} target="_blank" rel="noopener">Watch Replay</a>
  </div>
{/snippet}

{#if live.frame}
  <Board
    frame={live.frame}
    player={live.player}
    {mode}
    {usernames}
    colors={playerColors}
    {marks}
    canLook={live.player === undefined}
    bind:pov
    bind:map
    onpick={isPlaying ? (tile) => live.click(tile) : undefined}
    dock={stage.name === "over" ? next : undefined}
    isCovered={result !== undefined}
  >
    {#snippet exit()}
      {#if isPlaying}
        <button
          type="button"
          aria-label="Surrender"
          title="Surrender [Esc]"
          onclick={() => (isSurrendering = true)}
        >
          <Icon name="flag" />
        </button>
      {:else}
        <a href="/" aria-label="Exit" title="Exit to the menu"><Icon name="exit" /></a>
      {/if}
    {/snippet}
    {#snippet reports()}
      <Thoughts
        isShown={settings.showsThoughts}
        ontoggle={() => room.showThoughts(!settings.showsThoughts)}
        {thoughts}
        {usernames}
        colors={playerColors}
      />
    {/snippet}
  </Board>
{/if}

{#if isSurrendering && isPlaying}
  <Dialog kind="popup" title="Surrender?" onclose={cancel}>
    <p>Your general falls and the game ends for you.</p>
    {#snippet footer()}
      <button class="button quiet" type="button" onclick={cancel}>Keep Playing</button>
      <button class="button" type="button" onclick={() => live.surrender()}>Surrender</button>
    {/snippet}
  </Dialog>
{:else if result}
  <Dialog kind="result" title={result.name === "over" ? result.title : "Game Over"} onclose={close}>
    {#if typeof result.reason !== "string"}
      <p>You were defeated by <strong>{result.reason.killer}</strong>.</p>
    {:else if result.reason}
      <p>{result.reason}</p>
    {/if}
    {#snippet footer()}
      <button class="button" type="button" onclick={() => room.join()}>
        {again}
      </button>
      {#if result.name === "over"}
        <a class="button quiet" href={replay} target="_blank" rel="noopener">Watch Replay</a>
      {:else}
        <button class="button quiet" type="button" onclick={close}>Keep Watching</button>
      {/if}
      <a class="button quiet" href="/">Exit</a>
    {/snippet}
  </Dialog>
{/if}
