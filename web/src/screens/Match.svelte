<script lang="ts">
  import Board from "../components/Board.svelte";
  import Dialog from "../components/Dialog.svelte";
  import type GameMap from "../components/Map.svelte";
  import type { Live } from "../game/live.svelte.ts";
  import type { Room, Stage } from "../game/room.svelte.ts";
  import { colorOf } from "../game/theme.ts";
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
  const replay = $derived(`/replays/${encodeURIComponent(live.start.replay_id)}`);
  const thoughts = $derived(
    settings.showsThoughts
      ? [...live.thoughts].filter(([player]) => pov === undefined || pov === player)
      : [],
  );
  const marks = $derived({
    cursor: isPlaying ? live.cursor : undefined,
    queue: live.queue,
    thoughts: thoughts.map(([, each]) => each),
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

<svelte:window onkeydown={keydown} />

{#if live.frame}
  <Board
    frame={live.frame}
    {usernames}
    colors={playerColors}
    {marks}
    canLook={live.player === undefined}
    bind:pov
    bind:map
    onpick={isPlaying ? (tile) => live.click(tile) : undefined}
  >
    {#snippet left()}
      {#if !isPlaying}<a class="button" href="/">Exit</a>{/if}
    {/snippet}
    {#snippet corner()}
      <div class="thoughts">
        {#each thoughts as [player, { win }] (player)}
          <p class="block">
            <span class="chip" style:--player={colorOf(playerColors[player])}>
              {usernames[player]}
            </span>
            {Math.round(100 * win)}% to win
          </p>
        {/each}
        <button
          class="button"
          type="button"
          onclick={() => room.showThoughts(!settings.showsThoughts)}
        >
          {settings.showsThoughts ? "Hide" : "Show"} Bot Thoughts
        </button>
      </div>
    {/snippet}
  </Board>
{/if}

{#if isSurrendering && isPlaying}
  <Dialog kind="popup" title="Surrender?" onclose={cancel}>
    <p>Your general falls and the game ends for you.</p>
    {#snippet footer()}
      <button class="button inverted" type="button" onclick={() => live.surrender()}>
        Surrender
      </button>
      <button class="button" type="button" onclick={cancel}>Cancel</button>
    {/snippet}
  </Dialog>
{:else if stage.name !== "playing" && dismissed !== stage.name}
  <Dialog kind="popup" title={stage.name === "over" ? stage.title : "Game Over"} onclose={close}>
    <p>{stage.reason}</p>
    {#snippet footer()}
      <button class="button inverted" type="button" onclick={() => room.join()}>
        {room.isSpectator ? "Watch Next" : "Play Again"}
      </button>
      {#if stage.name === "over"}
        <a class="button" href={replay}>Watch Replay</a>
      {:else}
        <button class="button" type="button" onclick={close}>Keep Watching</button>
      {/if}
      <a class="button" href="/">Exit</a>
    {/snippet}
  </Dialog>
{/if}

<style>
  .thoughts {
    display: grid;
    gap: var(--space-1);
    justify-items: start;
  }
</style>
