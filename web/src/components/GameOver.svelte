<script lang="ts">
  import type { Lab } from "../lab.svelte.ts";
  import { colorOf } from "../theme.ts";

  type Props = { lab: Lab; onsetup: () => void };
  let { lab, onsetup }: Props = $props();
  let dialog: HTMLDialogElement;

  const { view, start } = $derived(lab);
  const winners = $derived(
    start.usernames.flatMap((name, player) =>
      view.teams[player] === view.winning_team
        ? [{ name, color: colorOf(start.colors[player]) }]
        : [],
    ),
  );

  $effect(() => {
    if (!lab.finished) return;
    dialog.showModal();
    // Otherwise the first button takes the focus and looks chosen.
    dialog.focus();
  });
</script>

<dialog
  bind:this={dialog}
  class="alert"
  tabindex="-1"
  aria-labelledby="result"
  onclose={() => (lab.finished = false)}
>
  <div class="content">
    <h2 id="result">Game Over</h2>
    <p>
      {#each winners as { name, color } (name)}
        <strong class="player" style:--player={color}>{name}</strong>
      {/each}
      won.
    </p>
    <button
      class="inverted"
      onclick={() => {
        dialog.close();
        lab.togglePlaying();
      }}
    >
      Watch Replay
    </button>
    <button
      class="inverted"
      onclick={() => {
        dialog.close();
        onsetup();
      }}
    >
      New Game
    </button>
    <button onclick={() => dialog.close()}>Close</button>
  </div>
</dialog>

<style>
  .content {
    display: grid;
    gap: var(--space-2);
    justify-items: center;
  }

  p {
    margin-bottom: var(--space-2);
  }
</style>
