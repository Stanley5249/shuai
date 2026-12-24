<script lang="ts">
  import type { Lab } from "../lab.svelte.ts";
  import { formatTurn, parseTurn } from "../turn.ts";

  let { lab }: { lab: Lab } = $props();
  let wanted = $state("");
  let input: HTMLInputElement;

  function jump(event: SubmitEvent) {
    event.preventDefault();
    const turn = parseTurn(wanted);
    if (turn !== undefined) lab.seek(turn);
    wanted = "";
    // The keyboard goes back to the game.
    input.blur();
  }
</script>

<form class="block" onsubmit={jump}>
  <label for="turn">Jump to turn:</label>
  <input
    bind:this={input}
    bind:value={wanted}
    id="turn"
    class="field"
    inputmode="decimal"
    autocomplete="off"
    placeholder={formatTurn(lab.view.turn)}
  />
  <button class="plain" aria-label="Jump">&rarr;</button>
</form>

<style>
  form {
    display: flex;
    gap: var(--space-1);
    align-items: center;
  }

  input {
    width: var(--size-turn);
  }
</style>
