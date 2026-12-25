<script lang="ts">
  import type { Lab } from "../lab.svelte.ts";
  import { formatTurn, parseTurn } from "../turn.ts";

  let { lab }: { lab: Lab } = $props();
  /** What the user types, or `undefined` to show the turn of the game. */
  let draft = $state<string>();
  let input: HTMLInputElement;

  function jump(event: SubmitEvent) {
    event.preventDefault();
    const turn = parseTurn(draft ?? "");
    if (turn !== undefined) lab.seek(turn);
    // The keyboard goes back to the game.
    input.blur();
  }
</script>

<form title="Jump to turn" onsubmit={jump}>
  <label for="turn">Turn</label>
  <input
    bind:this={input}
    id="turn"
    disabled={lab.resuming}
    class="field number"
    inputmode="decimal"
    autocomplete="off"
    value={draft ?? formatTurn(lab.view.turn)}
    onfocus={() => input.select()}
    oninput={() => (draft = input.value)}
    onblur={() => (draft = undefined)}
  />
</form>

<style>
  form {
    display: flex;
    gap: var(--space-1);
    align-items: center;
  }

  input {
    width: var(--size-number);
  }
</style>
