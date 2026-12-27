<script lang="ts">
  import { MAP_KEYS, PLAY_KEYS, REPLAY_KEYS } from "../keys.ts";
  import Dialog from "./Dialog.svelte";
  import Tabs from "./Tabs.svelte";

  let { onclose }: { onclose: () => void } = $props();

  const TABS = { Play: PLAY_KEYS, Replay: REPLAY_KEYS, Map: MAP_KEYS };
  const names = Object.keys(TABS) as (keyof typeof TABS)[];
  let selected = $state<keyof typeof TABS>("Play");
</script>

<Dialog kind="sheet" title="Controls" {onclose}>
  <Tabs label="Controls for" options={names} {selected} onselect={(name) => (selected = name)} />
  <dl class="keys">
    {#each TABS[selected] as { label, does } (label)}
      <dt><kbd>{label}</kbd></dt>
      <dd>{does}</dd>
    {/each}
  </dl>
  {#snippet footer()}
    <button class="button inverted" type="button" onclick={onclose}>Exit</button>
  {/snippet}
</Dialog>

<style>
  dl {
    display: grid;
    grid-template-columns: var(--size-key) minmax(0, var(--size-column));
    gap: var(--space-2) var(--space-3);
    justify-content: center;
    margin-top: var(--space-3);
  }
</style>
