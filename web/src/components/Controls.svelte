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
  <div class="tabs">
    <Tabs label="Controls for" options={names} {selected} onselect={(name) => (selected = name)} />
  </div>
  <dl>
    {#each TABS[selected] as { label, does } (label)}
      <dt>{does}</dt>
      <dd>
        {#each label.split(" ") as key (key)}<kbd>{key}</kbd>{/each}
      </dd>
    {/each}
  </dl>
</Dialog>

<style>
  .tabs {
    display: grid;
    justify-content: center;
  }

  dl {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    align-items: center;
    gap: var(--space-2) var(--space-3);
    margin-top: var(--space-3);
    text-align: end;
  }

  dd {
    display: flex;
    gap: var(--space-1);
  }
</style>
