<script lang="ts">
  import Icon from "./Icon.svelte";
  import type { IconName } from "./Icon.svelte";

  type Props = { label: string; icon: IconName } & (
    | { href: string; onclick?: never }
    | { onclick: () => void; href?: never }
  );
  let { label, icon, href, onclick }: Props = $props();
</script>

{#if href}
  <a class="side-button" {href}>{label}<Icon name={icon} /></a>
{:else}
  <button class="side-button" type="button" {onclick}>{label}<Icon name={icon} /></button>
{/if}
