<script lang="ts" module>
  const ICONS = {
    play: "M4 4H20V20H4ZM4 8H20M4 16H20M8 4V8M12 4V8M16 4V8M8 16V20M12 16V20M16 16V20",
    keys: "M2 6H22V18H2ZM6 10H6.1M10 10H10.1M14 10H14.1M18 10H18.1M7 14H17",
  };
</script>

<script lang="ts">
  type Props = { label: string; icon: keyof typeof ICONS } & (
    | { href: string; onclick?: never }
    | { onclick: () => void; href?: never }
  );
  let { label, icon, href, onclick }: Props = $props();
</script>

{#snippet content()}
  {label}
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
    <path d={ICONS[icon]} stroke-linecap="round" stroke-linejoin="round" />
  </svg>
{/snippet}

{#if href}
  <a class="side-button" {href}>{@render content()}</a>
{:else}
  <button class="side-button" type="button" {onclick}>{@render content()}</button>
{/if}
