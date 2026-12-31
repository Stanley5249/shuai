<script lang="ts">
  import type { Snippet } from "svelte";
  import Logo from "./Logo.svelte";

  type Props = {
    /** The one line under the name. It keeps its place while it is empty. */
    line: Snippet;
    /** A column of fields and buttons, in the same place on each screen. */
    children: Snippet;
    /** What may grow, below everything that must hold still. */
    below?: Snippet;
  };
  let { line, children, below }: Props = $props();
</script>

<div class="front">
  <h1><Logo /></h1>
  <p role="status">{@render line()}</p>
  <div class="column">{@render children()}</div>
  {@render below?.()}
</div>

<style>
  .front {
    display: grid;
    grid-row: 2;
    align-self: start;
    justify-items: center;
    padding-bottom: var(--space-4);
    text-align: center;
  }

  .column {
    display: grid;
    gap: var(--space-2);
    width: var(--size-column);
    margin-top: var(--space-menu);
  }
</style>
