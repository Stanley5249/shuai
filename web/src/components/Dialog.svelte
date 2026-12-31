<script lang="ts">
  import type { Snippet } from "svelte";

  type Props = {
    /** A sheet fills most of the window. A popup is as tall as its message. */
    kind: "sheet" | "popup" | "result";
    title: string;
    children: Snippet;
    footer: Snippet;
    /** What Escape does. */
    onclose: () => void;
  };
  let { kind, title, children, footer, onclose }: Props = $props();

  function open(dialog: HTMLDialogElement) {
    const focused = document.activeElement;
    dialog.showModal();
    // A key held when the game ends must not dismiss the result or rejoin the room.
    if (kind === "result") dialog.focus();
    // The browser only returns the focus if a dialog closes before it leaves the page.
    return () => focused instanceof HTMLElement && focused.focus();
  }
</script>

<dialog
  class={kind}
  aria-label={title}
  {@attach open}
  oncancel={(event) => {
    event.preventDefault();
    onclose();
  }}
>
  <header>
    <h2>{title}</h2>
    {#if kind !== "sheet"}
      <button class="close" aria-label="Close" type="button" onclick={onclose}>&times;</button>
    {/if}
  </header>
  <div class="body">{@render children()}</div>
  <footer>{@render footer()}</footer>
</dialog>

<style>
  dialog[open] {
    display: grid;
  }

  .sheet {
    grid-template-rows: auto minmax(0, 1fr) auto;
  }

  .popup,
  .result {
    gap: var(--space-3);
  }

  .result footer {
    flex-direction: column;
    align-items: center;
  }

  .sheet > .body {
    padding: var(--space-3);
    overflow: auto;
  }

  footer {
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-2);
    justify-content: center;
  }
</style>
