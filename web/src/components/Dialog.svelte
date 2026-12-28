<script lang="ts">
  import type { Snippet } from "svelte";

  type Props = {
    /** A sheet fills most of the window. A popup is as tall as its message. */
    kind: "sheet" | "popup";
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
  <header><h2>{title}</h2></header>
  <div class="body">{@render children()}</div>
  <footer>{@render footer()}</footer>
</dialog>

<style>
  dialog[open] {
    display: grid;
    grid-template-rows: auto minmax(0, 1fr) auto;
  }

  .popup {
    gap: var(--space-3);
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
