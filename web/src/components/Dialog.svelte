<script lang="ts">
  import type { Snippet } from "svelte";
  import Icon from "./Icon.svelte";

  type Props = {
    /** A list fills the window, a sheet is a page of text and a popup is as tall as its message. */
    kind: "list" | "sheet" | "popup" | "result";
    title: string;
    children: Snippet;
    footer?: Snippet;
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
  closedby={kind === "list" || kind === "sheet" ? "any" : undefined}
  {@attach open}
  oncancel={(event) => {
    event.preventDefault();
    onclose();
  }}
>
  <header>
    <h2>{title}</h2>
  </header>
  <div class="body">{@render children()}</div>
  {#if footer}<footer>{@render footer()}</footer>{/if}
  {#if kind !== "popup"}
    <button class="close" aria-label="Close" title="Close [Esc]" type="button" onclick={onclose}>
      <Icon name="close" />
    </button>
  {/if}
</dialog>

<style>
  dialog[open] {
    display: grid;
  }

  :is(.list, .sheet) {
    grid-template-rows: auto minmax(0, 1fr);
  }

  :is(.list, .sheet) > .body {
    padding: var(--space-3);
    overflow: auto;
  }

  .popup,
  .result {
    gap: var(--space-3);
  }

  footer {
    display: grid;
    grid-auto-columns: 1fr;
    gap: var(--space-2);
  }

  @media (width >= 400px) {
    .popup footer {
      grid-auto-flow: column;
    }
  }
</style>
