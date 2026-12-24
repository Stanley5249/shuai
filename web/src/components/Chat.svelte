<script lang="ts">
  import { COLORS, turnLabel } from "../names.ts";
  import type { ChatMessage } from "../protocol.ts";

  type Props = { messages: ChatMessage[]; onsend: (text: string) => void };
  let { messages, onsend }: Props = $props();

  let list: HTMLElement;
  let input: HTMLInputElement;
  let text = $state("");

  export function focus() {
    input.focus();
  }

  $effect(() => {
    if (messages.length > 0) list.scrollTop = list.scrollHeight;
  });

  function send(event: SubmitEvent) {
    event.preventDefault();
    if (text.trim()) onsend(text);
    text = "";
    // The keyboard goes back to the game.
    input.blur();
  }
</script>

<form onsubmit={send}>
  <div bind:this={list}>
    {#each messages as message, index (index)}
      <p class={{ notice: !message.username }}>
        {#if message.turn !== undefined}<small>{turnLabel(message.turn).slice(5)}</small>{/if}
        {#if message.username}
          <b style:color={COLORS[message.playerColor ?? -1]}>{message.username}:</b>
        {/if}
        {message.text}
      </p>
    {/each}
  </div>
  <input
    bind:this={input}
    bind:value={text}
    aria-label="Chat"
    placeholder="Press [enter] to chat."
    maxlength="200"
    onkeydown={(event) => {
      if (event.key === "Escape") input.blur();
    }}
  />
</form>

<style>
  form {
    position: fixed;
    bottom: 0;
    left: 0;
    z-index: 25;
    width: 350px;
    background: rgb(0 0 0 / 50%);
  }

  div {
    max-height: 200px;
    overflow-y: auto;
    text-align: left;
    scrollbar-width: thin;
    scrollbar-color: #aaa transparent;
  }

  p {
    padding: 3px 6px;
    font-size: 14px;
    overflow-wrap: anywhere;
  }

  .notice {
    font-weight: 700;
  }

  small {
    margin-right: 4px;
    color: #aaa;
  }

  b {
    padding: 0 3px;
    background: white;
  }

  input {
    box-sizing: border-box;
    width: 100%;
    padding: 5px;
    font-size: 14px;
  }
</style>
