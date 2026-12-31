<script lang="ts">
  import Icon from "../components/Icon.svelte";
  import { colorOf } from "../game/theme.ts";

  type Props = {
    usernames: string[];
    colors: number[];
    /** The seat of the user, or `undefined` for a spectator. */
    player: number | undefined;
  };
  let { usernames, colors, player }: Props = $props();
</script>

<svelte:head>
  <title>Game Starting... | shuai</title>
</svelte:head>

<main class="starting">
  <div class="strip exit">
    <a href="/" aria-label="Exit" title="Leave the room"><Icon name="exit" /></a>
  </div>
  <h2 role="status">Game Starting...</h2>
  {#if player !== undefined}
    <p style:--player={colorOf(colors[player])}>You are: <i class="swatch"></i></p>
  {:else}
    {#each usernames as username, seat (seat)}
      <p style:--player={colorOf(colors[seat])}><i class="swatch"></i> {username}</p>
    {/each}
  {/if}
</main>

<style>
  main {
    position: relative;
    display: grid;
    gap: var(--space-2);
    align-content: center;
    justify-items: center;
    height: 100%;
    text-align: center;
  }

  .exit {
    position: absolute;
    top: 0;
    left: 0;
  }

  p {
    max-width: var(--size-roster);
    overflow-wrap: anywhere;
  }
</style>
