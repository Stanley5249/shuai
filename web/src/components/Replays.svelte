<script lang="ts">
  import type { Entry } from "../replays.ts";
  import { listReplays, openFile } from "../replays.ts";
  import { formatTurn } from "../game/turn.ts";
  import { colorOf } from "../game/theme.ts";
  import { router } from "../route.svelte.ts";
  import Dialog from "./Dialog.svelte";

  let file: HTMLInputElement;
  let error = $state<string>();
  let id = $state("");
  let filter = $state("");
  const list = listReplays();
  const query = $derived(filter.trim().toLowerCase());
  const close = () => router.go("/");
  const saved = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

  function matches(entry: Entry) {
    return [entry.id, ...entry.usernames].some((text) => text.toLowerCase().includes(query));
  }

  function find(event: SubmitEvent) {
    event.preventDefault();
    // A link of the site ends with the ID; strip query strings, fragments, and trailing slashes.
    const cleaned = id.trim().split(/[?#]/)[0]?.replace(/\/+$/, "") ?? "";
    const name = cleaned.split("/").at(-1);
    if (name) router.go(`/replays/${encodeURIComponent(name)}`);
  }

  async function choose(input: HTMLInputElement) {
    const [file] = input.files ?? [];
    if (!file) return;
    try {
      router.go(`/replays/${encodeURIComponent(await openFile(file))}`);
    } catch (reason) {
      error = reason instanceof Error ? reason.message : String(reason);
      input.value = "";
    }
  }
</script>

<Dialog kind="sheet" title="Replays" onclose={close}>
  <form onsubmit={find}>
    <input bind:value={id} aria-label="Replay ID" placeholder="Replay ID or link" />
    <button class="button">Watch</button>
    <button type="button" class="button" onclick={() => file.click()}>Open File</button>
    <input
      bind:this={file}
      type="file"
      accept=".gior,.json"
      hidden
      onchange={({ currentTarget }) => void choose(currentTarget)}
    />
  </form>
  {#if error}<p role="alert">{error}</p>{/if}
  {#await list}
    <p>Loading...</p>
  {:then entries}
    {#if entries.length > 0}
      <input
        class="filter"
        type="search"
        aria-label="Filter saved games"
        placeholder="Filter by player or replay ID"
        bind:value={filter}
      />
      <table class="list">
        <thead>
          <tr>
            <th>Replay</th>
            <th>Players</th>
            <th>Turns</th>
            <th>Played</th>
          </tr>
        </thead>
        <tbody>
          {#each entries.filter(matches) as entry (entry.id)}
            <tr>
              <td><a href={`/replays/${encodeURIComponent(entry.id)}`}>{entry.id}</a></td>
              <td>
                <div class="names">
                  {#each entry.usernames as username, player (player)}
                    <span class="chip" style:--player={colorOf(player)}>{username}</span>
                  {/each}
                </div>
              </td>
              <td>{formatTurn(entry.turns)}</td>
              <td>{saved.format(entry.saved)}</td>
            </tr>
          {:else}
            <tr>
              <td colspan="4">No matching games.</td>
            </tr>
          {/each}
        </tbody>
      </table>
    {:else}
      <p>Games that you play here will appear in this list.</p>
    {/if}
  {:catch reason}
    <p role="alert">{reason instanceof Error ? reason.message : String(reason)}</p>
  {/await}
  {#snippet footer()}
    <button class="button inverted" type="button" onclick={close}>Exit</button>
  {/snippet}
</Dialog>

<style>
  .filter {
    width: var(--size-column);
    max-width: 100%;
    padding: var(--space-1);
    margin-bottom: var(--space-2);
  }

  .names {
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-1);
    justify-content: center;
  }

  form {
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-2);
    justify-content: center;
    margin-bottom: var(--space-3);
  }
</style>
