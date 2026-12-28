<script lang="ts">
  import { listReplays, openFile } from "../replays.ts";
  import { formatTurn } from "../game/turn.ts";
  import { colorOf } from "../game/theme.ts";
  import { router } from "../route.svelte.ts";
  import Dialog from "./Dialog.svelte";

  let error = $state<string>();
  let id = $state("");
  const list = listReplays();
  const close = () => router.go("/");
  const saved = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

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
    <label class="button">
      Open File
      <input
        type="file"
        accept=".gior,.json"
        hidden
        onchange={({ currentTarget }) => void choose(currentTarget)}
      />
    </label>
  </form>
  {#if error}<p role="alert">{error}</p>{/if}
  {#await list}
    <p>Loading...</p>
  {:then entries}
    {#if entries.length > 0}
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
          {#each entries as entry (entry.id)}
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
