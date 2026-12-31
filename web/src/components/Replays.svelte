<script lang="ts">
  import type { Entry } from "../replays.ts";
  import { listReplays, openFile } from "../replays.ts";
  import { formatTurn } from "../game/turn.ts";
  import { router } from "../route.svelte.ts";
  import Dialog from "./Dialog.svelte";

  let file: HTMLInputElement;
  let error = $state<string>();
  let search = $state("");
  const list = listReplays();
  /** A link of the site ends with the ID. */
  const id = $derived(search.trim().split(/[?#]/)[0]?.replace(/\/+$/, "").split("/").at(-1) ?? "");
  const query = $derived(id.toLowerCase());
  const close = () => router.go("/");
  const saved = new Intl.DateTimeFormat(undefined, { dateStyle: "short", timeStyle: "short" });

  function matches(entry: Entry) {
    return [entry.id, ...entry.usernames].some((text) => text.toLowerCase().includes(query));
  }

  /** Opens the game of a link, the only match, or the ID of a game that is not in the list. */
  async function find(event: SubmitEvent) {
    event.preventDefault();
    if (!id) return;
    const isLink = search.includes("/");
    const found = isLink ? [] : (await list.catch(() => [])).filter(matches);
    const [only] = found;
    if (found.length > 1 && !found.some((entry) => entry.id === id)) return;
    const name = found.length === 1 && only ? only.id : id;
    router.go(`/replays/${encodeURIComponent(name)}`);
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

<Dialog kind="list" title="Replays" onclose={close}>
  <form onsubmit={(event) => void find(event)}>
    <input
      type="text"
      aria-label="Find a replay"
      placeholder="Player, replay ID or link"
      autocomplete="off"
      spellcheck="false"
      bind:value={search}
    />
    <button class="button" disabled={!id}>Watch</button>
    <button type="button" class="button quiet" onclick={() => file.click()}>Open File</button>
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
    <p role="status">Loading...</p>
  {:then entries}
    {#if entries.length > 0}
      <table class="games">
        <thead>
          <tr>
            <th>Time</th>
            <th>Turns</th>
            <th>Result</th>
          </tr>
        </thead>
        <tbody>
          {#each entries.filter(matches) as entry (entry.id)}
            <tr>
              <td>
                <a
                  href={`/replays/${encodeURIComponent(entry.id)}`}
                  title={`Replay ${entry.id}`}
                  aria-label={`Watch ${entry.usernames.join(" vs ")}, ${saved.format(entry.saved)}`}
                >
                  {saved.format(entry.saved)}
                </a>
              </td>
              <td>{formatTurn(entry.turns)}</td>
              <td>
                {#each entry.usernames as username, player (player)}
                  {const hasWon = $derived(entry.winners?.includes(player))}
                  <div class={{ won: hasWon }} title={hasWon ? "Winner" : undefined}>
                    {username}
                  </div>
                {/each}
              </td>
            </tr>
          {:else}
            <tr>
              <td colspan="3">No saved game matches. Watch looks for this ID on generals.io.</td>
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
</Dialog>

<style>
  form {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: var(--space-2);
    margin-bottom: var(--space-3);
  }

  input {
    flex: 1 1 var(--size-search);
    min-width: 0;
  }
</style>
