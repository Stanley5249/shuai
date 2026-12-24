<script lang="ts">
  import { turnLabel } from "../names.ts";
  import type { ReplaySummary } from "../protocol.ts";
  import { follow, navigate } from "../router.svelte.ts";
  import { loadReplay, opened } from "../replays.ts";

  let id = $state("");
  let error = $state("");
  const replays = fetch("/api/replays").then(
    (response) => response.json() as Promise<ReplaySummary[]>,
  );

  async function openFile(event: Event & { currentTarget: HTMLInputElement }) {
    const file = event.currentTarget.files?.[0];
    if (!file) return;
    try {
      const replay = await loadReplay(fetch("/api/replays", { method: "POST", body: file }));
      opened.set(replay.id, replay);
      navigate(`/replays/${encodeURIComponent(replay.id)}`);
    } catch (reason) {
      error = reason instanceof Error ? reason.message : String(reason);
    }
  }
</script>

<main class="page">
  <h1>Replays</h1>
  <form
    class="panel"
    onsubmit={(event) => {
      event.preventDefault();
      if (id.trim()) navigate(`/replays/${encodeURIComponent(id.trim())}`);
    }}
  >
    <input bind:value={id} aria-label="Replay ID" placeholder="Local or generals.io replay ID" />
    <button class="tiny">Open</button>
    <label>or open a .gior file <input type="file" accept=".gior" onchange={openFile} /></label>
    {#if error}<p role="alert">{error}</p>{/if}
  </form>

  {#await replays}
    <p>Loading...</p>
  {:then list}
    <table class="panel">
      <thead>
        <tr>
          <th>Time</th>
          <th>Length</th>
          <th>Result</th>
        </tr>
      </thead>
      <tbody>
        {#each list as { file, turns, ranking, saved } (file)}
          <tr>
            <td>
              <a href={`/replays/${file}`} onclick={follow}>{new Date(saved).toLocaleString()}</a>
            </td>
            <td>{turnLabel(turns)}</td>
            <td>
              <b>{ranking[0]}</b>{ranking
                .slice(1)
                .map((name) => `, ${name}`)
                .join("")}
            </td>
          </tr>
        {:else}
          <tr>
            <td colspan="3">Finished games appear here.</td>
          </tr>
        {/each}
      </tbody>
    </table>
  {:catch reason}
    <p role="alert">{String(reason)}</p>
  {/await}
  <button class="small" onclick={() => navigate("/")}>Back</button>
</main>

<style>
  input {
    padding: 5px;
    font-size: 14px;
  }

  input:not([type="file"]) {
    width: 230px;
  }

  :is(td, th) {
    padding: 5px 15px;
    text-align: left;
  }
</style>
