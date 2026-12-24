<script lang="ts">
  import { bots } from "../lab.svelte.ts";
  import { colorOf } from "../names.ts";
  import { botOf, HUMAN, MAX_PLAYERS, newPlayer, readPlayers } from "../start.ts";
  import Segments from "./Segments.svelte";

  type Props = {
    currentMap: string | undefined;
    error: string | undefined;
    onopen: (file: File) => void;
  };
  let { currentMap, error, onopen }: Props = $props();

  const SOURCES = ["Random map", "Map text", "Replay"] as const;
  const COUNTS = Array.from({ length: MAX_PLAYERS - 1 }, (_, index) => index + 2);

  const address = new URLSearchParams(location.search);
  const given = readPlayers(address);
  let source = $state<(typeof SOURCES)[number]>(
    address.get("map") ? "Map text" : address.get("replay") ? "Replay" : "Random map",
  );
  /** Every player there can be, so that changing the count forgets no choice. */
  let players = $state(
    Array.from({ length: MAX_PLAYERS }, (_, index) => given[index] ?? newPlayer(index, "fighter")),
  );
  let chosenCount = $state(given.length);
  let map = $state(address.get("map") ?? "");
  /** A map in text form names its generals by letter, so it tells how many play. */
  const count = $derived(
    source === "Map text" ? new Set(map.match(/\b[A-P]\b/g)).size : chosenCount,
  );

  type Saved = { id: string; saved: number };
  const replays = fetch("/replays").then((response) => response.json() as Promise<Saved[]>);

  let dialog: HTMLDialogElement;

  export function show() {
    if (dialog.open) return;
    dialog.showModal();
    // Otherwise the first button takes the focus and looks chosen.
    dialog.focus();
  }

  export function close() {
    dialog.close();
  }
</script>

<dialog bind:this={dialog} tabindex="-1" aria-label="New game">
  <Segments
    label="Start from"
    options={SOURCES}
    selected={source}
    onselect={(option) => (source = option)}
  />
  {#if error}<p class="error" role="alert">{error}</p>{/if}

  <!-- The address of the page is the game, so this form is a link to another one. -->
  <form id="game">
    {#if source === "Replay"}
      <section>
        <h3>Replay ID</h3>
        <input class="field" name="replay" required aria-label="Replay ID" />
        <p>Of the local server or of generals.io</p>
      </section>
      <section>
        <h3>Replay file</h3>
        <input
          type="file"
          accept=".gior"
          aria-label="Replay file"
          onchange={({ currentTarget }) => {
            const file = currentTarget.files?.[0];
            if (file) onopen(file);
          }}
        />
      </section>
      <section>
        <h3>Games of the local server</h3>
        {#await replays then list}
          {#each list as { id, saved } (id)}
            <p><a href={`?replay=${id}`}>{id}</a> {new Date(saved).toLocaleString()}</p>
          {:else}
            <p>Games that a bot plays over Socket.IO appear here.</p>
          {/each}
        {:catch}
          <p>Run <code>just serve</code> to list them.</p>
        {/await}
      </section>
    {:else}
      {#if source === "Random map"}
        <section>
          <h3>Seed</h3>
          <input
            class="field"
            name="seed"
            type="number"
            min="0"
            placeholder="Random"
            aria-label="Seed"
          />
        </section>
        <section>
          <h3>Number of players</h3>
          <Segments
            label="Number of players"
            options={COUNTS}
            selected={count}
            onselect={(option) => (chosenCount = option)}
          />
        </section>
      {:else}
        <section>
          <h3>Map</h3>
          <textarea
            class="field"
            name="map"
            rows="10"
            wrap="off"
            required
            spellcheck="false"
            aria-label="Map"
            aria-describedby="words"
            bind:value={map}
          ></textarea>
          <p id="words">
            <code>.</code> empty, <code>#</code> mountain, <code>40</code> city,
            <code>n40</code> neutral army, <code>A</code> to <code>P</code> generals
          </p>
          {#if currentMap}
            <button type="button" onclick={() => (map = currentMap)}>Use the current map</button>
          {/if}
        </section>
      {/if}
      <section>
        <h3>Players</h3>
        <div class="players">
          {#each players.slice(0, count) as player, index (player.name)}
            <div class="player">
              <h3 style:border-color={colorOf(index)}>{player.name}</h3>
              <select
                class="field"
                name="player"
                aria-label={`Who plays ${player.name}`}
                bind:value={() => player.bot ?? HUMAN, (choice) => (player.bot = botOf(choice))}
              >
                <option>{HUMAN}</option>
                {#await bots then names}
                  {#each names as name (name)}<option>{name}</option>{/each}
                {/await}
              </select>
              <select
                class="field"
                name="team"
                aria-label={`Team of ${player.name}`}
                bind:value={player.team}
              >
                {#each { length: MAX_PLAYERS }, team}
                  <option value={team + 1}>Team {team + 1}</option>
                {/each}
              </select>
            </div>
          {/each}
        </div>
      </section>
    {/if}
  </form>

  <footer>
    {#if currentMap}<button type="button" onclick={close}>Cancel</button>{/if}
    <button form="game" class="inverted">{source === "Replay" ? "Open" : "Start"}</button>
  </footer>
</dialog>

<style>
  dialog {
    box-sizing: border-box;
    flex-direction: column;
    gap: 10px;
    align-items: center;
    width: min(660px, 100vw);
    max-width: none;
    max-height: 100vh;
    padding: 20px;
    color: white;
    background: var(--ground);
    border: 0;
    outline: 0;
  }

  dialog[open] {
    display: flex;
  }

  dialog::backdrop {
    background: rgb(0 0 0 / 60%);
  }

  .error {
    align-self: stretch;
    padding: 5px;
    text-align: center;
    background: #5c1a1a;
  }

  form {
    display: grid;
    gap: 20px;
    align-self: stretch;
    padding: 10px;
    overflow-y: auto;
    background: var(--panel);
  }

  section {
    display: grid;
    gap: 5px;
    justify-items: start;
  }

  textarea {
    width: 100%;
    font-family: monospace;
  }

  .players {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(100px, 1fr));
    gap: 5px;
    width: 100%;
  }

  .player {
    display: grid;
    gap: 5px;
    padding: 5px 10px 10px;
    background: var(--ground);
  }

  .player h3 {
    padding: 2px;
    text-align: center;
    border-bottom: 3px solid;
  }

  footer {
    display: flex;
    gap: 10px;
  }
</style>
