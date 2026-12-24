<script lang="ts">
  import Chat from "../components/Chat.svelte";
  import { COLORS } from "../names.ts";
  import { SPECTATOR_TEAM } from "../protocol.ts";
  import type { QueueUpdate } from "../protocol.ts";
  import { navigate } from "../router.svelte.ts";
  import type { Session } from "../session.svelte.ts";

  type Props = { session: Session; lobby: QueueUpdate };
  let { session, lobby }: Props = $props();

  const SPEEDS = [0.5, 1, 2, 4, 8];
  const room = $derived(session.room ?? "");
  const teams = $derived(
    [...Map.groupBy(lobby.teams.keys(), (member) => lobby.teams[member] ?? 0)].toSorted(
      ([a], [b]) => a - b,
    ),
  );
  const team = $derived(lobby.teams[lobby.lobbyIndex]);
  const isOwner = $derived(lobby.owner === lobby.lobbyIndex);
  const speed = $derived(lobby.options.game_speed ?? 1);
  const bots = fetch("/api/bots").then((response) => response.json() as Promise<string[]>);
</script>

<main class="page">
  <h1>Custom Game</h1>
  <p>Open <a href={location.href}>{location.href}</a> in another tab to play against yourself.</p>

  <section class="panel">
    {#each teams as [number, members] (number)}
      <div class="team">
        <h3>{number === SPECTATOR_TEAM ? "Spectators" : `Team ${number}`}</h3>
        {#each members as member (member)}
          <p>
            <span style:background={COLORS[lobby.playerColors[member] ?? -1]}></span>
            {lobby.usernames[member]}
            {#if lobby.numForce.includes(member)}(ready){/if}
          </p>
        {/each}
      </div>
    {/each}
  </section>

  <section class="panel">
    <h3>Bots</h3>
    {#await bots then names}
      {#each names as name (name)}
        <button class="tiny" onclick={() => session.emit("shuai_add_bot", room, name)}>
          Add {name}
        </button>
      {/each}
    {/await}
    <button class="tiny" onclick={() => session.emit("shuai_remove_bot", room)}>Remove last</button>

    <h3>Your team</h3>
    {#each { length: Math.max(lobby.numPlayers, 2) }, index}
      <button
        class={["tiny", { inverted: team === index + 1 }]}
        onclick={() => session.emit("set_custom_team", room, index + 1)}
      >
        {index + 1}
      </button>
    {/each}
    <button
      class={["tiny", { inverted: team === SPECTATOR_TEAM }]}
      onclick={() => session.emit("set_custom_team", room, SPECTATOR_TEAM)}
    >
      Spectate
    </button>

    <h3>Game speed</h3>
    {#each SPEEDS as option (option)}
      <button
        class={["tiny", { inverted: speed === option }]}
        disabled={!isOwner}
        onclick={() => session.emit("set_custom_options", room, { game_speed: option })}
      >
        {option}x
      </button>
    {/each}
  </section>

  <div>
    <button
      class={{ inverted: lobby.isForcing }}
      onclick={() => session.emit("set_force_start", room, !lobby.isForcing)}
    >
      Force Start
    </button>
    <button onclick={() => navigate("/")}>Cancel</button>
  </div>
</main>
<Chat messages={session.messages} onsend={(text) => session.emit("chat_message", room, text)} />

<style>
  section {
    min-width: 500px;
  }

  h3 {
    margin: 8px 0 3px;
    font-size: 18px;
  }

  .team {
    display: inline-block;
    margin: 5px;
    padding: 0 10px 10px;
    vertical-align: top;
    background: #222;
  }

  .team h3 {
    border-bottom: 1px solid white;
  }

  span {
    display: inline-block;
    width: 12px;
    height: 12px;
  }
</style>
