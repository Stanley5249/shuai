export type Route =
  | { name: "home"; showsReplays: boolean }
  | { name: "game"; room: string; isSpectator: boolean }
  | { name: "replay"; id: string };

function safeDecode(segment: string): string {
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}

export function readRoute(address: Pick<URL, "pathname" | "searchParams">): Route {
  const [page, id] = address.pathname.split("/").slice(1).map(safeDecode);
  if (page === "games" && id) {
    return { name: "game", room: id, isSpectator: address.searchParams.has("watch") };
  }
  if (page === "replays" && id) return { name: "replay", id };
  return { name: "home", showsReplays: page === "replays" };
}
