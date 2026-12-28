export type Route =
  | { name: "home"; showsReplays: boolean }
  | { name: "game"; room: string; isSpectator: boolean }
  | { name: "replay"; id: string };

export function readRoute(address: Pick<URL, "pathname" | "searchParams">): Route {
  const [page, id] = address.pathname.split("/").slice(1).map(decodeURIComponent);
  if (page === "games" && id) {
    return { name: "game", room: id, isSpectator: address.searchParams.has("watch") };
  }
  if (page === "replays" && id) return { name: "replay", id };
  return { name: "home", showsReplays: page === "replays" };
}

const here = () => readRoute(new URL(location.href));

class Router {
  route = $state.raw(here());

  constructor() {
    addEventListener("popstate", () => (this.route = here()));
    // Links work as in any page, but do not load it again.
    addEventListener("click", (event: MouseEvent) => {
      const link = event.target instanceof Element ? event.target.closest("a") : null;
      const isPlain = event.button === 0 && !event.ctrlKey && !event.metaKey && !event.shiftKey;
      if (!link || !isPlain || link.origin !== location.origin) return;
      event.preventDefault();
      this.go(link.href);
    });
  }

  go(address: string) {
    history.pushState(null, "", address);
    this.route = here();
  }
}

export const router = new Router();
