import { readRoute } from "./route.ts";
export { readRoute } from "./route.ts";
export type { Route } from "./route.ts";

const here = () => readRoute(new URL(location.href));

class Router {
  route = $state.raw(here());
  /** The room of PLAY: the last one, such as the room that `shuai play` opened. */
  room = "shuai";

  constructor() {
    this.#enter();
    addEventListener("popstate", () => this.#enter());
    // Links work as in any page, but do not load it again.
    addEventListener("click", (event: MouseEvent) => {
      const link = event.target instanceof Element ? event.target.closest("a") : null;
      const isPlain = event.button === 0 && !event.ctrlKey && !event.metaKey && !event.shiftKey;
      if (
        !link ||
        link.target === "_blank" ||
        event.defaultPrevented ||
        !isPlain ||
        link.origin !== location.origin
      )
        return;
      event.preventDefault();
      this.go(link.href);
    });
  }

  go(address: string) {
    history.pushState(null, "", address);
    this.#enter();
  }

  #enter() {
    this.route = here();
    if (this.route.name === "game") this.room = this.route.room;
  }
}

export const router = new Router();
