/** Reads and keeps a text of this browser. */
function stored(key: string, fallback: () => string): string {
  const text = localStorage.getItem(key) ?? fallback();
  localStorage.setItem(key, text);
  return text;
}

/** What the browser remembers between visits. */
class Settings {
  /** Names this browser to the local server, which has no accounts. */
  readonly userId = stored("userId", () =>
    Array.from(crypto.getRandomValues(new Uint32Array(4)), (part) => part.toString(16)).join(""),
  );
  #username = $state(stored("username", () => ""));
  #showsThoughts = $state(stored("showsThoughts", () => "false") === "true");

  get username() {
    return this.#username;
  }
  set username(name: string) {
    this.#username = name;
    localStorage.setItem("username", name.trim());
  }

  get showsThoughts() {
    return this.#showsThoughts;
  }
  set showsThoughts(shows: boolean) {
    this.#showsThoughts = shows;
    localStorage.setItem("showsThoughts", String(shows));
  }
}

export const settings = new Settings();
