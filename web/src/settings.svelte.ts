/** Reads and keeps a text of this browser, tolerating unavailable storage. */
function stored(key: string, fallback: () => string): string {
  try {
    const text = localStorage.getItem(key) ?? fallback();
    localStorage.setItem(key, text);
    return text;
  } catch {
    return fallback();
  }
}

function writeStorage(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Private browsing or quota errors should not break in-memory settings.
  }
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
    writeStorage("username", name.trim());
  }

  get showsThoughts() {
    return this.#showsThoughts;
  }
  set showsThoughts(shows: boolean) {
    this.#showsThoughts = shows;
    writeStorage("showsThoughts", String(shows));
  }
}

export const settings = new Settings();
