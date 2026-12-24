const KEY = "username";

/** The name that new games use, kept between visits. */
export const username = {
  get value() {
    return value;
  },
  set value(next: string) {
    value = next;
    localStorage.setItem(KEY, next);
  },
};

let value = $state(localStorage.getItem(KEY) ?? "");
