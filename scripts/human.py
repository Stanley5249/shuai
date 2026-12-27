#!/usr/bin/env python3
"""Plays Human.exe in a duel, as in `cargo shuai duel V4800 program:scripts/human.py`.

`HUMAN_DIR` is a clean checkout of a revision below, and `HUMAN_PYTHON` the Python that has its
dependencies. The checkout stays as it is. Its clients only know fixed servers, so every
connection goes to the local one of the duel instead.
"""

import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import ModuleType
from typing import Any
from urllib.parse import urlsplit, urlunsplit

REVISIONS = {
    "8e41f136b5ee1b089c89bc3d1cf3f69458009b32": ["-server", "local"],
    "9c4f8d2": [],
    "d2ea1cc": [],
}


def check_checkout() -> list[str]:
    """Returns the options that only this revision of Human.exe takes."""
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
    subprocess.check_call(["git", "diff", "--quiet", "HEAD", "--"])
    for revision, options in REVISIONS.items():
        if head.startswith(revision):
            return options
    raise SystemExit(f"nobody checked revision {head.strip()} of Human.exe")


def connect_locally(server: str) -> None:
    """Sends every connection of the client to `server`."""
    import requests
    import websocket

    connect = websocket.create_connection
    request = requests.Session.request

    def local(url: str, scheme: str) -> str:
        return urlunsplit(urlsplit(url)._replace(scheme=scheme, netloc=server))

    def create_connection(url: str, *args: Any, **options: Any) -> Any:
        options.pop("sslopt", None)
        return connect(local(url, "ws"), *args, **options)

    def send(self: Any, method: str, url: str, *args: Any, **options: Any) -> Any:
        return request(self, method, local(url, "http"), *args, **options)

    websocket.create_connection = create_connection
    requests.Session.request = send


def offer_infinity() -> None:
    """Some revisions import a constant from the tests of CPython, which few builds include."""
    tests, floats = ModuleType("test"), ModuleType("test.test_float")
    floats.INF = float("inf")  # type: ignore[attr-defined]
    sys.modules.update({"test": tests, "test.test_float": floats})


def main() -> None:
    script = Path(__file__).resolve()
    server = urlsplit(os.environ["GENERALS_IO_ENDPOINT"])
    if server.hostname != "127.0.0.1":
        raise SystemExit("Human.exe only plays on this computer")
    os.chdir(os.environ["HUMAN_DIR"])
    python = os.environ.get("HUMAN_PYTHON", sys.executable)
    if python != sys.executable:
        os.execv(python, [python, str(script)])
    options = check_checkout()
    sys.path[0] = str(Path.cwd())
    offer_infinity()
    connect_locally(server.netloc)
    player = ["-name", "Human", "-userID", os.environ["GENERALS_IO_USER_ID"]]
    room = ["-g", "custom", "-roomID", os.environ["GENERALS_IO_ROOM"]]
    sys.argv = ["BotHost.py", *player, *room, "--no-ui", "--no-log", *options]
    runpy.run_path("BotHost.py", run_name="__main__")


if __name__ == "__main__":
    main()
