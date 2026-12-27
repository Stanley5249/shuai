"""Starts an older Human.exe against the server in GENERALS_IO_ENDPOINT, without changing it.

Older clients only know public servers. Every connection goes to the local one instead.
"""

import os
import runpy
import sys
from types import ModuleType
from typing import Any
from urllib.parse import urlsplit, urlunsplit

sys.path.insert(0, os.getcwd())

import requests
import websocket

LOCAL = urlsplit(os.environ["GENERALS_IO_ENDPOINT"])
if LOCAL.hostname != "127.0.0.1":
    raise SystemExit("an older Human.exe only plays on this machine")


def local(url: str, scheme: str) -> str:
    return urlunsplit(urlsplit(url)._replace(scheme=scheme, netloc=LOCAL.netloc))


connect = websocket.create_connection
request = requests.Session.request


def create_connection(url: str, *args: Any, **options: Any) -> Any:
    options.pop("sslopt", None)
    return connect(local(url, "ws"), *args, **options)


def send(self: requests.Session, method: str, url: str, *args: Any, **options: Any) -> Any:
    return request(self, method, local(url, "http"), *args, **options)


def offer_infinity() -> None:
    """Some revisions import a constant from the tests of CPython, which few builds include."""
    tests, floats = ModuleType("test"), ModuleType("test.test_float")
    floats.INF = float("inf")  # type: ignore[attr-defined]
    sys.modules.update({"test": tests, "test.test_float": floats})


if __name__ == "__main__":
    offer_infinity()
    websocket.create_connection = create_connection
    requests.Session.request = send
    sys.argv[0] = "BotHost.py"
    runpy.run_path("BotHost.py", run_name="__main__")
