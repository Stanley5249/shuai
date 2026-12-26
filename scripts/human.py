"""Starts Human.exe against the server in GENERALS_IO_ENDPOINT, without changing its checkout.

Its local endpoint is fixed to port 8080, which allows one duel at a time.
"""

import os
import runpy
import sys

sys.path.insert(0, os.getcwd())

from base.client import generals  # noqa: E402

fixed_endpoint = generals.get_server_endpoint


def get_server_endpoint(server: str, transport: str = "websocket") -> str:
    origin = os.environ["GENERALS_IO_ENDPOINT"].removeprefix("http://")
    return fixed_endpoint(server, transport).replace("localhost:8080", origin)


if __name__ == "__main__":
    generals.get_server_endpoint = get_server_endpoint
    sys.argv[0] = "BotHost.py"
    runpy.run_path("BotHost.py", run_name="__main__")
