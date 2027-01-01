"""How a car talks to the server (docs/interfaces.md, section 5).

Every implementation raises ``ConnectionError`` when the server cannot be reached; that is the only
error a car has to handle.
"""

from typing import Protocol


class Transport(Protocol):
    def heartbeat(self, msg: dict) -> dict: ...

    def upload(self, data: bytes) -> dict: ...

    def download(self, path: str) -> bytes: ...

    def alert(self, msg: dict) -> None: ...
