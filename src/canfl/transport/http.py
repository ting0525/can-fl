"""Talk to the server over HTTP, with the standard library only."""

import http.client
import json
import urllib.error
import urllib.request


class HttpTransport:
    def __init__(self, url: str, timeout: float = 30.0, upload_timeout: float = 900.0):
        """An upload may take as long as a slow line needs: giving up earlier only sends the same
        file again. A server that is gone is noticed by the heartbeats."""
        self.url = url.rstrip("/")
        self.timeout, self.upload_timeout = timeout, upload_timeout

    def _call(self, path, data=None, kind="application/json", timeout=None):
        headers = {"Content-Type": kind} if data is not None else {}
        request = urllib.request.Request(self.url + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as answer:
                return answer.read()
        except (OSError, http.client.HTTPException) as error:  # refused, timeout, 4xx, 5xx, cut off
            raise ConnectionError(f"{path}: {error}") from error

    def heartbeat(self, msg):
        return json.loads(self._call("/heartbeat", json.dumps(msg).encode()))

    def upload(self, data):
        kind = "application/octet-stream"
        return json.loads(self._call("/updates", data, kind, self.upload_timeout))

    def download(self, path):
        return self._call(path)

    def alert(self, msg):
        self._call("/alerts", json.dumps(msg).encode())
