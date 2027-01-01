"""Call a coordinator in the same process. For tests, and to compare with the simulation."""

from canfl.fl.server import find_file


class MemoryTransport:
    def __init__(self, coordinator, packs=None):
        self.coordinator, self.packs = coordinator, packs or {}

    def heartbeat(self, msg):
        return self.coordinator.heartbeat(msg)

    def upload(self, data):
        return self.coordinator.upload(data)

    def download(self, path):
        file = find_file(self.coordinator, self.packs, path)
        if file is None:
            raise ConnectionError(f"{path}: not found")
        return file.read_bytes()

    def alert(self, msg):
        self.coordinator.alert(msg)
