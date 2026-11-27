"""從 Zenodo 的 ROAD road.zip 只下載需要的成員（HTTP 分段讀取，不下載整個 557 MB）。

2.2-15 重跑 Moriano 2026 的方法要 ROAD 已解碼的訊號 CSV（road/signal_extractions/）；
2.2-9 只取了 road/ambient、road/attacks。zipfile 讀檔時只會用到中央目錄和要的成員，
這裡用一個帶緩衝的 HTTP Range 檔案物件給 zipfile 讀。

用法（筆電，Git Bash）：
  uvx --python 3.11 python -I scripts/road_fetch_signals.py list
  uvx --python 3.11 python -I scripts/road_fetch_signals.py get <輸出資料夾> <前綴> [<前綴> ...]
    下載名稱以任一字串開頭的成員（例如 road/signal_extractions/attacks/），保留 zip 裡的路徑；
    已存在且大小相同的跳過。
"""

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/records/10462796/files/road.zip?download=1"
CHUNK = 4 << 20  # 每次請求 4 MB


class HttpFile(io.RawIOBase):
    """只讀、可 seek 的 HTTP 檔案：每次 read 發一個 Range 請求。"""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
            self.url = r.url  # 跟著轉址

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        rng = f"bytes={self.pos}-{self.pos + n - 1}"
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={"Range": rng})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def open_zip() -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(HttpFile(URL), buffer_size=CHUNK))


def main():
    cmd = sys.argv[1]
    zf = open_zip()
    if cmd == "list":
        for i in zf.infolist():
            print(f"{i.file_size:>12} {i.compress_size:>12} {i.filename}")
        return
    out, keys = Path(sys.argv[2]), sys.argv[3:]
    for i in zf.infolist():
        if i.is_dir() or not i.filename.startswith(tuple(keys)):
            continue
        dst = out / i.filename
        if dst.exists() and dst.stat().st_size == i.file_size:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        with zf.open(i) as src, open(tmp, "wb") as f:  # zipfile 會核對 CRC
            while chunk := src.read(CHUNK):
                f.write(chunk)
        tmp.replace(dst)
        print(f"{i.file_size:>12} {i.filename}", flush=True)


if __name__ == "__main__":
    main()
