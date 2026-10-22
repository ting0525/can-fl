"""實驗結果檔和進度輸出，S7b 起各步共用。"""

import json
import time
from pathlib import Path


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")


class Results:
    """結果檔：分區存，每次寫入就存檔，中斷後重跑會跳過做過的組合。設定不一樣時從頭來。"""

    def __init__(self, path: Path, config: dict):
        self.path = path
        self.data = {"config": config}
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("config") == config:
                self.data = old
                done = {k: len(v) for k, v in old.items() if k != "config"}
                log(f"接著上次的結果做：{done}")

    def has(self, section: str, key: str) -> bool:
        return key in self.data.get(section, {})

    def put(self, section: str, key: str, value) -> None:
        self.data.setdefault(section, {})[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.data, indent=1, ensure_ascii=False) + "\n"
        self.path.write_text(text, encoding="utf-8")


def headline(r: dict) -> str:
    """一組結果的一行摘要（進度輸出用）。"""
    if "held_out_detection" in r:
        return f"沒看過的攻擊抓到 {r['held_out_detection']}，誤報率 {r['false_positive_rate']}"
    if "five" in r:
        return f"五類 macro F1 {r['five']['macro_f1']}"
    if "binary" in r:
        return f"二分類 F1 {r['binary']['f1']}，誤報率 {r['binary']['false_positive_rate']}"
    return f"AUROC {r['auroc']}，F1 {r['f1']}，誤報率 {r['false_positive_rate']}"
