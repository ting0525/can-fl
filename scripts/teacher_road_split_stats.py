"""2.2-13（D42）：v2 切分跟 v1 的統計。只讀 ROAD 原始資料和 frames 快取，不訓練（筆電約 1 分鐘）。

用法（Git Bash，repo 根目錄）：
  uvx --python 3.12 --with numpy python -I scripts/teacher_road_split_stats.py <frames 快取資料夾> \
      results/teacher-road-v2/split-stats.json

eval_sets、val_attacks 抄自 run.py（run.py 要 torch，筆電不能匯入）。
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from canfl.teacher import road  # noqa: E402

RAW = Path.home() / "data" / "can-fl" / "raw" / "road"
CACHE = Path(sys.argv[1])
DEST = Path(sys.argv[2])
segs = road.load_segments(RAW, cache=CACHE)
PARTS = ("public", "val", "local", "test")


def eval_sets(wins, seed=7, n_val=1000, n_norm=1000, n_att=250, ok=None):  # 抄自 run.py
    rng = np.random.default_rng(seed)

    def pick(mask, n):
        idx = np.nonzero(mask)[0]
        return np.sort(rng.choice(idx, size=min(n, len(idx)), replace=False))

    norm = (wins["label"] == 0) if ok is None else (wins["label"] == 0) & ok
    val = pick((wins["part"] == "val") & norm, n_val)
    test = [pick((wins["part"] == "test") & norm, n_norm)]
    for lab in road.ATTACKS:
        test.append(pick((wins["part"] == "test") & (wins["label"] == lab), n_att))
    return val, np.concatenate(test)


def val_attacks(wins, seed=8, n_att=80):
    rng = np.random.default_rng(seed)
    out = []
    for lab in road.ATTACKS:
        idx = np.nonzero((wins["part"] == "val") & (wins["label"] == lab))[0]
        out.append(np.sort(rng.choice(idx, size=min(n_att, len(idx)), replace=False)))
    return np.concatenate(out)


OUT = {}
for scheme in ("v1", "v2"):
    blocks = road.make_blocks(segs, seed=0, scheme=scheme)
    wins = road.make_windows(segs, blocks, 128)
    kind = np.array([segs[int(s)].kind for s in wins["seg"]])
    isn = kind == "normal"
    dyno = np.array([getattr(segs[int(s)], "dyno", True) for s in wins["seg"]])
    tbl = {}
    for lab, name in [(0, "normal"), *road.ATTACKS.items()]:
        m = wins["label"] == lab
        tbl[name] = {p: int((wins["part"][m] == p).sum()) for p in PARTS}
    cov = {p: 0 for p in PARTS}
    files_in = {p: set() for p in PARTS}
    nseg = 0
    for si, s in enumerate(segs):
        if s.kind != "normal":
            continue
        w = wins[wins["seg"] == si]
        if not len(w):
            continue
        nseg += 1
        for p in PARTS:
            if (w["part"] == p).any():
                cov[p] += 1
                files_in[p].add(s.name.split("#")[0])
    diff = tot = 0
    for si in np.unique(wins["seg"]):
        p = wins["part"][wins["seg"] == si][np.argsort(wins["start"][wins["seg"] == si])]
        tot += len(p) - 1
        diff += int((p[1:] != p[:-1]).sum())
    val, test = eval_sets(
        wins, ok=isn if scheme == "v2" else None
    )  # v2：正常窗口只取正常錄製（run.normal_ok）
    va = val_attacks(wins)
    pool_amb = int(((wins["part"] == "public") & (wins["label"] == 0) & isn).sum())
    pool_dyno = int(((wins["part"] == "public") & (wins["label"] == 0) & isn & dyno).sum())
    test_comp = Counter(int(x) for x in wins["label"][test])
    att_files = {}
    if scheme == "v2":
        att_files = road.attack_file_parts(segs, 0)
    local_attack = int(((wins["part"] == "local") & (wins["label"] != 0)).sum())
    msgs_blocks = sum(
        b["end"] - b["start"] for b in blocks if not segs[b["seg"]].kind.startswith("masq")
    )
    nonmasq_w = int((~np.char.startswith(kind.astype(str), "masq")).sum())
    OUT[scheme] = {
        "blocks": len(blocks),
        "windows": int(len(wins)),
        "table": tbl,
        "normal_share": {
            p: round(float((wins["part"][isn & (wins["label"] == 0)] == p).mean()), 4)
            for p in PARTS
        },
        "normal_windows": {p: int((wins["part"][(wins["label"] == 0)] == p).sum()) for p in PARTS},
        "amb_normal_windows": {p: int((wins["part"][isn] == p).sum()) for p in PARTS},
        "coverage": {"segs_total": nseg, **cov},
        "files_in": {p: sorted(v) for p, v in files_in.items()},
        "cross": [diff, tot, round(100 * diff / tot, 4)],
        "unused_msgs": msgs_blocks - nonmasq_w * 128,
        "train_pool_ambient": pool_amb,
        "train_pool_dyno": pool_dyno,
        "val_n": int(len(val)),
        "val_amb": int(isn[val].sum()),
        "val_att": {
            road.ATTACKS[k]: int(v) for k, v in Counter(int(x) for x in wins["label"][va]).items()
        },
        "test_n": int(len(test)),
        "test_comp": {
            ("normal" if k == 0 else road.ATTACKS[k]): v for k, v in sorted(test_comp.items())
        },
        "test_normal_from": {
            "dyno": int((isn & dyno)[test][wins["label"][test] == 0].sum()),
            "road": int((isn & ~dyno)[test][wins["label"][test] == 0].sum()),
            "attack_files": int((~isn)[test][wins["label"][test] == 0].sum()),
        },
        "attack_files": att_files,
        "local_attack_windows": local_attack,
    }
    print(
        scheme,
        OUT[scheme]["windows"],
        OUT[scheme]["coverage"],
        OUT[scheme]["cross"],
        "test",
        OUT[scheme]["test_n"],
        OUT[scheme]["test_comp"],
        "valatt",
        OUT[scheme]["val_att"],
        "pool",
        pool_amb,
        pool_dyno,
        "localatt",
        local_attack,
    )
assert OUT["v1"]["windows"] == 214065
DEST.parent.mkdir(parents=True, exist_ok=True)
DEST.write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(OUT["v2"]["attack_files"], indent=0))
print(json.dumps(OUT["v2"]["table"], ensure_ascii=False))
