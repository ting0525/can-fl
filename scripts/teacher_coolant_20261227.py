"""2.2-25：冷卻液，打分時保留 ID、每個 ID 各自標準化、5 輪老師（事前登記
docs/steps/2.2-25-teacher-coolant-scoring.md）。只用開發集、校準集和人工攻擊，不碰測試集。

在主機二執行（每個老師、每種遮法一個工作）：
  PYTHONPATH=src HF_HUB_OFFLINE=1 ~/can-fl/.venv/bin/python scripts/teacher_coolant_20261227.py \
      --name scr-data-ep3-s0-20261127 --mode msg --out ~/data/can-fl/teacher-road/coolant-20261227

--mode msg：跟定案老師一樣，整條報文一起遮（mlm.score_grouped）。
--mode bytes：只遮位元組，ID 和間隔留著（mlm.score_grouped_bytes）。

每組存每條報文的分數（NaN：沒算到）、CAN ID、是不是填充報文、標籤；人工攻擊另存被改的報文位置
和基底窗口。窗口分數、標準化、門檻都在筆電用 teacher_coolant_20261227_eval.py 算。
"""

import argparse
import hashlib
import json
import socket
import time
from pathlib import Path

import numpy as np
import torch

from canfl.teacher import dataset, mlm, run, screen, synthetic, text
from canfl.teacher.text import WINDOW, Frames

COOL_ID, COOL_BYTE, COOL_INS_SEED = 0x4E7, 5, 2318  # 跟 2.3-13 一樣
STUDY_2313 = (
    Path.home() / "data/can-fl/student-road/runs/student-synthetic-coolant-20261218/summary.json"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_sets(segs, wins, ok):
    """回傳 {組名: (窗口索引, Frames, 間隔, 被改的位置, 基底位置)}；dev、cal 沒有後兩項。"""
    val, _ = run.eval_sets(wins, ok=ok)
    out = {}

    def frames_gaps(idx):
        rows = [(int(w["seg"]), int(w["start"])) for w in wins[idx]]
        fr = [dataset.window_frames(segs, g, s, WINDOW) for g, s in rows]
        gp = [segs[g].gaps[s : s + WINDOW] for g, s in rows]
        return fr, gp

    dev = np.concatenate([val, run.val_attacks(wins)])  # 1,000 正常＋760 攻擊（2.2-14 的開發集）
    out["dev"] = (dev, *frames_gaps(dev), None, None)
    m = (wins["part"] == "val") & (wins["label"] == 0)
    if ok is not None:
        m &= ok
    cal = np.setdiff1d(np.nonzero(m)[0], val)  # 校準集 8,334 窗（2.2-17 起的門檻用）
    out["cal"] = (cal, *frames_gaps(cal), None, None)

    pool = (wins["part"] == "public") & (wins["label"] == 0)
    if ok is not None:
        pool &= ok
    pub, _ = frames_gaps(np.nonzero(pool)[0])
    stats = synthetic.public_stats(pub)
    base, gaps = frames_gaps(val)
    for k in ("low", "high"):  # 2.2-19
        rows = synthetic.plan(base, stats, k, seed=run.SYN_SEED[k])
        out[f"syn{k}"] = (
            val[[r[0] for r in rows]],
            [synthetic.tamper(base[w], p, b) for w, p, b in rows],
            [gaps[w] for w, _, _ in rows],
            [[p] for _, p, _ in rows],
            [w for w, _, _ in rows],
        )
    rows = synthetic.plan_insert(base, stats, seed=run.SYN_SEED["ins"])  # 2.2-20
    ins = [synthetic.insert(base[w], gaps[w], s, at) for w, s, at in rows]
    out["synins"] = (
        val[[r[0] for r in rows]],
        [x[0] for x in ins],
        [x[1] for x in ins],
        [[at] for _, _, at in rows],
        [w for w, _, _ in rows],
    )
    masq, cins = [], []  # 2.3-13 的仿冷卻液偽裝、注入（同樣的做法和種子）
    rng = np.random.default_rng(COOL_INS_SEED)
    for w, f in enumerate(base):
        pos = np.flatnonzero(f.can_id == COOL_ID)
        if not len(pos):
            continue
        d = f.data.copy()
        d[pos, COOL_BYTE] = synthetic.FF
        masq.append((w, Frames(f.ts, f.can_id, f.dlc, d, f.injected), gaps[w], pos.tolist()))
        src = int(pos[0])
        if src == len(f) - 1:
            continue
        at = int(rng.integers(src + 1, len(f)))
        f2, g2 = synthetic.insert(f, gaps[w], src, at)
        f2.data[at, COOL_BYTE] = synthetic.FF
        cins.append((w, f2, g2, [at]))
    for key, rows in (("coolmasq", masq), ("coolins", cins)):
        out[key] = (
            val[[r[0] for r in rows]],
            [r[1] for r in rows],
            [r[2] for r in rows],
            [r[3] for r in rows],
            [r[0] for r in rows],
        )
    return out, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--mode", required=True, choices=("msg", "bytes"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", type=int, default=0, help="試跑：每組只打前幾個窗口")
    a = p.parse_args()
    dest = a.out / a.name / f"scores-{a.mode}.npz"
    if dest.exists():
        raise FileExistsError(dest)
    torch.cuda.set_per_process_memory_fraction(run.GPU_FRACTION)
    t_start = time.time()
    root = run.RUNS / a.name
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    window, decimals, kind = cfg["window"], cfg["decimals"], cfg["kind"]
    nseg, fields, split = cfg.get("segments") or 1, cfg.get("fields", "ibg"), cfg.get("split", "v1")
    if (window, kind, fields, split) != (WINDOW, "modernbert", "ibg", "v2"):
        raise SystemExit(f"設定跟定案老師不同：{(window, kind, fields, split)}")
    run.log(f"canfl from {Path(mlm.__file__).resolve()}")
    segs, _, wins = run.load(window, split)
    ok = run.normal_ok(segs, wins, split)
    sets, stats = build_sets(segs, wins, ok)
    meta = {
        "name": a.name,
        "mode": a.mode,
        "commit": run.commit(),
        "sha256": {
            "script": sha256(Path(__file__)),
            "mlm.py": sha256(Path(mlm.__file__)),
            "weights": sha256(root / "best" / "model.safetensors"),
        },
        "sets": {k: len(v[0]) for k, v in sets.items()},
        "cool_rate_per_s": stats.rate.get(COOL_ID),
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0),
    }
    run.log(f"{a.name} {a.mode}: sets {meta['sets']}")
    if STUDY_2313.exists():  # 核對人工冷卻液的窗數跟 2.3-13 一樣
        ref = json.loads(STUDY_2313.read_text(encoding="utf-8"))["sets"]
        meta["check_2313_sets"] = {k: [ref[k], meta["sets"][k]] for k in ("coolmasq", "coolins")}
        if any(x != y for x, y in meta["check_2313_sets"].values()):
            raise SystemExit(f"人工冷卻液窗數跟 2.3-13 不同：{meta['check_2313_sets']}")
    t = mlm.Teacher(kind, path=str(root / "best"))
    bs = 2 if nseg == 1 else 8
    out, secs = {}, {}
    for key, (idx, fr, gp, pos, base) in sets.items():
        if a.smoke:
            idx, fr, gp = idx[: a.smoke], fr[: a.smoke], gp[: a.smoke]
            pos = None if pos is None else pos[: a.smoke]
            base = None if base is None else base[: a.smoke]
        t0 = time.time()
        lines = [text.lines(f, g, decimals, fields=fields) for f, g in zip(fr, gp, strict=True)]
        if a.mode == "msg":
            seqs = mlm.encode(t.tok, lines, kind, nseg)
            nll = mlm.score_grouped(t, seqs, len(idx), window, seqs_per_batch=bs)
        else:
            seqs = mlm.encode(t.tok, lines, kind, nseg, fields=fields)
            nll = mlm.score_grouped_bytes(t, seqs, len(idx), window, seqs_per_batch=bs)
        out[f"{key}_idx"] = idx
        out[f"{key}_nll"] = nll.astype(np.float32)
        out[f"{key}_canid"] = np.stack([f.can_id for f in fr]).astype(np.int32)
        out[f"{key}_fff"] = np.stack([screen.is_filler(f.can_id, f.data) for f in fr])
        out[f"{key}_label"] = wins["label"][idx]
        if pos is not None:
            width = max(len(x) for x in pos)
            out[f"{key}_pos"] = np.array([x + [-1] * (width - len(x)) for x in pos], np.int16)
            out[f"{key}_base"] = np.asarray(base, np.int32)
        secs[key] = time.time() - t0
        run.log(f"{a.name} {a.mode} {key}: {len(idx)} windows, {secs[key] / 60:.1f} min")
    if a.mode == "msg":  # 核對：開發集的分數要跟以前存的一樣（2.2-14／2.2-17 的 msgscores-dev）
        old = root / "msgscores-dev.npz"
        if old.exists():
            z = np.load(old)
            if np.array_equal(z["dev_idx"], out["dev_idx"]):
                d = np.nanmax(np.abs(z["dev_nll"].astype(np.float64) - out["dev_nll"]))
                meta["check_dev_vs_msgscores_dev_maxdiff"] = float(d)
            else:
                meta["check_dev_vs_msgscores_dev_maxdiff"] = "idx differ"
    meta["seconds"] = {**secs, "total": time.time() - t_start}
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **out)
    run.write_json(dest.with_suffix(".json"), meta)
    run.log(f"done {dest}")


if __name__ == "__main__":
    main()
