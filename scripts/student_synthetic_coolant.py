"""2.3-13：學生和老師在仿冷卻液人工攻擊上的表現（開發集；事前登記
docs/steps/2.3-13-student-synthetic-coolant.md）。

在主機二執行：PYTHONPATH=src .venv/bin/python scripts/student_synthetic_coolant.py --out <資料夾>
只讀開發集正常窗、校準集、公開組正常窗的統計，不碰測試集。
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from canfl.student import data, fm_pack, fm_train
from canfl.student.model import SCORE_GROUPS, WINDOW
from canfl.teacher import dataset, mlm, run, screen, synthetic, text
from canfl.teacher.text import Frames

COOL_ID, COOL_BYTE, COOL_INS_SEED = 0x4E7, 5, 2318
TEACHER_Q99 = 5.773038120269776  # 2.2-20 定案老師（種子 0）校準集 q99
RUNS = Path.home() / "data" / "can-fl" / "student-road" / "runs"
STUDY = RUNS / "student-fm-guided-20261129" / "C1b"
SHARED = RUNS / "road-student-followup-20261129" / "exp3" / "shared"
CALIBRATION = RUNS / "road-student-d25-20261129" / "shared" / "calibration.npz"
STUDENTS = [f"main-M-s{s}" for s in range(3)] + [f"S1-M-s{s}" for s in range(3)]


def build_sets(ctx):
    """開發集 1,000 個正常窗（基底）和 5 組人工攻擊。

    每組是一串 (基底位置, 改過的 Frames, 間隔, 被改的報文位置)。
    """
    segs, wins = ctx.segments, ctx.table
    val, _ = run.eval_sets(wins, ok=ctx.ambient)
    assert np.array_equal(val, ctx.dev[:1000]) and (wins["label"][val] == 0).all()
    pub = [
        dataset.window_frames(segs, int(w["seg"]), int(w["start"]), WINDOW)
        for w in wins[np.flatnonzero(ctx.public_normal)]
    ]
    stats = synthetic.public_stats(pub)
    base = [dataset.window_frames(segs, int(w["seg"]), int(w["start"]), WINDOW) for w in wins[val]]
    gaps = [segs[int(w["seg"])].gaps[int(w["start"]) : int(w["start"]) + WINDOW] for w in wins[val]]
    sets = {}
    for k in ("low", "high"):
        rows = []
        for w, pos, byte in synthetic.plan(base, stats, k, seed=run.SYN_SEED[k]):
            rows.append((w, synthetic.tamper(base[w], pos, byte), gaps[w], [pos]))
        sets[f"syn{k}"] = rows
    rows = []
    for w, src, at in synthetic.plan_insert(base, stats, seed=run.SYN_SEED["ins"]):
        f, g = synthetic.insert(base[w], gaps[w], src, at)
        rows.append((w, f, g, [at]))
    sets["synins"] = rows
    masq, ins = [], []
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
        ins.append((w, f2, g2, [at]))
    sets["coolmasq"], sets["coolins"] = masq, ins
    return base, gaps, sets, stats


def raw_of(frames, gaps):
    return {
        "can_id": np.stack([f.can_id for f in frames]),
        "dlc": np.stack([f.dlc for f in frames]),
        "data": np.stack([f.data for f in frames]),
        "gap_ms": np.stack([np.asarray(g, float) for g in gaps]),
    }


@torch.inference_mode()
def student_scores(model, x, device, batch=128):
    """每條報文的填空 NLL（8 組輪流遮，同 Student.top5_nll 取前 5 之前）、填空分數、分數頭。"""
    model.eval()
    msg, head = [], []
    positions = torch.arange(WINDOW, device=device)
    for start in range(0, len(x.ids), batch):
        part = x.take(slice(start, start + batch), device)
        s = torch.empty_like(part.timing[..., 0])
        for group in range(SCORE_GROUPS):
            mask = (positions % SCORE_GROUPS == group).expand_as(part.ids)
            s[mask] = model.masked_nll(part, mask)
        msg.append(s.float().cpu().numpy())
        if model.feat is not None:
            head.append(model.pack_outputs(part)[0].float().cpu().numpy())
    msg = np.concatenate(msg)
    out = {"msg": msg, "fill": np.sort(msg, axis=1)[:, ::-1][:, :5].mean(axis=1)}
    if head:
        out["head"] = np.concatenate(head)
    return out


def teacher_msg_nll(fm, frames, gaps, chunk=128):
    out = []
    cfg = fm.cfg
    for first in range(0, len(frames), chunk):
        lines = [
            text.lines(f, g, cfg["decimals"], fields=cfg["fields"])
            for f, g in zip(frames[first : first + chunk], gaps[first : first + chunk], strict=True)
        ]
        seqs = mlm.encode(fm.teacher.tok, lines, cfg["kind"], cfg["segments"])
        nll, _ = mlm.score_grouped_stats(fm.teacher, seqs, len(lines), WINDOW, seqs_per_batch=8)
        out.append(nll.astype(np.float32))
    return np.concatenate(out)


def in_top5(msg, positions):
    top = np.argsort(-np.nan_to_num(msg, nan=-np.inf), axis=1)[:, :5]
    return float(
        np.mean([bool(set(p) & set(t.tolist())) for p, t in zip(positions, top, strict=True)])
    )


def summarize(score, normal, thr, rows, base_score):
    attacked = score
    return {
        "n": len(rows),
        "auroc": screen._auc(normal, attacked),
        "detection": float((attacked > thr).mean()),
        "paired_rise": float(np.mean(attacked - base_score[[r[0] for r in rows]])),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    t0 = time.time()
    ctx = data.RoadWindows.load()
    base, gaps, sets, stats = build_sets(ctx)
    print({k: len(v) for k, v in sets.items()}, flush=True)
    device = torch.device("cuda")
    shared = json.loads((SHARED / "manifest.json").read_text(encoding="utf-8"))
    vocab = np.asarray(shared["id_vocab"])
    cal_win, cal_raw = fm_train.load_windows(CALIBRATION, vocab, ("label", "recording_group"))
    half_a, half_b = fm_train.calibration_halves(len(cal_win.ids))
    base_x = data.encode(raw_of(base, gaps), vocab)
    set_x = {
        k: data.encode(raw_of([r[1] for r in v], [r[2] for r in v]), vocab) for k, v in sets.items()
    }
    result = {"sets": {k: len(v) for k, v in sets.items()}, "cool_rate_per_s": stats.rate[COOL_ID]}
    result["students"] = {}
    for name in STUDENTS:
        root = STUDY / name
        metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        step = metrics["selected_step"]
        width, layers = fm_train.SIZES[cfg["size"]]
        model = fm_train.FMStudent(len(vocab), width=width, layers=layers, feat=cfg["feat"])
        model.load_state_dict(torch.load(root / f"step-{step}.pt", weights_only=True))
        model.to(device)
        ref_cal = student_scores(model, cal_win, device)
        keys = [k for k in ("fill", "head") if k in ref_cal]
        ref_a = {k: ref_cal[k][half_a] for k in keys}
        ref_b = {k: ref_cal[k][half_b] for k in keys}
        q99 = float(np.quantile(fm_train.fuse(ref_a, ref_b), 0.99))
        base_s = student_scores(model, base_x, device)
        base_f = fm_train.fuse(ref_a, {k: base_s[k] for k in keys})
        row = {"step": step, "q99": q99, "dev_normal_fpr": float((base_f > q99).mean())}
        for k, rows in sets.items():
            s = student_scores(model, set_x[k], device)
            fused = fm_train.fuse(ref_a, {c: s[c] for c in keys})
            r = summarize(fused, base_f, q99, rows, base_f)
            for c in keys:
                r[f"{c}_auroc"] = screen._auc(base_s[c], s[c])
                r[f"{c}_paired_rise"] = float(np.mean(s[c] - base_s[c][[x[0] for x in rows]]))
            r["fill_top5_hit"] = in_top5(s["msg"], [x[3] for x in rows])
            row[k] = r
        result["students"][name] = row
        print(
            name,
            {k: round(v["auroc"], 4) for k, v in row.items() if isinstance(v, dict)},
            flush=True,
        )
        del model
        torch.cuda.empty_cache()
    fm = fm_pack.FrozenFM(device="cuda")
    base_nll = teacher_msg_nll(fm, base, gaps)
    base_t = screen.window_scores(base_nll, k=5)
    teacher = {"q99": TEACHER_Q99, "dev_normal_fpr": float((base_t > TEACHER_Q99).mean())}
    for k, rows in sets.items():
        nll = teacher_msg_nll(fm, [r[1] for r in rows], [r[2] for r in rows])
        sc = screen.window_scores(nll, k=5)
        r = summarize(sc, base_t, TEACHER_Q99, rows, base_t)
        r["top5_hit"] = in_top5(nll, [x[3] for x in rows])
        teacher[k] = r
        print("teacher", k, round(r["auroc"], 4), round(r["detection"], 4), flush=True)
    result["teacher"] = teacher
    result["seconds"] = time.time() - t0
    a.out.mkdir(parents=True)
    (a.out / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
