"""2.2 老師的流程（ROAD），在主機二跑：uv run python -m canfl.teacher.run <階段> [選項]

階段（做法見 D34、docs/steps/2.2-*.md）：
  prep        讀 ROAD、切塊和窗口（--split v1｜v2），印出各組窗口數
  train       遮蓋填空訓練（--kind modernbert|bert，--scratch 從零訓練）
  score       分組遮打分數，在驗證組定門檻、測試組評估
  pll         2.2-4：分組遮對照逐個遮
  supervised  2.2-6：用攻擊標籤監督式微調（上限）
  baselines   2.2-7：三個簡單基準
  pack        2.2-8：知識包
  table       把各個 run 的結果整理成一張表

輸出在 ~/data/can-fl/teacher-road/。原本也能跑 Car-Hacking（輸出在 teacher/），D44 拿掉了，
舊版在 git tag `archive/poc-car-hacking`。
"""

import argparse
import json
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from canfl import baselines, metrics
from canfl.teacher import capture, dataset, mlm, road, screen, synthetic, text
from canfl.teacher.text import FIELDS, WINDOW

ROOT = Path.home() / "data" / "can-fl"
DS = "road"
RAW = ROOT / "raw" / "road"
OUT = ROOT / "teacher-road"
RUNS = OUT / "runs"
ATTACKS = road.ATTACKS
LABELS = road.LABELS
DATASETS = ("road",)  # D44 拿掉 Car-Hacking；--dataset 留著，舊腳本寫 --dataset road 照樣能跑

# 評估集每種攻擊幾個窗口（測試、驗證）。ROAD 有 12 種攻擊，每種少一點，打分數的時間才差不多
EVAL_ATT = (250, 80)


def use_dataset(name: str) -> None:
    """只剩 ROAD（D44）。留著給舊腳本呼叫。"""
    if name not in DATASETS:
        raise SystemExit(
            f"只支援 ROAD（D44 拿掉了 {name}）；舊版在 git tag archive/poc-car-hacking"
        )


GPU_FRACTION = 10 / 16  # 顯存峰值控制在約 10 GB（D19）
SYN_SEED = {"low": 2219, "high": 2220, "ins": 2221}  # 2.2-19、2.2-20 人工攻擊挑報文的種子


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def commit() -> str:
    """程式的版本。有沒提交的改動加 +dirty；主機二不是 git repo，讀 host2_sync.sh 寫的 .commit。"""

    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout

    try:
        head = git("rev-parse", "--short", "HEAD").strip()
        dirty = git("status", "--porcelain", "--untracked-files=no").strip()
        return head + ("+dirty" if dirty else "")
    except Exception:
        f = Path(__file__).resolve().parents[3] / ".commit"
        return f.read_text(encoding="utf-8").strip() if f.exists() else "unknown"


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def load(window: int = WINDOW, split: str = "v1"):
    """v1＝D37 的替身切分，v2＝D42。舊的 run 的 config 沒有 split，當 v1。"""
    segs = road.load_segments(RAW, cache=OUT / "frames-cache")
    blocks = road.make_blocks(segs, seed=0, scheme=split)
    return segs, blocks, road.make_windows(segs, blocks, window)


def normal_ok(segs, wins, split: str):
    """v2（D42）的門檻和誤報率只用正常錄製的窗口。

    2.2-13 稽核 C1，保守的選擇：攻擊錄製注入前後的時段不當正常（Verma 2024 p.21 寫到相關訊號攻擊
    有時要重開車才恢復；Moriano 2022 用留出的正常檔算誤報。Blevins、Moriano 2026、Koltai 則用攻擊
    錄製的非攻擊時段當負例）。v1 照舊，不限制。
    """
    if split == "v1":
        return None
    return np.array([segs[int(s)].kind == "normal" for s in wins["seg"]])


def eval_sets(wins, n_val=1000, n_norm=1000, n_att=None, seed=7, ok=None):
    """固定的評估集：驗證組正常窗口（定門檻）；測試組正常 1,000＋每種攻擊最多 n_att。

    ok：哪些窗口可以當正常窗口（normal_ok）；None＝不限制（v1）。
    """
    n_att = EVAL_ATT[0] if n_att is None else n_att
    rng = np.random.default_rng(seed)
    norm = wins["label"] == 0 if ok is None else (wins["label"] == 0) & ok

    def pick(mask, n):
        idx = np.nonzero(mask)[0]
        return np.sort(rng.choice(idx, size=min(n, len(idx)), replace=False))

    val = pick((wins["part"] == "val") & norm, n_val)
    test = [pick((wins["part"] == "test") & norm, n_norm)]
    for lab in ATTACKS:
        test.append(pick((wins["part"] == "test") & (wins["label"] == lab), n_att))
    return val, np.concatenate(test)


def val_attacks(wins, n_att=None, seed=8):
    """驗證組的攻擊窗口，每種 80 個：只拿來挑設定（例如遮 15% 還是 30%），不碰測試組。"""
    n_att = EVAL_ATT[1] if n_att is None else n_att
    rng = np.random.default_rng(seed)
    out = []
    for lab in ATTACKS:
        idx = np.nonzero((wins["part"] == "val") & (wins["label"] == lab))[0]
        out.append(np.sort(rng.choice(idx, size=min(n_att, len(idx)), replace=False)))
    return np.concatenate(out)


def texts(segs, wins, idx, window, decimals, fields="ibg"):
    return [
        dataset.window_lines(segs, int(w["seg"]), int(w["start"]), window, decimals, fields)
        for w in wins[idx]
    ]


def _sfx(split: str) -> str:
    """v2 的輸出檔名加 -v2，不蓋到 v1 的舊檔。"""
    return "" if split == "v1" else f"-{split}"


def cmd_prep(a):
    segs, blocks, wins = load(WINDOW, a.split)
    s = dataset.summary(segs, blocks, wins, labels=LABELS)
    write_json(OUT / f"split-summary-w{WINDOW}{_sfx(a.split)}.json", s)
    log(f"window {WINDOW}: {json.dumps(s['windows'], ensure_ascii=False)}")
    log(f"segments: {s['segments']}")


def cmd_train(a):
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    if a.split == "v2" and a.train_source == "all":
        raise SystemExit("v2（D42）的老師只用正常錄製訓練：要加 --train-source ambient 或 dyno")
    segs, _, wins = load(a.window, a.split)
    rng = np.random.default_rng(0)
    pool = (wins["part"] == "public") & (wins["label"] == 0)
    val, _ = eval_sets(wins, ok=normal_ok(segs, wins, a.split))
    if a.train_source in ("ambient", "dyno"):
        # 只用正常錄製（D40）：用整段攻擊錄製當測試的文獻評估才不會洩漏
        # dyno：再只留台架上錄的正常錄製（D42 的對照，照 Blevins 2021：攻擊都在台架上錄）
        if a.train_source == "dyno" and any(
            s.kind == "normal" and getattr(s, "dyno", None) is None for s in segs
        ):
            raise SystemExit("有正常錄製的中繼資料缺 on_dyno，不能只挑台架")
        keep = np.array(
            [
                segs[int(w)].kind == "normal"
                and (a.train_source == "ambient" or bool(segs[int(w)].dyno))
                for w in wins["seg"]
            ]
        )
        pool &= keep
        val = val[keep[val]]
    rec = np.array([screen.recording(segs[int(s)].name) for s in wins["seg"]])
    if a.holdout:
        # 2.2-14 錄製隔離：這些正常錄製整檔不進訓練，也不進選 checkpoint 的窗口
        held = set(a.holdout.split(","))
        unknown = held - set(rec)
        if unknown:
            raise SystemExit(f"--holdout 找不到這些錄製：{sorted(unknown)}")
        out_rec = np.isin(rec, sorted(held))
        pool &= ~out_rec
        val = val[~out_rec[val]]
    if a.only_recs:
        # 2.2-15 對齊 Moriano 2026 §4.4（只用 highway_long）：訓練和選 checkpoint 都只用這些錄製
        only = set(a.only_recs.split(","))
        unknown = only - set(rec)
        if unknown:
            raise SystemExit(f"--only-recs 找不到這些錄製：{sorted(unknown)}")
        in_rec = np.isin(rec, sorted(only))
        pool &= in_rec
        val = val[in_rec[val]]
    tr = np.nonzero(pool)[0]
    tr = rng.permutation(tr)[: a.max_train] if a.max_train else rng.permutation(tr)
    if a.ckpt_val == "strat":
        val = screen.strat_pick(val, rec[val], a.n_val)  # 2.2-14：按錄製分層，不再全是台架
    else:
        val = val[: a.n_val]
    torch.manual_seed(a.seed)  # 從零訓練的初始權重也跟著種子變（D38 多個種子）
    t = mlm.Teacher(a.kind, scratch=a.scratch)
    seg = a.segments or (4 if a.kind == "bert" else 1)
    log(
        f"encode {len(tr)} train windows, {len(val)} val windows, fields {a.fields}, "
        f"seed {a.seed}, source {a.train_source}"
    )
    tr_seqs = mlm.encode(t.tok, texts(segs, wins, tr, a.window, a.decimals, a.fields), a.kind, seg)
    va_seqs = mlm.encode(t.tok, texts(segs, wins, val, a.window, a.decimals, a.fields), a.kind, seg)
    lens = [len(s.ids) for s in tr_seqs]
    log(f"tokens per sequence: mean {np.mean(lens):.0f} max {max(lens)}")
    cfg = vars(a) | {
        "commit": commit(),
        "host": socket.gethostname(),  # 主機一或主機二（D39）
        "gpu": torch.cuda.get_device_name(0),
        "train_windows": int(len(tr)),
        "val_windows": int(len(val)),
    }
    write_json(out / "config.json", cfg)
    hist = mlm.train(
        t,
        tr_seqs,
        va_seqs,
        a.ratio,
        a.epochs,
        a.lr,
        a.batch,
        a.accum,
        out,
        log,
        seed=a.seed,
        max_minutes=a.max_minutes,
        eval_every=a.eval_every,
    )
    write_json(out / "train.json", hist)
    log(
        f"done: best val {hist['best_val']:.4f}, {hist['updates']} updates, "
        f"peak {hist['peak_gpu_gib']} GiB"
    )


def _score_run(name, kind, window, decimals, idx, segs, wins, t=None, nseg=None, fields="ibg"):
    t = t or mlm.Teacher(kind, path=str(RUNS / name / "best"))
    seg = nseg or (4 if kind == "bert" else 1)
    seqs = mlm.encode(t.tok, texts(segs, wins, idx, window, decimals, fields), kind, seg)
    t0 = time.time()
    msg = mlm.score_grouped(t, seqs, len(idx), window, seqs_per_batch=2 if seg == 1 else 8)
    sec = (time.time() - t0) / len(idx)
    n_nan = int(np.isnan(msg).all(1).sum())
    if n_nan:
        log(f"warning: {n_nan} windows have no frame score")
    return np.nanmean(msg, 1), np.nanmax(msg, 1), sec, t, top_k(msg)


def holdout_windows(segs, wins, rec_name: str, max_s: float) -> np.ndarray:
    """某個正常錄製從頭開始 max_s 秒內的正常窗口（不分組別），照時間排好。"""
    rec = np.array([screen.recording(segs[int(s)].name) for s in wins["seg"]])
    idx = np.nonzero((rec == rec_name) & (wins["label"] == 0))[0]
    if not len(idx):
        raise SystemExit(f"找不到錄製 {rec_name} 的正常窗口")
    idx = idx[np.lexsort((wins["start"][idx], wins["seg"][idx]))]
    t0 = min(float(segs[int(s)].frames.ts[0]) for s in np.unique(wins["seg"][idx]))
    ts = np.array([float(segs[int(w["seg"])].frames.ts[int(w["start"])]) for w in wins[idx]])
    return idx[ts - t0 < max_s]


def cmd_msgscore(a):
    """2.2-14：存每條報文的分數（NLL、confidence）和是不是填充報文，給筆電算各種窗口分數。"""
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
    cfg = json.loads((RUNS / a.name / "config.json").read_text(encoding="utf-8"))
    window, decimals, kind = cfg["window"], cfg["decimals"], cfg["kind"]
    nseg = cfg.get("segments") or (4 if kind == "bert" else 1)
    if a.window and a.window != window:
        # 2.2-19 窗口長度：模型照樣每段讀 32 條，只改一個窗口有幾段（64＝2 段、256＝8 段）
        per = window // nseg
        if nseg == 1 or a.window % per:
            raise SystemExit(f"--window {a.window} 要是每段 {per} 條的倍數，而且模型要分段讀")
        window, nseg = a.window, a.window // per
    split = cfg.get("split", "v1")
    fields = cfg.get("fields", "ibg")
    segs, _, wins = load(window, split)
    ok = normal_ok(segs, wins, split)
    val, test = eval_sets(wins, ok=ok)
    want = [s for s in a.sets.split(",") if s]
    syn = {}  # 2.2-19：開發集正常窗口各改一條報文（synthetic.py）
    for k in ("low", "high", "ins"):
        if f"syn{k}" not in want:
            continue
        if window != WINDOW:
            raise SystemExit("人工攻擊只做 128 條窗口")
        if not syn:
            pool = (wins["part"] == "public") & (wins["label"] == 0)
            if ok is not None:
                pool &= ok
            pub = [
                dataset.window_frames(segs, int(w["seg"]), int(w["start"]), window)
                for w in wins[np.nonzero(pool)[0]]
            ]
            stats = synthetic.public_stats(pub)
            base = [
                dataset.window_frames(segs, int(w["seg"]), int(w["start"]), window)
                for w in wins[val]
            ]
        if k == "ins":  # 2.2-20：低頻 ID 多插一條（欄位：窗口、src、插入位置）
            p = synthetic.plan_insert(base, stats, seed=SYN_SEED[k])
        else:  # 欄位：窗口、報文、位元組
            p = synthetic.plan(base, stats, k, seed=SYN_SEED[k])
        syn[f"syn{k}"] = np.array(p, np.int64)
        log(f"syn{k}: {len(syn[f'syn{k}'])} of {len(val)} dev normal windows tampered")
    sets = {}
    if "dev" in want:  # 原 1,000 個驗證正常＋760 個驗證攻擊（2.2-14 的開發集）
        sets["dev"] = np.concatenate([val, val_attacks(wins)])
    if "devnormal" in want:
        sets["devnormal"] = val
    if "cal" in want:  # 驗證組其餘的正常窗口（只取正常錄製），設定凍結後才定門檻
        m = (wins["part"] == "val") & (wins["label"] == 0)
        if ok is not None:
            m &= ok
        sets["cal"] = np.setdiff1d(np.nonzero(m)[0], val)
    if "test" in want:
        sets["test"] = test
    for r in [r for r in a.holdout_recs.split(",") if r]:
        sets[f"rec_{r}"] = holdout_windows(segs, wins, r, a.holdout_minutes * 60)
    if a.part_recs:
        # 2.2-18 錄製整段留出：被留出錄製在指定組別的正常窗口（測試組評估、本地組當車上校準）
        rec = np.array([screen.recording(segs[int(s)].name) for s in wins["seg"]])
        normal = wins["label"] == 0
        if ok is not None:
            normal &= ok
        unknown = set(a.part_recs.split(",")) - set(rec[normal])
        if unknown:
            raise SystemExit(f"--part-recs 找不到這些錄製：{sorted(unknown)}")
        for r in a.part_recs.split(","):
            for p in a.parts.split(","):
                sets[f"{p}__{r}"] = screen.part_sample(rec, wins["part"], normal, r, p, a.part_max)
    for key, p in syn.items():
        sets[key] = val[p[:, 0]]
    t = mlm.Teacher(kind, path=str(RUNS / a.name / "best"))
    out = {}
    for key, idx in sets.items():
        log(f"msgscore {a.name} {key}: {len(idx)} windows")
        fr = [
            dataset.window_frames(segs, int(w["seg"]), int(w["start"]), window) for w in wins[idx]
        ]
        if key in syn:
            gap = [
                segs[int(w["seg"])].gaps[int(w["start"]) : int(w["start"]) + window]
                for w in wins[idx]
            ]
            c1, c2 = syn[key][:, 1], syn[key][:, 2]
            if key == "synins":
                mod = [
                    synthetic.insert(f, g, int(a1), int(a2))
                    for f, g, a1, a2 in zip(fr, gap, c1, c2, strict=True)
                ]
                fr, gap = [m[0] for m in mod], [m[1] for m in mod]
                out[f"{key}_src"], out[f"{key}_pos"] = c1, c2
            else:
                fr = [
                    synthetic.tamper(f, int(a1), int(a2))
                    for f, a1, a2 in zip(fr, c1, c2, strict=True)
                ]
                out[f"{key}_pos"], out[f"{key}_byte"] = c1, c2
            lines_ = [
                text.lines(f, g, decimals, fields=fields) for f, g in zip(fr, gap, strict=True)
            ]
        else:
            lines_ = texts(segs, wins, idx, window, decimals, fields)
        seqs = mlm.encode(t.tok, lines_, kind, nseg, fields=fields if a.by_field else None)
        t0 = time.time()
        bs = 2 if nseg == 1 else 8
        conf = None
        if a.by_field:  # 2.2-20：每條報文按欄位分開存（全部加起來除以詞元數＝原本的 NLL）
            fs, fc, mx = mlm.score_grouped_fields(t, seqs, len(idx), window, seqs_per_batch=bs)
            with np.errstate(invalid="ignore"):
                nll = fs.sum(-1) / fc.sum(-1)
            out[f"{key}_fsum"] = fs.astype(np.float32)
            out[f"{key}_fcnt"] = fc.astype(np.int16)
            out[f"{key}_tokmax"] = mx.astype(np.float32)
            n_tok = fc.sum((0, 1))
            log(f"msgscore {a.name} {key}: tokens by field (id, byte, gap, other) {n_tok.tolist()}")
        else:
            nll, conf = mlm.score_grouped_stats(t, seqs, len(idx), window, seqs_per_batch=bs)
        sec = (time.time() - t0) / max(len(idx), 1)
        out[f"{key}_idx"] = idx
        out[f"{key}_nll"] = nll.astype(np.float32)
        if conf is not None:
            out[f"{key}_conf"] = conf.astype(np.float32)
        out[f"{key}_fff"] = np.stack([screen.is_filler(f.can_id, f.data) for f in fr])
        out[f"{key}_label"] = wins["label"][idx]
        out[f"{key}_rec"] = np.array(
            [screen.recording(segs[int(s)].name) for s in wins["seg"][idx]]
        )
        out[f"{key}_sec_per_window"] = np.array(sec)
        log(f"msgscore {a.name} {key}: {sec * 1000:.0f} ms/window")
    np.savez_compressed(RUNS / a.name / f"msgscores-{a.tag}.npz", **out)
    write_json(
        RUNS / a.name / f"msgscores-{a.tag}.json",
        {"name": a.name, "sets": {k: int(len(v)) for k, v in sets.items()}, "commit": commit()},
    )


def top_k(msg: np.ndarray, k: int = 5) -> np.ndarray:
    """窗口裡分數最高的 k 條報文的平均（LAnoBERT 2023 用前 5 名的誤差當分數）。"""
    m = np.where(np.isnan(msg), -np.inf, msg)
    return np.sort(m, axis=1)[:, -k:].mean(1)


def cmd_score(a):
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
    cfg = json.loads((RUNS / a.name / "config.json").read_text(encoding="utf-8"))
    window, decimals, kind = cfg["window"], cfg["decimals"], cfg["kind"]
    split = cfg.get("split", "v1")
    segs, _, wins = load(window, split)
    k = a.scale
    ok = normal_ok(segs, wins, split)
    val, test = eval_sets(wins, int(1000 * k), int(1000 * k), int(EVAL_ATT[0] * k), ok=ok)
    log(f"score {a.name}: {len(val)} val + {len(test)} test windows")
    nseg = cfg.get("segments") or None
    fields = cfg.get("fields", "ibg")
    v_mean, v_max, _, t, v_top = _score_run(
        a.name, kind, window, decimals, val, segs, wins, nseg=nseg, fields=fields
    )
    s_mean, s_max, sec, _, s_top = _score_run(
        a.name, kind, window, decimals, test, segs, wins, t, nseg=nseg, fields=fields
    )
    va = val_attacks(wins, int(EVAL_ATT[1] * k))
    a_mean, a_max, _, _, a_top = _score_run(
        a.name, kind, window, decimals, va, segs, wins, t, nseg=nseg, fields=fields
    )
    res = {"name": a.name, "config": cfg, "sec_per_window": sec}
    vlab = np.concatenate([np.zeros(len(val), np.int8), wins["label"][va]])
    aggs = (
        ("mean", v_mean, s_mean, a_mean),
        ("max", v_max, s_max, a_max),
        ("top5", v_top, s_top, a_top),
    )
    for agg, vs, ss, vas in aggs:
        thr = metrics.threshold(vs)
        res[agg] = metrics.evaluate(ss, wins["label"][test], thr, names=ATTACKS)
        # 誤報率按來源（片段）分開看：ROAD 分台架、上路
        src = np.array([segs[int(w["seg"])].name for w in wins[test]])
        normal = wins["label"][test] == 0
        res[agg]["fpr_by_source"] = {
            name: {
                "n": int((normal & (src == name)).sum()),
                "fpr": float((ss[normal & (src == name)] > thr).mean()),
            }
            for name in np.unique(src[normal])
        }
        res[agg]["val_auc"] = metrics.evaluate(
            np.concatenate([vs, vas]), vlab, metrics.threshold(vs), names=ATTACKS
        )["auc"]
    np.savez(
        RUNS / a.name / "scores.npz",
        val=val,
        test=test,
        v_mean=v_mean,
        v_max=v_max,
        s_mean=s_mean,
        s_max=s_max,
        v_top=v_top,
        s_top=s_top,
        labels=wins["label"][test],
    )
    write_json(RUNS / a.name / "metrics.json", res)
    log(
        f"{a.name}: AUC mean={res['mean']['auc']:.4f} max={res['max']['auc']:.4f} "
        f"F1 mean={res['mean']['f1']:.4f}; {sec * 1000:.0f} ms/window"
    )


def cmd_capture(a):
    """整段錄製逐條打分（D40，文獻對照）：每段存一個 capture-nll/<片段>.npz，做過的跳過。"""
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
    cfg = json.loads((RUNS / a.name / "config.json").read_text(encoding="utf-8"))
    if cfg.get("train_source", "all") not in ("ambient", "dyno") and not a.allow_leak:
        raise SystemExit(
            f"{a.name} 的訓練組含攻擊錄製（D37），整段評估會洩漏；確定要跑加 --allow-leak"
        )
    window, decimals, kind = cfg["window"], cfg["decimals"], cfg["kind"]
    nseg = cfg.get("segments") or (4 if kind == "bert" else 1)
    fields = cfg.get("fields", "ibg")
    segs, _, _ = load(window, cfg.get("split", "v1"))
    out = RUNS / a.name / "capture-nll"
    out.mkdir(exist_ok=True)
    t = mlm.Teacher(kind, path=str(RUNS / a.name / "best"))
    pick = capture.select(segs, a.which)
    log(f"capture {a.name}: {len(pick)} recordings ({a.which})")
    for i, si in enumerate(pick):
        s = segs[si]
        f = out / f"{s.name.replace('#', '_')}.npz"
        if f.exists():
            continue
        w = capture.windows(si, len(s.frames), window)
        t0 = time.time()
        seqs = mlm.encode(
            t.tok, texts(segs, w, np.arange(len(w)), window, decimals, fields), kind, nseg
        )
        msg = mlm.score_grouped(t, seqs, len(w), window, seqs_per_batch=2 if nseg == 1 else 8)
        nll = capture.assemble(len(s.frames), w["start"], msg)
        np.savez_compressed(f, nll=nll, injected=s.frames.injected)
        log(
            f"[{i + 1}/{len(pick)}] {s.name}: {len(w)} windows, {len(s.frames)} frames, "
            f"{int(np.isnan(nll).sum())} NaN, {time.time() - t0:.0f} s"
        )


def cmd_pll(a):
    from scipy.stats import spearmanr

    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
    cfg = json.loads((RUNS / a.name / "config.json").read_text(encoding="utf-8"))
    segs, _, wins = load(cfg["window"], cfg.get("split", "v1"))
    _, test = eval_sets(wins, ok=normal_ok(segs, wins, cfg.get("split", "v1")))
    rng = np.random.default_rng(11)
    lab = wins["label"][test]
    half = a.n // 2
    pick = [rng.choice(np.nonzero(lab == 0)[0], half, replace=False)]
    per = (a.n - half) // len(ATTACKS)
    for k in ATTACKS:
        pick.append(rng.choice(np.nonzero(lab == k)[0], per, replace=False))
    idx = test[np.concatenate(pick)]
    t = mlm.Teacher(cfg["kind"], path=str(RUNS / a.name / "best"))
    fields = cfg.get("fields", "ibg")
    seqs = mlm.encode(
        t.tok, texts(segs, wins, idx, cfg["window"], cfg["decimals"], fields), cfg["kind"]
    )
    t0 = time.time()
    g = mlm.score_grouped(t, seqs, len(idx), cfg["window"])
    tg = time.time() - t0
    t0 = time.time()
    p = mlm.score_pll(t, seqs, len(idx), cfg["window"])
    tp = time.time() - t0
    y = wins["label"][idx] != 0
    gm, pm = np.nanmean(g, 1), np.nanmean(p, 1)
    ok = ~np.isnan(g) & ~np.isnan(p)
    from sklearn.metrics import roc_auc_score

    res = {
        "name": a.name,
        "windows": int(len(idx)),
        "attack_windows": int(y.sum()),
        "spearman_window": float(spearmanr(gm, pm).statistic),
        "spearman_message": float(spearmanr(g[ok], p[ok]).statistic),
        "auc_grouped": float(roc_auc_score(y, gm)),
        "auc_pll": float(roc_auc_score(y, pm)),
        "seconds_grouped": tg,
        "seconds_pll": tp,
    }
    write_json(RUNS / a.name / "pll-check.json", res)
    log(json.dumps(res))


def cmd_supervised(a):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    segs, _, wins = load(WINDOW, a.split)
    rng = np.random.default_rng(0)
    tr = []
    for lab in [0, *ATTACKS]:
        idx = np.nonzero((wins["part"] == "public") & (wins["label"] == lab))[0]
        tr.append(rng.permutation(idx)[: a.per_class])
    tr = rng.permutation(np.concatenate(tr))
    ok = normal_ok(segs, wins, a.split)
    val, test = eval_sets(wins, ok=ok)
    if a.seed is not None:  # 2.2-21：固定初始化；訓練窗口照舊由 rng(0) 決定
        torch.manual_seed(a.seed)
    name = mlm.MODELS["modernbert"]
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=max(ATTACKS) + 1, attn_implementation="sdpa", reference_compile=False
    ).cuda()
    write_json(
        out / "config.json",
        vars(a)
        | {
            "commit": commit(),
            "kind": "modernbert",
            "window": WINDOW,
            "decimals": 0,
            "train_windows": int(len(tr)),
        },
    )

    def enc(idx):
        txt = ["\n".join(x) for x in texts(segs, wins, idx, WINDOW, 0)]
        return tok(txt)["input_ids"]

    ids_tr = enc(tr)
    y_tr = wins["label"][tr].astype(np.int64)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = int(np.ceil(len(tr) / a.batch / a.accum)) * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / max(1, int(0.06 * steps))) * max(0.0, (steps - s) / steps)
    )
    model.train()
    t0 = time.time()
    for epoch in range(a.epochs):
        # 第 1 輪照舊用 tr 的順序；之後每輪重新打亂（2.2-21）
        order = (
            np.arange(len(tr))
            if epoch == 0
            else np.random.default_rng((a.seed or 0) * 100 + epoch).permutation(len(tr))
        )
        for i in range(0, len(tr), a.batch):
            pick = order[i : i + a.batch]
            x = torch.from_numpy(
                mlm.pad([np.array(ids_tr[j]) for j in pick], tok.pad_token_id)
            ).cuda()
            y = torch.from_numpy(y_tr[pick]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(input_ids=x, attention_mask=(x != tok.pad_token_id).long()).logits
            loss = torch.nn.functional.cross_entropy(logit.float(), y)
            (loss / a.accum).backward()
            if (i // a.batch + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
            if (i // a.batch) % 200 == 0:
                log(
                    f"supervised epoch {epoch + 1}/{a.epochs} {i}/{len(tr)} "
                    f"loss={float(loss):.4f} {(time.time() - t0) / 60:.1f} min"
                )
    model.eval()

    @torch.no_grad()
    def score(idx):
        ids = enc(idx)
        out_s = []
        for i in range(0, len(ids), 8):
            x = torch.from_numpy(
                mlm.pad([np.array(r) for r in ids[i : i + 8]], tok.pad_token_id)
            ).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(input_ids=x, attention_mask=(x != tok.pad_token_id).long()).logits
            out_s.append(1 - torch.softmax(p.float(), -1)[:, 0].cpu().numpy())
        return np.concatenate(out_s)

    vs, ss = score(val), score(test)
    if a.sets:  # 2.2-21：存窗口分數，跟 msgscore 同樣的開發、校準、測試集
        want = a.sets.split(",")
        named = {}
        if "dev" in want:
            named["dev"] = np.concatenate([val, val_attacks(wins)])
        if "cal" in want:
            m = (wins["part"] == "val") & (wins["label"] == 0)
            if ok is not None:
                m &= ok
            named["cal"] = np.setdiff1d(np.nonzero(m)[0], val)
        if "test" in want:
            named["test"] = test
        saved = {}
        for key, idx in named.items():
            saved[f"{key}_idx"] = idx
            saved[f"{key}_score"] = ss if key == "test" else score(idx)
            saved[f"{key}_label"] = wins["label"][idx]
            saved[f"{key}_rec"] = np.array(
                [screen.recording(segs[int(s)].name) for s in wins["seg"][idx]]
            )
        np.savez_compressed(out / "scores-final.npz", **saved)
    res = {
        "name": a.name,
        "config": json.loads((out / "config.json").read_text(encoding="utf-8")),
        "minutes": (time.time() - t0) / 60,
        "mean": metrics.evaluate(ss, wins["label"][test], metrics.threshold(vs), names=ATTACKS),
    }
    write_json(out / "metrics.json", res)
    log(f"supervised AUC={res['mean']['auc']:.4f} F1={res['mean']['f1']:.4f}")


def cmd_baselines(a):
    segs, _, wins = load(WINDOW, a.split)
    rng = np.random.default_rng(0)
    pool = (wins["part"] == "public") & (wins["label"] == 0)
    if a.train_source == "ambient":  # 跟只用正常錄製訓練的老師同一批來源
        pool &= np.array([segs[int(w)].kind == "normal" for w in wins["seg"]])
    tr = rng.permutation(np.nonzero(pool)[0])[: a.max_train]
    val, test = eval_sets(wins, ok=normal_ok(segs, wins, a.split))

    def ids_gaps(idx):
        ids, gaps = [], []
        for w in wins[idx]:
            s = segs[int(w["seg"])]
            sl = slice(int(w["start"]), int(w["start"]) + WINDOW)
            ids.append(s.frames.can_id[sl].astype(np.int64))
            gaps.append(s.gaps[sl])
        return ids, gaps

    (i_tr, g_tr), (i_v, g_v), (i_t, g_t) = ids_gaps(tr), ids_gaps(val), ids_gaps(test)
    vocab = baselines.id_vocab(i_tr)
    x_tr, x_v, x_t = (baselines.counts(i, vocab) for i in (i_tr, i_v, i_t))
    models = {
        "count_gaussian": (baselines.CountGaussian().fit(x_tr), lambda m, x, i, g: m.score(x)),
        "gap_z": (baselines.GapZ().fit(i_tr, g_tr), lambda m, x, i, g: m.score(i, g)),
        "count_ocsvm": (baselines.CountOCSVM().fit(x_tr), lambda m, x, i, g: m.score(x)),
    }
    res = {"train_windows": int(len(tr))}
    for name, (m, f) in models.items():
        vs, ss = f(m, x_v, i_v, g_v), f(m, x_t, i_t, g_t)
        res[name] = metrics.evaluate(ss, wins["label"][test], metrics.threshold(vs), names=ATTACKS)
        log(f"{name}: AUC={res[name]['auc']:.4f} F1={res[name]['f1']:.4f}")
    src = "" if a.train_source == "all" else f"-{a.train_source}"
    write_json(OUT / f"baselines{_sfx(a.split)}{src}.json", res)


def cmd_pack(a):
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
    cfg = json.loads((RUNS / a.name / "config.json").read_text(encoding="utf-8"))
    segs, _, wins = load(WINDOW, cfg.get("split", "v1"))
    rng = np.random.default_rng(3)
    pub = []
    for lab, cap in ((0, a.normal), *((k, a.attack) for k in ATTACKS)):
        idx = np.nonzero((wins["part"] == "public") & (wins["label"] == lab))[0]
        pub.append(np.sort(rng.choice(idx, size=min(cap, len(idx)), replace=False)))
    idx = np.concatenate(pub)
    val, _ = eval_sets(wins, ok=normal_ok(segs, wins, cfg.get("split", "v1")))
    nseg = cfg.get("segments") or None  # 切段讀的老師，知識包也照同樣方式打分數
    fields = cfg.get("fields", "ibg")
    v_mean, _, _, t, v_top = _score_run(
        a.name, cfg["kind"], WINDOW, 0, val, segs, wins, nseg=nseg, fields=fields
    )
    s_mean, s_max, sec, _, s_top = _score_run(
        a.name, cfg["kind"], WINDOW, 0, idx, segs, wins, t, nseg=nseg, fields=fields
    )
    ref = np.sort(v_mean)
    pct = np.searchsorted(ref, s_mean, side="right") / len(ref) * 100
    pct_top = np.searchsorted(np.sort(v_top), s_top, side="right") / len(v_top) * 100
    fr = [dataset.window_frames(segs, int(w["seg"]), int(w["start"])) for w in wins[idx]]
    labels = wins["label"][idx]
    out = ROOT / "knowledge" / f"{OUT.name}-{a.name}"  # teacher-mb15、teacher-road-mb15
    out.mkdir(parents=True, exist_ok=True)
    zero_day = {name: np.nonzero(labels != k)[0] for k, name in ATTACKS.items()}
    meta = {
        "format": "docs/interfaces.md §2（2.2-8 初版）",
        "teacher": a.name,
        "teacher_config": cfg,
        "commit": commit(),
        "windows": int(len(idx)),
        "window": WINDOW,
        "source": f"{DS} 公開組（替身切分，種子 0）",
        "score": "分組遮（8 份）報文平均負對數機率的窗口平均",
        "percentile": "在驗證組正常窗口分數裡的百分位",
        "labels_note": "labels 只給上限對照用；一般知識包不附標籤（D30）",
        "zero_day": "zero_day_<攻擊> 是拿掉那種攻擊之後剩下窗口的索引（D31）",
    }
    np.savez_compressed(
        out / "pack.npz",
        ts=np.stack([f.ts for f in fr]),
        can_id=np.stack([f.can_id for f in fr]),
        dlc=np.stack([f.dlc for f in fr]),
        data=np.stack([f.data for f in fr]),
        score=s_mean,
        score_max=s_max,
        score_top5=s_top,
        percentile_top5=pct_top,
        percentile=pct,
        labels=labels,
        seg=wins["seg"][idx],
        start=wins["start"][idx],
        **{f"zero_day_{k}": v for k, v in zero_day.items()},
        meta=json.dumps(meta, ensure_ascii=False),
    )
    write_json(out / "meta.json", meta | {"sec_per_window": sec})
    log(f"pack: {len(idx)} windows -> {out}")


def cmd_choose(a):
    """印出驗證組 AUC 比較高的 run 名稱（遮 15% 或 30%，D34：用驗證組挑）。"""
    best, best_auc = None, -1.0
    for name in a.names:
        m = RUNS / name / "metrics.json"
        if not m.exists():
            continue
        auc = json.loads(m.read_text(encoding="utf-8"))["mean"]["val_auc"]
        if auc > best_auc:
            best, best_auc = name, auc
    write_json(OUT / "chosen.json", {"chosen": best, "val_auc": best_auc, "candidates": a.names})
    print(best)


def cmd_table(a):
    rows = {}
    for p in sorted(RUNS.glob("*/metrics.json")):
        rows[p.parent.name] = json.loads(p.read_text(encoding="utf-8"))
    for p in sorted(RUNS.glob("*/pll-check.json")):
        rows.setdefault(p.parent.name, {})["pll_check"] = json.loads(p.read_text(encoding="utf-8"))
    for p in sorted(RUNS.glob("*/train.json")):
        h = json.loads(p.read_text(encoding="utf-8"))
        rows.setdefault(p.parent.name, {})["train"] = {
            k: h[k] for k in ("best_val", "updates", "stopped_by_time", "peak_gpu_gib")
        } | {"minutes": h["minutes"][-1]}
    b = OUT / "baselines.json"
    res = {
        "runs": rows,
        "baselines": json.loads(b.read_text(encoding="utf-8")) if b.exists() else None,
    }
    write_json(OUT / "results.json", res)
    log(f"table: {list(rows)}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="road", choices=DATASETS, help="只剩 ROAD（D44）")
    sub = p.add_subparsers(dest="cmd", required=True)
    # 預設 v1：舊腳本（teacher_road.sh、teacher_road_lit.sh…）沒寫 --split，重跑時要照舊用 v1，
    # 不能默默改用 v2 覆寫舊結果；v2 一律明寫 --split v2（scripts/teacher_road_v2.sh）。
    split_help = "ROAD 切分：v1＝D37 替身（預設，舊腳本照舊），v2＝D42（正常 15 秒塊、攻擊整檔）"
    s = sub.add_parser("prep")
    s.add_argument("--split", default="v1", choices=road.SPLITS, help=split_help)
    t = sub.add_parser("train")
    t.add_argument("--split", default="v1", choices=road.SPLITS, help=split_help)
    t.add_argument("--name", required=True)
    t.add_argument("--kind", default="modernbert", choices=list(mlm.MODELS))
    t.add_argument("--scratch", action="store_true")
    t.add_argument("--ratio", type=float, default=0.15)
    t.add_argument("--window", type=int, default=WINDOW)
    t.add_argument("--decimals", type=int, default=0)
    t.add_argument(
        "--fields", default="ibg", choices=FIELDS, help="欄位消融：i ID、b 位元組、g 間隔（D38）"
    )
    t.add_argument("--seed", type=int, default=0, help="訓練的隨機種子；訓練窗口固定不變（D38）")
    t.add_argument("--epochs", type=float, default=2.0)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--accum", type=int, default=4)
    t.add_argument("--max-train", type=int, default=0)
    t.add_argument("--n-val", type=int, default=300)
    t.add_argument("--max-minutes", type=float, default=0)
    t.add_argument("--eval-every", type=int, default=100)
    t.add_argument(
        "--segments", type=int, default=0, help="窗口切成幾段分開讀（預設 BERT 4、ModernBERT 1）"
    )
    t.add_argument(
        "--train-source",
        default="all",
        choices=("all", "ambient", "dyno"),
        help="ambient：只用正常錄製訓練（ROAD，D40）；dyno：只用台架上的正常錄製（D42 對照）",
    )
    t.add_argument(
        "--ckpt-val",
        default="first",
        choices=("first", "strat"),
        help="選 checkpoint 的窗口：first＝排序後前 n 個（舊做法），strat＝按錄製分層（2.2-14）",
    )
    t.add_argument("--holdout", default="", help="這些正常錄製整檔不進訓練（逗號分隔，2.2-14）")
    t.add_argument(
        "--only-recs", default="", help="只用這些正常錄製訓練（逗號分隔，2.2-15 對齊 Moriano 2026）"
    )
    s = sub.add_parser("msgscore")
    s.add_argument("--name", required=True)
    s.add_argument(
        "--sets", default="dev", help="逗號分隔：dev、devnormal、cal、test、synlow、synhigh、synins"
    )
    s.add_argument("--holdout-recs", default="", help="另外打分這些錄製開頭的正常窗口")
    s.add_argument("--holdout-minutes", type=float, default=2.0)
    s.add_argument(
        "--part-recs", default="", help="2.2-18：另外打分這些錄製在 --parts 組別的正常窗口"
    )
    s.add_argument("--parts", default="test", help="逗號分隔：test、local…")
    s.add_argument("--part-max", type=int, default=1000, help="每段錄製每組最多幾個窗口")
    s.add_argument("--tag", default="dev")
    s.add_argument("--window", type=int, default=0, help="2.2-19：用別的窗口長度打分（64、256）")
    s.add_argument(
        "--by-field", action="store_true", help="2.2-20：每條報文的 NLL 按 ID、位元組、間隔分開存"
    )
    for name in ("score", "pll", "pack"):
        s = sub.add_parser(name)
        s.add_argument("--name", required=True)
        if name == "score":
            s.add_argument("--scale", type=float, default=1.0, help="評估集縮放（敏感度用 0.4）")
        if name == "pll":
            s.add_argument("--n", type=int, default=40)
        if name == "pack":
            s.add_argument("--normal", type=int, default=2000)
            s.add_argument("--attack", type=int, default=500)
    s = sub.add_parser("supervised")
    s.add_argument("--split", default="v1", choices=road.SPLITS, help=split_help)
    s.add_argument("--name", default="supervised")
    s.add_argument("--per-class", type=int, default=2000)
    s.add_argument("--lr", type=float, default=3e-5)
    s.add_argument("--batch", type=int, default=4)
    s.add_argument("--accum", type=int, default=4)
    s.add_argument("--seed", type=int, default=None, help="2.2-21：初始化的種子（預設不固定）")
    s.add_argument("--epochs", type=int, default=1, help="2.2-21：訓練幾輪")
    s.add_argument("--sets", default="", help="2.2-21：存這些集合的窗口分數（dev,cal,test）")
    s = sub.add_parser("baselines")
    s.add_argument("--max-train", type=int, default=8000)
    s.add_argument("--split", default="v1", choices=road.SPLITS, help=split_help)
    s.add_argument("--train-source", default="all", choices=("all", "ambient"))
    s = sub.add_parser("choose")
    s.add_argument("names", nargs="+")
    sub.add_parser("table")
    s = sub.add_parser("capture")
    s.add_argument("--name", required=True)
    s.add_argument("--which", default="attacks", choices=capture.WHICH)
    s.add_argument("--allow-leak", action="store_true")
    a = p.parse_args(argv)
    use_dataset(a.dataset)
    {
        "prep": cmd_prep,
        "train": cmd_train,
        "score": cmd_score,
        "pll": cmd_pll,
        "supervised": cmd_supervised,
        "baselines": cmd_baselines,
        "pack": cmd_pack,
        "table": cmd_table,
        "choose": cmd_choose,
        "capture": cmd_capture,
        "msgscore": cmd_msgscore,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
