"""學生模型新考卷的四關判定。規則和算法在 ``canfl.student.gates``；這裡只讀檔、檢查、寫檔。

兩個動作：

- ``windows``（在有 ROAD 資料的主機上，不用 GPU、不讀分數）：找出 5 個測試組偽裝檔裡、攻擊開始前的
  1,321 個正常窗，存成 npz。定義同 ``recording_holdout_a.py``：窗裡沒有注入，而且最後一條訊息
  比注入開始早超過 1 秒（剛好 1 秒不算）。切窗同 ``student_fm_test.whole_recordings``，所以窗序號
  可以直接拿去取 ``rec|<錄製名>|…`` 的分數。窗數對不上就停。
- ``judge``：讀打分資料夾（``windows.npz``、``scores/``、``result.json``）、上面的 npz、分組 JSON、
  標準檔的提交編號，和兩個狀態：學生模型的做法改過了沒有、老師模型重開過了沒有。寫出
  ``result.json``、``README.md``，裡面有四關判定和下一步。任何一項輸入不對就停，不寫檔。
  打分資料夾可以給好幾個（``student_rerun_eval.py`` 的舊的，加 ``student_retest_eval.py`` 的新的）；
  它們的 ``windows.npz`` 內容要完全一樣，每個 run 只能在其中一個資料夾裡。

    PYTHONPATH=src python scripts/student_gates.py windows \\
        --raw ~/data/can-fl/raw/road --cache <frames-cache> --out clean-windows.npz
    PYTHONPATH=src python scripts/student_gates.py judge --eval-dir <舊的>/result <新的> \\
        --clean clean-windows.npz --groups groups.json --standard-commit <40 碼> \\
        --student-changed no --teacher-reopened no --out <新資料夾>

分組 JSON（``run`` 是 ``result.json`` 裡的名字，或 ``scores/`` 裡去掉 .npz 的檔名）：

    {"gates": {"teacher": "S1+score", "labels": "C", "none": "S1"},
     "groups": {
      "S1+score": {"runs": [{"seed": 0, "run": "…"}, …種子 0～4 各一個]},
      "C":        {"runs": […]},
      "S1":       {"runs": […]},
      "main":     {"runs": […]},
      "另外的組":  {"scores": ["fill", "head"], "runs": […]},
      "沒有種子的組": {"scores": ["head"], "no_seed": true, "runs": [{"run": "…"}]}
    }}

``gates`` 說明四關的「老師模型教」（teacher）、「真實標籤教」（labels）、「只練填空」（none）各是
哪一組。沒有預設值，缺了就停；三組要是 ``SCORES`` 裡的組，才能用打分紀錄核對。``SCORES`` 裡沒有
當這三個角色的組（現在是 ``main``）照算四關的數字，只報，不影響判定。另外的組只並列，要寫
``scores``，說明分數檔該有 fill、head 的哪幾個。
``no_seed`` 給不用訓練、只有一份分數的組，只列數字、不算配對差。
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from canfl.student import gates
from canfl.student.gates import CLEAN_COUNTS, CLEAN_TOTAL, SCALES, SEEDS, GateError

WINDOW = 128
MARGIN_S = 1.0  # 同 recording_holdout_a.MARGIN_S
TEST_WINDOWS = 3090  # 同 canfl.student.data.RoadWindows.load 的檢查
ROLES = {"teacher": "老師模型教", "labels": "真實標籤教", "none": "只練填空"}
SCORES = {
    "main": ("fill", "head"),
    "C": ("fill", "head"),
    "S1": ("fill",),  # S1 沒有訓練 head
    "S1+score": ("fill", "head"),
}
DIFF_KEYS = {  # 並列的配對差：(指標, 倍數)
    "auroc10": ("auroc10", 1.0),
    "auroc_pooled": ("auroc_pooled", 1.0),
    "tpr10_at_fpr1": ("tpr10_at_fpr1", 1.0),
    "tpr_pooled_at_fpr1": ("tpr_pooled_at_fpr1", 1.0),
    "tpr10_own": ("tpr10_own", 1.0),
    "tpr_pooled_own": ("tpr_pooled_own", 1.0),
    "fpr_own_pp": ("fpr_own", 100.0),
}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# ---- windows ----


def clean_windows(ts, injected, start, window=WINDOW):
    """一段錄製：(攻擊開始前的正常窗序號, 總窗數)。"""
    from canfl.teacher import capture

    starts = capture.tile(len(ts), window)
    if len(starts) == 0:
        return starts, 0
    ends = (ts - ts[0])[starts + window - 1]
    has_injection = np.array([bool(injected[s : s + window].any()) for s in starts])
    return np.flatnonzero(~has_injection & (ends < start - MARGIN_S)), len(starts)


def find_clean(segments, meta):
    from canfl.teacher import road

    parts = road.attack_file_parts(segments, seed=0)
    found = {}
    for s in segments:
        if not s.kind.startswith("masq_"):
            continue
        name = s.name.split("#")[0]
        if parts[name.removesuffix("_masquerade")] != "test":
            continue
        if name in found or not s.name.endswith("#0"):
            raise GateError(f"{s.name}：偽裝檔應該是完整一段，卻被切成好幾段")
        start = float(meta[name]["injection_interval"][0])
        index, total = clean_windows(s.frames.ts, s.frames.injected, start)
        found[name] = {"index": index, "start": start, "total": total}
    if set(found) != set(CLEAN_COUNTS):
        raise GateError(f"測試組的偽裝檔跟規則寫的不同：{sorted(found)}")
    return {name: found[name] for name in CLEAN_COUNTS}


def check_clean(found):
    """窗數、窗序號對不上規則就停。"""
    if set(found) != set(CLEAN_COUNTS):
        raise GateError(f"正常窗檔裡的錄製不對：{sorted(found)}")
    for name, want in CLEAN_COUNTS.items():
        index, total, start = (found[name][k] for k in ("index", "total", "start"))
        if index.ndim != 1 or index.dtype.kind not in "iu":
            raise GateError(f"{name}：窗序號要是一維整數")
        if len(index) != want:
            raise GateError(f"{name}：攻擊開始前的正常窗要 {want} 個，找到 {len(index)} 個")
        # 照時間切窗，「結束早於某個時間」一定是從第 0 窗開始連續的一段
        if not np.array_equal(index, np.arange(want)) or total <= want:
            raise GateError(f"{name}：窗序號要是連續的 0～{want - 1}，而且總窗數要更多")
        if not (np.isfinite(start) and start > MARGIN_S):
            raise GateError(f"{name}：注入開始時間不對：{start}")
    if sum(len(v["index"]) for v in found.values()) != CLEAN_TOTAL:
        raise GateError(f"正常窗合計不是 {CLEAN_TOTAL}")


def run_windows(args):
    from canfl.teacher import road

    if args.out.suffix != ".npz":
        raise GateError(f"{args.out}：輸出檔名要用 .npz 結尾")
    if args.out.exists():
        raise GateError(f"{args.out} 已經存在，不覆蓋")
    root = args.raw / "road" if (args.raw / "road").is_dir() else args.raw
    meta = json.loads((root / "attacks" / "capture_metadata.json").read_text(encoding="utf-8"))
    found = find_clean(road.load_segments(args.raw, cache=args.cache), meta)
    for name, v in found.items():
        print(f"{name}: {len(v['index'])} / {v['total']} 窗，注入開始 {v['start']} 秒")
    check_clean(found)
    arrays = {"window": np.array(WINDOW), "margin_s": np.array(MARGIN_S)}
    for name, v in found.items():
        arrays[f"{name}|index"] = np.asarray(v["index"], dtype=np.int64)
        arrays[f"{name}|start"] = np.array(v["start"], dtype=np.float64)
        arrays[f"{name}|count"] = np.array(len(v["index"]))
        arrays[f"{name}|total"] = np.array(v["total"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    print(f"寫好 {args.out}：合計 {CLEAN_TOTAL} 窗")


# ---- judge：讀檔和檢查 ----


def read_npz(path):
    if not path.is_file():
        raise GateError(f"找不到 {path}")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def read_json(path):
    def unique(pairs):
        keys = [k for k, _ in pairs]
        twice = sorted({k for k in keys if keys.count(k) > 1})
        if twice:
            raise GateError(f"{path}：同一層有重複的鍵 {twice}")
        return dict(pairs)

    if not path.is_file():
        raise GateError(f"找不到 {path}")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def load_clean(path):
    z = read_npz(path)
    want = {"window", "margin_s"}
    want |= {f"{n}|{k}" for n in CLEAN_COUNTS for k in ("index", "start", "count", "total")}
    if set(z) != want:
        raise GateError(f"{path}：欄位不對，差在 {sorted(set(z) ^ want)}")
    if int(z["window"]) != WINDOW or float(z["margin_s"]) != MARGIN_S:
        raise GateError(f"{path}：窗長或 1 秒間隔的設定不同")
    found = {}
    for n in CLEAN_COUNTS:
        found[n] = {
            "index": z[f"{n}|index"],
            "start": float(z[f"{n}|start"]),
            "total": int(z[f"{n}|total"]),
        }
        if int(z[f"{n}|count"]) != len(z[f"{n}|index"]):
            raise GateError(f"{path}：{n} 寫的窗數和窗序號的數量不同")
    check_clean(found)
    return found


def load_groups(path):
    """分組 JSON → {組: {"scores", "no_seed", "runs": {種子: run}}}；種子或 run 不對就停。"""
    doc = read_json(path)
    if not isinstance(doc, dict) or set(doc) != {"gates", "groups"}:
        raise GateError(f"{path}：最外層要剛好是 gates 和 groups")
    raw = doc["groups"]
    if not isinstance(raw, dict):
        raise GateError(f"{path}：groups 要是 {{組: …}}")
    out, used = {}, {}
    for name, spec in raw.items():
        if not isinstance(spec, dict) or set(spec) - {"scores", "no_seed", "runs"}:
            raise GateError(f"{name}：只能寫 scores、no_seed、runs")
        no_seed = spec.get("no_seed", False)
        if not isinstance(no_seed, bool):
            raise GateError(f"{name}：no_seed 要是 true 或 false")
        if name in SCORES:
            if "scores" in spec or no_seed:
                raise GateError(f"{name}：分數種類和 5 個種子是固定的，不能另外寫")
            scores = SCORES[name]
        else:
            listed = spec.get("scores")
            if listed not in (["fill"], ["head"], ["fill", "head"]):
                raise GateError(f'{name}：scores 要寫 ["fill"]、["head"] 或 ["fill", "head"]')
            scores = tuple(listed)
        rows = spec.get("runs")
        fields = {"run"} if no_seed else {"seed", "run"}
        if not isinstance(rows, list) or any(
            not isinstance(r, dict) or set(r) != fields for r in rows
        ):
            raise GateError(f"{name}：runs 要是清單，每一項剛好有 {sorted(fields)}")
        seeds = [None if no_seed else r["seed"] for r in rows]
        if any(type(s) is not int for s in seeds) and not no_seed:
            raise GateError(f"{name}：種子要是整數，收到 {seeds}")
        want = [None] if no_seed else list(SEEDS)
        if len(seeds) != len(want) or set(seeds) != set(want):
            detail = {
                "少了": sorted(set(want) - set(seeds)) if not no_seed else [],
                "多了": sorted(set(seeds) - set(want)) if not no_seed else [],
                "重複": sorted({s for s in seeds if seeds.count(s) > 1}) if not no_seed else [],
            }
            raise GateError(f"{name}：要剛好 {len(want)} 個 run（種子 {want}），{detail}")
        runs = {}
        for seed, row in zip(seeds, rows, strict=True):
            if not isinstance(row["run"], str) or not row["run"]:
                raise GateError(f"{name}：run 要是名字")
            run = row["run"].replace("/", "__")
            if "\\" in run or run.endswith(".npz"):
                raise GateError(f"{name}：run 名字不要用反斜線或 .npz：{row['run']}")
            if run in used:
                raise GateError(f"{run} 被用了兩次：{used[run]}、{name}")
            tail = re.search(r"-s(\d+)$", run)
            if seed is not None and tail and int(tail[1]) != seed:
                raise GateError(f"{name}：{run} 的名字是種子 {tail[1]}，JSON 卻寫種子 {seed}")
            used[run] = name
            runs[seed] = run
        out[name] = {"scores": scores, "no_seed": no_seed, "runs": runs}
    return out


def load_roles(path, groups):
    """分組 JSON 的 ``gates`` → {角色: 組}，角色照 ``ROLES``。沒有預設值，不對就停。"""
    roles = read_json(path).get("gates")
    if not isinstance(roles, dict) or set(roles) != set(ROLES):
        raise GateError(f"{path}：gates 要剛好寫 {list(ROLES)}，收到 {roles}")
    for role, name in roles.items():
        if name not in SCORES:
            raise GateError(f"{path}：gates 的 {role} 是 {name}，要是 {list(SCORES)} 之一")
        if name not in groups:
            raise GateError(f"{path}：少了要判定的組 {name}（{ROLES[role]}）")
    if len(set(roles.values())) != len(ROLES):
        raise GateError(f"{path}：gates 的三個角色要是不同的組，收到 {roles}")
    return {role: roles[role] for role in ROLES}


def numbers_only(x):
    """拿掉判定，只留數字：只報的組不寫「過」或「沒過」。"""
    if isinstance(x, dict):
        return {k: numbers_only(v) for k, v in x.items() if k not in ("verdict", "ok")}
    return x


def check_same_windows(dirs):
    """每個打分資料夾的窗、標籤、校準窗要完全一樣，舊的和新的分數才能放在一起比。"""
    first = read_npz(dirs[0] / "windows.npz")
    for d in dirs[1:]:
        other = read_npz(d / "windows.npz")
        bad = sorted(set(first) ^ set(other))
        bad += [k for k in first if k in other and not np.array_equal(first[k], other[k])]
        if bad:
            raise GateError(f"{dirs[0]} 和 {d} 的 windows.npz 不一樣：{bad}")


def find_run(dirs, run):
    """分數檔在哪一個資料夾；沒有或不只一個就停。"""
    found = [d for d in dirs if (d / "scores" / f"{run}.npz").is_file()]
    if not found:
        raise GateError(f"找不到 {run}.npz（看過 {[str(d) for d in dirs]}）")
    if len(found) > 1:
        raise GateError(f"{run}.npz 在好幾個資料夾都有：{[str(d) for d in found]}")
    return found[0]


def check_eval_result(where, groups):
    """用打分程式自己寫的 result.json 核對每個 run 的組別、種子、大小。只讀這幾欄，不讀成績。"""
    records = {}
    for d in set(where.values()):
        doc = read_json(d / "result.json")
        if doc.get("smoke") is not False:
            raise GateError(f"{d / 'result.json'}：不是正式打分（smoke 不是 false）")
        records[d] = {k.replace("/", "__"): v for k, v in doc["runs"].items()}
    sizes = {}
    for name, spec in groups.items():
        for seed, run in spec["runs"].items():
            row = records[where[run]].get(run)
            if row is None:
                raise GateError(f"{where[run] / 'result.json'} 裡沒有 {run}")
            if row.get("held_family"):
                raise GateError(f"{run}：這是拿掉 {row['held_family']} 訓練的模型，不能用")
            if seed is not None and row.get("seed") != seed:
                raise GateError(f"{run}：打分紀錄是種子 {row.get('seed')}，JSON 寫種子 {seed}")
            if name in SCORES:
                if row.get("group") != name:
                    raise GateError(f"{run}：打分紀錄是 {row.get('group')} 組，JSON 寫 {name}")
                sizes[run] = row.get("size")
    if len(set(sizes.values())) != 1:
        raise GateError(f"要比的模型大小不一樣：{sizes}")


def load_saved_sha(dirs):
    """每個打分資料夾的 ``scores.json``：{資料夾: {模型: sha256}}；沒有這個檔的是 None。

    ``student_retest_eval.py`` 的輸出（有 ``plan.json``）一定要有，兩張表的也會寫；12/19 的沒有。
    """
    out = {}
    for d in dirs:
        path = d / "scores.json"
        if path.is_file():
            out[d] = {k.replace("/", "__"): v for k, v in read_json(path).items()}
        elif (d / "plan.json").exists():
            raise GateError(f"{d} 是重考的打分資料夾，但 scores.json 不見了")
        else:
            out[d] = None
    return out


def check_saved_sha(records, folder, run, digest):
    """用到的分數檔要跟打分時記的 sha256 一樣。"""
    if records[folder] is None:
        return
    want = records[folder].get(run.replace("/", "__"))
    if want != digest:
        why = "scores.json 裡沒有記錄" if want is None else "跟 scores.json 記的 sha256 不一樣"
        raise GateError(f"{folder} 的 {run}：{why}")


def saved_sha_result(records):
    """寫進 result.json：{資料夾: 有沒有核對}。"""
    return {d.as_posix(): v is not None for d, v in records.items()}


def saved_sha_text(checked):
    said = {True: "用到的分數檔都跟 `scores.json` 記的 sha256 一樣"}
    said[False] = "沒有 sha256 紀錄可以核對"
    return ["打分資料夾：", "", *(f"- `{d}`：{said[ok]}。" for d, ok in checked.items()), ""]


def load_test_labels(path):
    z = read_npz(path)
    need = ("test_uid", "test_label", "dev_uid", "cal_a_recording", "cal_b_recording")
    missing = [k for k in need if k not in z]
    if missing:
        raise GateError(f"{path}：少了 {missing}")
    label = z["test_label"]
    if len(label) != TEST_WINDOWS or len(z["test_uid"]) != TEST_WINDOWS:
        raise GateError(f"{path}：原本考卷要 {TEST_WINDOWS} 窗，收到 {len(label)} 窗")
    if label.dtype.kind not in "iu" or not np.isin(label, [0, *gates.ATTACKS]).all():
        raise GateError(f"{path}：test_label 有不認得的標籤")
    if np.intersect1d(z["test_uid"], z["dev_uid"]).size:
        raise GateError(f"{path}：test 和 dev 有同樣的窗（可能是 --smoke 的輸出）")
    return label, len(z["cal_a_recording"]), len(z["cal_b_recording"])


def load_run(path, scores, sizes, clean):
    """讀一個模型的分數；該有的 fill、head 少一個或多一個、數量不對、有 NaN 就停。"""
    z = read_npz(path)
    for key, x in z.items():
        if x.dtype.kind == "f" and not np.isfinite(x).all():
            raise GateError(f"{path.name}：{key} 有 NaN 或無限大")
    parts = {}
    for part, size in sizes.items():
        got = {k.rsplit("|", 1)[1]: x for k, x in z.items() if k.rsplit("|", 1)[0] == part}
        if set(got) != set(scores):
            raise GateError(f"{path.name}：{part} 應該有 {sorted(scores)}，實際有 {sorted(got)}")
        for comp, x in got.items():
            gates.finite(x, f"{path.name}：{part}|{comp}")
            if len(x) != size:
                raise GateError(f"{path.name}：{part}|{comp} 要 {size} 窗，收到 {len(x)} 窗")
        parts[part] = got
    normal = {n: {c: x[v["index"]] for c, x in parts[f"rec|{n}"].items()} for n, v in clean.items()}
    digest = hashlib.sha256()
    for comp in sorted(scores):
        for part in ("cal_a", "cal_b", "test"):
            digest.update(parts[part][comp].tobytes())
    return parts["cal_a"], parts["cal_b"], parts["test"], normal, digest.hexdigest()


# ---- judge：算和寫 ----


def run_judge(args):
    if not re.fullmatch(r"[0-9a-f]{40}", args.standard_commit):
        raise GateError("--standard-commit 要是完整的 40 碼提交編號（小寫）")
    if args.out.exists():
        raise GateError(f"{args.out} 已經存在，不覆蓋")
    clean = load_clean(args.clean)
    groups = load_groups(args.groups)
    roles = load_roles(args.groups, groups)
    dirs = args.eval_dir
    if len({d.resolve() for d in dirs}) != len(dirs):
        raise GateError("--eval-dir 給了重複的資料夾")
    label, n_a, n_b = load_test_labels(dirs[0] / "windows.npz")
    check_same_windows(dirs)
    where = {run: find_run(dirs, run) for g in groups.values() for run in g["runs"].values()}
    if args.no_eval_result:
        checked = False
    else:
        check_eval_result(where, groups)
        checked = True
    records = load_saved_sha(dirs)
    sizes = {"cal_a": n_a, "cal_b": n_b, "test": len(label)}
    sizes |= {f"rec|{n}": v["total"] for n, v in clean.items()}

    metrics = {scale: {} for scale in SCALES}
    files, same = {}, {}
    for name, spec in groups.items():
        for seed, run in spec["runs"].items():
            path = where[run] / "scores" / f"{run}.npz"
            cal_a, cal_b, test, normal, digest = load_run(path, spec["scores"], sizes, clean)
            if digest in same:
                raise GateError(f"{run} 和 {same[digest]} 的分數一模一樣，是重複的檔")
            same[digest] = run
            files[run] = {"group": name, "seed": seed, "sha256": sha(path)}
            check_saved_sha(records, where[run], run, files[run]["sha256"])
            for scale in SCALES:
                try:
                    row = gates.model_metrics(cal_a, cal_b, test, label, normal, scale)
                except GateError as e:
                    raise GateError(f"{run}（{scale}）：{e}") from e
                metrics[scale].setdefault(name, {})[seed] = row

    judged = metrics["q_align"]
    verdict = gates.judge(
        *(judged[roles[k]] for k in ROLES),
        student_changed=args.student_changed == "yes",
        teacher_reopened=args.teacher_reopened == "yes",
    )

    def minus(scale, a, b):
        rows = metrics[scale]
        return {
            k: gates.interval(gates.paired(rows[a], rows[b], key, factor))
            for k, (key, factor) in DIFF_KEYS.items()
        }

    teacher = roles["teacher"]
    diffs = {
        scale: {
            name: minus(scale, teacher, name)
            for name in groups
            if name != teacher and not groups[name]["no_seed"]
        }
        for scale in SCALES
    }
    # 判定已經算完；下面這些組換到「老師模型教」的位置再算一次，只留數字
    report_only = {
        name: {
            "gates": numbers_only(
                gates.four_gates(judged[name], judged[roles["labels"]], judged[roles["none"]])
            ),
            "minus_teacher": {scale: minus(scale, name, teacher) for scale in SCALES},
        }
        for name in SCORES
        if name in groups and name not in roles.values()
    }
    result = {
        "standard_commit": args.standard_commit,
        "student_changed": args.student_changed == "yes",
        "teacher_reopened": args.teacher_reopened == "yes",
        "verdict_scale": "q_align",
        "roles": roles,
        "verdict": verdict,
        "teacher_minus_other": diffs,
        "report_only": report_only,
        "metrics": {
            scale: {
                g: {"no_seed" if s is None else str(s): row for s, row in rows.items()}
                for g, rows in by_group.items()
            }
            for scale, by_group in metrics.items()
        },
        "clean_windows": {
            n: {"count": len(v["index"]), "total": v["total"], "injection_start_s": v["start"]}
            for n, v in clean.items()
        },
        "attack_windows": {n: int((label == k).sum()) for k, n in gates.CLASSES10.items()},
        "runs": files,
        "missing_side_group": [g for g in SCORES if g not in groups],
        "checked_against_eval_result": checked,
        "checked_against_scores_json": saved_sha_result(records),
        "inputs_sha256": {
            "eval_windows": [sha(d / "windows.npz") for d in dirs],
            "clean_windows": sha(args.clean),
            "groups": sha(args.groups),
        },
        "code_sha256": {"student_gates.py": sha(__file__), "gates.py": sha(gates.__file__)},
        "numpy": np.__version__,
    }
    text = json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    page = readme(result)
    args.out.mkdir(parents=True)
    (args.out / "result.json").write_text(text, encoding="utf-8")
    (args.out / "README.md").write_text(page, encoding="utf-8")
    print(roles_text(roles))
    for key, title in GATE_TITLES.items():
        print(f"{title}：{verdict[key]['verdict']}")
    print(f"可以定案：{verdict['can_finalize']}；可以說夠用：{yes(verdict['good_enough'])}")
    print(f"第三關甲：{verdict['gate3']['a']['verdict']}；乙：{verdict['gate3']['b']['verdict']}")
    print(f"{state_text(result)}。下一步：{verdict['next_step']['text']}")
    if verdict["next_step"]["if_refused"]:
        print(verdict["next_step"]["if_refused"])


GATE_TITLES = {"gate1": "第一關", "gate2": "第二關", "gate3": "第三關", "gate4": "第四關"}


def state_text(r):
    student = "已經改過一次" if r["student_changed"] else "還沒改過"
    teacher = "已經重開過" if r["teacher_reopened"] else "還沒重開過"
    return f"學生模型的做法{student}，老師模型{teacher}"


def roles_text(roles):
    return "；".join(f"{ROLES[k]}＝`{name}`" for k, name in roles.items())


def yes(x):
    return "是" if x else "否"


def table(head, rows):
    lines = [head, ["---"] * len(head), *rows]
    return ["| " + " | ".join(str(c) for c in row) + " |" for row in lines] + [""]


def ci_text(ci, digits=4, unit=""):
    return f"{ci['mean']:+.{digits}f}{unit} [{ci['low']:+.{digits}f}, {ci['high']:+.{digits}f}]"


def pp(ci):
    """比例的差改成百分點。"""
    return {k: 100 * ci[k] for k in ("mean", "low", "high")}


def readme(r):
    """照 result 的內容寫表格；判定只抄 result，不重算。"""
    v = r["verdict"]
    g1, g2, g3, g4 = (v[k] for k in GATE_TITLES)
    teacher, labels, none = (r["roles"][k] for k in ROLES)
    out = [
        "# 學生模型新考卷：四關判定",
        "",
        f"標準檔的提交編號：`{r['standard_commit']}`。判定用 `q_align`；`percentile` 只並列。",
        f"考這次的時候：**{state_text(r)}**。",
        f"四關比的三組：{roles_text(r['roles'])}。",
        "區間＝5 個配對差的平均 ± 2.776 × 標準差 ÷ √5。",
        "",
        *saved_sha_text(r["checked_against_scores_json"]),
    ]
    g3a, g3b = g3["a"], g3["b"]
    out += table(
        ["關", "比什麼", "結果", "判定"],
        [
            [
                "第一關",
                f"`{teacher}` 減 `{labels}`，10 類 AUROC",
                ci_text(g1["auroc10"], 5),
                f"**{g1['verdict']}**",
            ],
            [
                "第二關",
                f"`{teacher}` 減 `{none}`，10 類 AUROC；誤報 1% 時的偵測率（百分點）",
                f"{ci_text(g2['auroc10'], 5)}；{ci_text(pp(g2['tpr10_at_fpr1']), 3)}",
                f"**{g2['verdict']}**",
            ],
            [
                "第三關",
                f"甲：`{teacher}` 用原本門檻，五次加起來的誤報窗數；"
                f"乙：`{teacher}` 減 `{none}`，原本門檻的偵測率（百分點）",
                f"甲：共 {g3a['total']['sum']} 窗，上限 {g3a['total']['limit']}，每一檔見下表；"
                f"乙：{ci_text(pp(g3b['tpr10_own']), 3)}",
                f"甲 **{g3a['verdict']}**、乙 **{g3b['verdict']}** → **{g3['verdict']}**",
            ],
            [
                "第四關",
                f"`{teacher}` 減 `{labels}`，原本門檻的誤報率（百分點），只看平均",
                f"{ci_text(g4['fpr_pp'], 3)}；{fpr_text(r, (teacher, labels))}",
                f"**{g4['verdict']}**",
            ],
        ],
    )
    out += [
        f"- 可以定案：**{v['can_finalize']}**",
        f"- 可以說夠用（第一到第四關都過）：**{yes(v['good_enough'])}**",
        f"- 下一步：**{v['next_step']['text']}**",
        *(f"  - 要教授同意的例外：{x}" for x in v["next_step"]["exceptions"]),
        *(f"  - {x}" for x in [v["next_step"]["if_refused"]] if x),
        "",
        f"第三關甲：`{teacher}` 用原本門檻的誤報窗數（用五次加起來的判，不逐次判）：",
        "",
    ]
    per_seed = [sum(f["seeds"][i] for f in g3a["files"].values()) for i in range(len(SEEDS))]
    out += table(
        ["檔", "正常窗", *(f"種子 {s}" for s in SEEDS), "五次加起來", "上限", "超過了嗎"],
        [
            [f"`{n}`", CLEAN_COUNTS[n], *f["seeds"], f["sum"], f["limit"], yes(not f["ok"])]
            for n, f in g3a["files"].items()
        ]
        + [
            ["合計", CLEAN_TOTAL, *per_seed]
            + [g3a["total"]["sum"], g3a["total"]["limit"], yes(not g3a["total"]["ok"])]
        ],
    )
    for name, x in r["report_only"].items():
        out += report_only_section(r, name, x)
    if r["missing_side_group"]:
        out += [f"注意：沒有給並列的組 {'、'.join(r['missing_side_group'])}。", ""]
    if not r["checked_against_eval_result"]:
        out += ["注意：用了 `--no-eval-result`，沒有用打分紀錄核對每個 run 的組別和種子。", ""]
    for scale in SCALES:
        by_group = r["metrics"][scale]
        note = "判定用" if scale == r["verdict_scale"] else "並列，不影響判定"
        out += [f"## 各組的數字：`{scale}`（{note}）", ""]
        rows = []
        for g, seeds in by_group.items():
            for s, m in seeds.items():
                rows.append([f"`{g}`", "沒有種子" if s == "no_seed" else s, *levels(m)])
            if len(seeds) > 1:
                rows.append([f"`{g}`", "**平均**", *levels(mean_of(seeds.values()))])
        out += table(
            ["組", "種子", *(title for _, title, _ in LEVELS)],
            rows,
        )
        shown = [x for x in LEVELS if x[0] != "actual_fpr_at_fpr1"]
        out += [f"`{teacher}` 減其他組（同種子配對；AUROC 以外都是百分點）：", ""]
        out += table(
            ["組", *(title for _, title, _ in shown)],
            [
                [f"`{g}`", *(diff_text(d, key, is_rate) for key, _, is_rate in shown)]
                for g, d in r["teacher_minus_other"][scale].items()
            ],
        )
        names = list(by_group)
        out += ["每一檔用原本門檻的誤報率（各種子平均）：", ""]
        out += table(
            ["檔", "正常窗", *(f"`{g}`" for g in names)],
            [
                [
                    f"`{f}`",
                    c["count"],
                    *(
                        f"{100 * np.mean([m['fpr_own_by_file'][f] for m in x.values()]):.2f}%"
                        for x in by_group.values()
                    ),
                ]
                for f, c in r["clean_windows"].items()
            ],
        )
        out += ["每一類的 AUROC／誤報 1% 的偵測率／原本門檻的偵測率（各種子平均）：", ""]
        out += table(
            ["類", "攻擊窗", *(f"`{g}`" for g in names)],
            [
                [f"`{c}`", n, *(class_text(x.values(), c) for x in by_group.values())]
                for c, n in r["attack_windows"].items()
            ],
        )
    out += ["## 用了哪些 run", ""]
    out += table(
        ["組", "種子", "run", "分數檔 sha256"],
        [
            [f"`{x['group']}`", "沒有種子" if x["seed"] is None else x["seed"], f"`{k}`"]
            + [f"`{x['sha256'][:12]}`"]
            for k, x in r["runs"].items()
        ],
    )
    return "\n".join(out).rstrip("\n") + "\n"


def fpr_text(r, names):
    metrics = r["metrics"]["q_align"]
    return "、".join(f"`{g}` {100 * mean_of(metrics[g].values())['fpr_own']:.2f}%" for g in names)


def report_only_section(r, name, x):
    """不當角色的組：同樣四關的數字，和它減「老師模型教」的差。不寫過或沒過。"""
    g1, g2, g3, g4 = (x["gates"][k] for k in GATE_TITLES)
    teacher, labels, none = (r["roles"][k] for k in ROLES)
    files = "、".join(f"`{n}` {f['sum']}" for n, f in g3["a"]["files"].items())
    out = [f"## `{name}`：只報，不影響判定", "", f"把 `{name}` 放到 `{teacher}` 的位置：", ""]
    out += table(
        ["關", "比什麼", "數字"],
        [
            ["第一關", f"減 `{labels}`，10 類 AUROC", ci_text(g1["auroc10"], 5)],
            [
                "第二關",
                f"減 `{none}`，10 類 AUROC；誤報 1% 時的偵測率（百分點）",
                f"{ci_text(g2['auroc10'], 5)}；{ci_text(pp(g2['tpr10_at_fpr1']), 3)}",
            ],
            [
                "第三關甲",
                "原本門檻，五次加起來的誤報窗數",
                f"共 {g3['a']['total']['sum']}；{files}",
            ],
            [
                "第三關乙",
                f"減 `{none}`，原本門檻的偵測率（百分點）",
                ci_text(pp(g3["b"]["tpr10_own"]), 3),
            ],
            [
                "第四關",
                f"減 `{labels}`，原本門檻的誤報率（百分點）",
                f"{ci_text(g4['fpr_pp'], 3)}；{fpr_text(r, (name, labels))}",
            ],
        ],
    )
    out += [f"`{name}` 減 `{teacher}`（同種子配對；AUROC 以外都是百分點）：", ""]
    shown = [k for k in LEVELS if k[0] != "actual_fpr_at_fpr1"]
    return out + table(
        ["合併方法", *(title for _, title, _ in shown)],
        [
            [f"`{scale}`", *(diff_text(d, key, is_rate) for key, _, is_rate in shown)]
            for scale, d in x["minus_teacher"].items()
        ],
    )


LEVELS = (  # (指標, 表頭, 是不是比例)
    ("auroc10", "AUROC（10 類平均）", False),
    ("auroc_pooled", "AUROC（合起來）", False),
    ("tpr10_at_fpr1", "誤報 1% 的偵測率（10 類平均）", True),
    ("tpr_pooled_at_fpr1", "誤報 1% 的偵測率（合起來）", True),
    ("actual_fpr_at_fpr1", "誤報 1% 的實際誤報率", True),
    ("tpr10_own", "原本門檻的偵測率（10 類平均）", True),
    ("tpr_pooled_own", "原本門檻的偵測率（合起來）", True),
    ("fpr_own", "原本門檻的誤報率", True),
)


def mean_of(rows):
    rows = list(rows)
    return {k: float(np.mean([m[k] for m in rows])) for k, _, _ in LEVELS}


def levels(m):
    return [f"{100 * m[k]:.2f}%" if is_rate else f"{m[k]:.4f}" for k, _, is_rate in LEVELS]


def diff_text(d, key, is_rate):
    if key == "fpr_own":  # 這一項在 result.json 裡已經是百分點
        return ci_text(d["fpr_own_pp"], 2)
    return ci_text(pp(d[key]), 2) if is_rate else ci_text(d[key])


def class_text(rows, name):
    rows = [m["per_class"][name] for m in rows]
    auc, at1, own = (np.mean([x[k] for x in rows]) for k in ("auroc", "tpr_at_fpr1", "tpr_own"))
    return f"{auc:.4f}／{100 * at1:.1f}%／{100 * own:.1f}%"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ops = parser.add_subparsers(dest="op", required=True)
    w = ops.add_parser("windows", help="找出攻擊開始前的 1,321 個正常窗")
    w.add_argument("--raw", type=Path, required=True, help="ROAD 原始資料夾")
    w.add_argument("--cache", type=Path, help="讀好的訊息快取（frames-cache）；不給就讀原始檔")
    w.add_argument("--out", type=Path, required=True)
    j = ops.add_parser("judge", help="四關判定")
    j.add_argument(
        "--eval-dir",
        type=Path,
        nargs="+",
        required=True,
        help="打分資料夾，可以給好幾個（舊的、新的）",
    )
    j.add_argument("--clean", type=Path, required=True, help="windows 動作存的 npz")
    j.add_argument("--groups", type=Path, required=True, help="哪一組是哪幾個 run 的 JSON")
    j.add_argument("--standard-commit", required=True, help="標準檔的提交編號（40 碼）")
    j.add_argument(
        "--student-changed",
        choices=("yes", "no"),
        required=True,
        help="學生模型的做法改過一次了沒有（四關考過以後才換知識包，也算改過）",
    )
    j.add_argument(
        "--teacher-reopened",
        choices=("yes", "no"),
        required=True,
        help="老師模型重開過了沒有（程式或標籤有錯造成的重開不算）",
    )
    j.add_argument("--out", type=Path, required=True, help="輸出資料夾，不能已經存在")
    j.add_argument(
        "--no-eval-result",
        action="store_true",
        help="打分資料夾沒有 result.json 時才用；會寫進輸出",
    )
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        (run_windows if args.op == "windows" else run_judge)(args)
    except GateError as e:
        raise SystemExit(f"停止：{e}") from e


if __name__ == "__main__":
    main()
