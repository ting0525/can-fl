"""學生模型重考（2.3-18）：替 103 個模型打分，不算成績。

做法跟 ``student_rerun_eval.py run`` 一模一樣。

原本那支只收寫死的 321 個模型，而且會算、會印攻擊窗的成績，所以另外寫這支。載入模型、打分、切窗、
整段錄製都直接用原本的函式。輸出的 ``windows.npz`` 和 ``scores/<模型名>.npz`` 欄位也一樣，
``student_gates.py judge`` 可以同時讀舊的和新的資料夾。藏起一類的模型也存整段錄製的分數。

    PYTHONPATH=src python scripts/student_retest_eval.py \\
        --expect docs/steps/2.3-18-exam-models.txt --calibration <calibration.npz> \\
        --out <新資料夾> [--smoke]

- ``--expect``：要考的模型，一行一個，寫相對於 ``--base`` 的路徑。少一個、或 ``NEW_RUNS`` 裡多一個
  不在名單上的資料夾，都會停。分數的檔名把 ``/`` 換成 ``__``。
  正式考試的名單要跟 ``student_table_teacher.exam_models()`` 完全一樣，內容和順序都要。
- ``--base``：預設 ``student-road/runs``。每個模型的資料夾裡有 ``config.json``、``metrics.json``、
  ``step-<步數>.pt``。
- ``--old-lock``：12/19 正式考試的鎖定檔。用它確認打分程式、校準檔、窗的順序都跟那次一樣，
  而且舊模型的三個檔都沒變過。
- ``--smoke``：只用名單裡第一個已經有的模型，``test`` 的位置放模擬考的窗，不替任何考卷的窗打分。

開始前會檢查每個模型：名字、組別、種子、藏起來的類別要一致；挑存檔用的合併方法要是 percentile；
新模型的設定要跟同一組的舊模型一樣（見 ``check_settings``），訓練前記下的輸入檔
（``inputs/<模型名>.json``）要跟現在的一樣。

已經有的分數不覆蓋。中斷以後用同樣的指令再跑，會接著考還沒考的；模型、校準檔或程式有任何不同就停。
每個分數檔的 sha256 記在 ``scores.json``，接著考以前先核對，不一樣或沒有記錄就停。
``plan.json`` 在打分前寫好，記下每個模型是誰和 sha256；``result.json`` 內容一樣，全部打完分才寫。
兩個檔都沒有成績。

``--rules 2.3-22`` 是考前修訂以後的期末考：名單、每個模型是誰、怎麼核對都在 ``student_exam.py``，
打分的程式是同一份。挑中的存檔考一次，``--last`` 再考最後一步的存檔，兩次的 ``--out`` 要分開::

    PYTHONPATH=src:scripts python scripts/student_retest_eval.py --rules 2.3-22 [--last] \\
        --expect docs/steps/2.3-22-exam-models.txt --model-lock <student_exam.py lock 寫的檔> \\
        --calibration <calibration.npz> --out <新資料夾> [--smoke]
"""

import argparse
import functools
import hashlib
import json
import os
import sys
import time
from pathlib import Path, PurePosixPath

import numpy as np
import student_rerun_jobs as jobs
import student_table_teacher as tables_cli

SELECT_SCALE = "percentile"  # 挑存檔用的合併方法，三種教法都要一樣
NOT_RECORDED = "percentile（舊程式沒有記錄，那時只有這一種）"
OLD_LOCK = "student-rerun-20261219/test-20261219/lock.json"  # 相對於 --base
NEW_ROOT = "student-retest-20261228"
NEW_RUNS = f"{NEW_ROOT}/runs"  # 新練的 43 個都在這裡
OLD_STUDY = "student-fm-guided-20261129"
GPU = "RTX 4060 Ti"  # 2.3-18：新的跟舊的用同一種顯示卡
# 舊程式沒有記錄的欄位，和 fm_train 沒有另外指定時的值
DEFAULTS = {
    "shuffle_targets_seed": None,
    "local_fill": True,
    "pack_fill": False,
    "dense": False,
    "local_windows": 112613,
    "local_batches_per_pass": 3519,
}


def old_result(old_lock):
    """12/19 正式打分的輸出，在鎖定檔旁邊（2.3-17 的執行紀錄）。"""
    return old_lock.parent / "result"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---- 要考哪些模型（不用 torch） ----


def read_expected(path):
    lines = [x.strip() for x in path.read_text(encoding="utf-8").splitlines()]
    names = [x for x in lines if x and not x.startswith("#")]
    twice = sorted({n for n in names if names.count(n) > 1})
    if not names or twice:
        raise SystemExit(f"停止：{path} 是空的，或有重複的名字 {twice}")
    return names


def check_registered(names):
    """正式考試的名單要跟登記的完全一樣。"""
    want = tables_cli.exam_models()
    if names == want:
        return
    missing, extra = [n for n in want if n not in names], [n for n in names if n not in want]
    print(f"名單少了 {len(missing)} 個：{'、'.join(missing) or '沒有'}")
    print(f"名單多了 {len(extra)} 個：{'、'.join(extra) or '沒有'}")
    if not missing and not extra:
        i = next(i for i, (a, b) in enumerate(zip(names, want, strict=True)) if a != b)
        print(f"順序不一樣，從第 {i + 1} 個開始：名單是 {names[i]}，登記的是 {want[i]}")
    raise SystemExit("停止：--expect 的名單跟登記的不一樣")


def parse_name(run):
    """模型的資料夾名 → (組別, 種子, 藏起來的類別, 是不是兩張表教的)；不在對照表裡就是 None。"""
    return tables_cli.model_table().get(PurePosixPath(run).name)


def reference_of(group, family):
    """新模型的設定要跟誰一樣：同一組的舊模型，種子 0。"""
    stage, prefix = ("C2-loo", f"{family}-") if family else ("C1b", "")
    return f"{OLD_STUDY}/{stage}/{prefix}{group}-M-s0"


def check_settings(config, reference, seed, tables):
    """新模型跟舊模型不一樣的欄位。種子、提交編號不比；顯示卡另外檢查。"""
    skip = {"seed", "seeds", "commit", "gpu", "select_scale"}
    if tables:  # 知識包換成兩張表的分數；窗（pack_uid_sha256）還是要一樣
        skip |= {"pack", "pack_fm_sha256"}
    out = []
    for key in sorted((set(config) | set(reference)) - skip):
        if key not in config:
            out.append(f"{key}：這次沒有記錄")
        elif key in reference:
            if config[key] != reference[key]:
                out.append(f"{key}：這次 {config[key]}，舊的 {reference[key]}")
        elif key not in DEFAULTS:
            out.append(f"{key}：舊的沒有記錄，也不知道預設值")
        elif config[key] != DEFAULTS[key]:
            out.append(f"{key}：這次 {config[key]}，預設 {DEFAULTS[key]}")
    if config.get("seeds") != {"init": seed, "local_mask": seed + 10, "pack_order": seed + 30}:
        out.append(f"seeds：{config.get('seeds')} 不是照種子 {seed} 推出來的")
    if GPU not in str(config.get("gpu")):
        out.append(f"gpu：{config.get('gpu')}，登記的是 {GPU}")
    return out


def check_table_pack(base, config, family, digest):
    """兩張表教的模型，要真的用兩張表的知識包。"""
    out = []
    want = ("packs-two-tables", family or "all")
    if PurePosixPath(str(config.get("pack")).replace("\\", "/")).parts[-2:] != want:
        out.append(f"pack：{config.get('pack')} 不是 {'/'.join(want)}")
    table = base / NEW_ROOT / "two-tables.npz"
    if not table.is_file() or config.get("pack_fm_sha256") != digest(table):
        out.append(f"pack_fm_sha256：跟 {table.name} 的 sha256 不一樣，或沒有那個檔")
    return out


def check_inputs(base, name, config, calibration_sha256, digest):
    """訓練前記下的輸入檔要跟現在的一樣。回傳（紀錄檔的 sha256, 有什麼問題）。"""
    path = base / NEW_ROOT / "inputs" / f"{name}.json"
    if not path.is_file():
        return None, [f"沒有訓練前記下的 inputs/{name}.json"]
    record = read_json(path)
    if record.get("pack") != config.get("pack"):
        return None, [f"pack：訓練前記的是 {record.get('pack')}，設定檔是 {config.get('pack')}"]
    try:
        now = tables_cli.describe_inputs(name, record["pack"], base, digest)
    except (ValueError, KeyError, OSError) as e:
        return None, [f"輸入檔不對：{e}"]
    old, new = record.get("files", {}), now["files"]
    out = [f"輸入檔 {k} 跟訓練前不一樣" for k in sorted({*old, *new}) if old.get(k) != new.get(k)]
    if not out and record != now:
        out.append(f"inputs/{name}.json 的內容不對")
    if new["calibration"]["sha256"] != calibration_sha256:
        out.append("訓練用的校準檔跟 12/19 鎖定檔不一樣")
    return digest(path), out


def describe(base, run, locked, calibration_sha256, digest=sha):
    """一個模型 → (這個模型是誰, 有什麼問題)。不印也不回傳任何成績。

    ``locked``：12/19 鎖定檔裡的 {模型: 紀錄}；``calibration_sha256`` 也是那裡面的。
    ``digest`` 算 sha256，可以給記得結果的版本，很多模型共用的檔才不會重複讀。
    """
    path, is_new = base / run, run.startswith(f"{NEW_RUNS}/")
    parsed = parse_name(run)
    if parsed is None:
        return None, ["名字認不得"]
    absent = [f for f in ("config.json", "metrics.json") if not (path / f).is_file()]
    if absent:
        return None, [f"沒有 {'、'.join(absent)}（可能還沒練完）"]
    group, seed, family, tables = parsed
    config, metrics = read_json(path / "config.json"), read_json(path / "metrics.json")
    problems = []
    want = {"group": group, "size": "M", "seed": seed, "held_family": family}
    for key, value in want.items():
        if config[key] != value:
            problems.append(f"{key}：設定檔是 {config[key]}，照名字應該是 {value}")
    if config["smoke"] or len(config["commit"]) != 40:
        problems.append("是試跑，或沒有記錄程式的提交編號")
    scale = config.get("select_scale", None if is_new else NOT_RECORDED)
    if scale not in (SELECT_SCALE, NOT_RECORDED):
        problems.append(f"挑存檔用的是 {scale}，不是 {SELECT_SCALE}")
    # 跟 student_rerun_eval.freeze 同一條規則：重新挑一次存檔，要跟訓練時挑的一樣
    dev = metrics["development"]
    step = max(map(int, dev), key=lambda k: (dev[str(k)]["macro_auc"], -k))
    if step != metrics["selected_step"]:
        problems.append("選到的存檔不符合登記的規則")
    files = {
        "config_sha256": path / "config.json",
        "metrics_sha256": path / "metrics.json",
        "checkpoint_sha256": path / f"step-{step}.pt",
    }
    if not files["checkpoint_sha256"].is_file():
        return {"select_scale": scale}, [*problems, f"沒有 step-{step}.pt"]
    hashes = {key: sha(file) for key, file in files.items()}
    inputs_sha256 = None
    if is_new:
        reference = reference_of(group, family)
        file = base / reference / "config.json"
        if reference not in locked or not file.is_file():
            problems.append(f"找不到要比對的舊模型 {reference}")
        elif sha(file) != locked[reference]["config_sha256"]:
            problems.append(f"{reference} 的設定檔跟 12/19 鎖定檔不一樣")
        else:
            problems += check_settings(config, read_json(file), seed, tables)
        if tables:
            problems += check_table_pack(base, config, family, digest)
        inputs_sha256, wrong = check_inputs(base, path.name, config, calibration_sha256, digest)
        problems += wrong
    elif run not in locked:
        problems.append("是舊模型，但不在 12/19 的鎖定檔裡")
    else:
        problems += [f"{k}：跟 12/19 鎖定檔不一樣" for k in hashes if hashes[k] != locked[run][k]]
    info = {k: config[k] for k in ("group", "size", "seed", "held_family")}
    info |= {k: config.get(k) for k in ("gpu", "pack", "pack_fm_sha256")}
    info |= {"select_scale": scale, "step": step, "train_commit": config["commit"], **hashes}
    info["inputs_sha256"] = inputs_sha256
    return info, problems


def plan_runs(base, expected, locked, calibration_sha256, smoke=False):
    """印出要考的、少了的、多出來的；有任何不對就停。回傳 {模型: 是誰}。"""
    present = [n for n in expected if (base / n).is_dir()]
    missing = [n for n in expected if n not in present]
    folder = base / NEW_RUNS
    trained = sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []
    extra = [f"{NEW_RUNS}/{n}" for n in trained if f"{NEW_RUNS}/{n}" not in expected]
    chosen = present[:1] if smoke else present
    print(f"要考 {len(chosen)} 個模型：")
    runs, bad = {}, []
    once = functools.cache(sha)  # 同一個檔只算一次
    for name in chosen:
        info, problems = describe(base, name, locked, calibration_sha256, once)
        scale = (info or {}).get("select_scale")
        if problems:
            bad.append(name)
            print(f"  {name}：挑存檔用 {scale}；**不能考**：{'；'.join(problems)}")
        else:
            runs[name] = info
            print(
                f"  {name}：{info['group']}、種子 {info['seed']}、藏起 {info['held_family']}、"
                f"第 {info['step']} 步、挑存檔用 {scale}、知識包 {info['pack']}"
            )
    print(f"少了 {len(missing)} 個：{'、'.join(missing) or '沒有'}")
    print(f"不在名單上的 {len(extra)} 個：{'、'.join(extra) or '沒有'}", flush=True)
    if bad:
        raise SystemExit(f"停止：這些模型不能考 {bad}")
    if not runs:
        raise SystemExit("停止：沒有可以考的模型")
    if extra or (missing and not smoke):
        raise SystemExit("停止：模型要跟名單完全一樣，全部練完才一起考")
    return runs


# ---- 寫檔（不用 torch） ----


def write_json(path, value):
    """先寫到暫存檔再改名，中斷時不會留下半個檔。"""
    partial = path.with_name(f"{path.name}.partial")
    text = json.dumps(value, ensure_ascii=False, indent=1) + "\n"
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def score_file(name):
    return f"scores/{name.replace('/', '__')}.npz"


def start(out, plan, windows):
    """建立輸出資料夾，或確認要接著跑的是同一次考試。"""
    if (out / "result.json").exists():
        raise SystemExit(f"停止：{out} 已經考完了，不覆蓋")
    if not out.exists():
        (out / "scores").mkdir(parents=True)
        write_json(out / "plan.json", plan)
        save_new(out, "windows.npz", windows)
        return
    if not (out / "plan.json").is_file() or read_json(out / "plan.json") != plan:
        raise SystemExit(f"停止：{out} 是另一次考試的（模型、校準檔或程式不同），不覆蓋")
    if not (out / "windows.npz").is_file():
        save_new(out, "windows.npz", windows)
    with np.load(out / "windows.npz", allow_pickle=False) as old:
        same = set(old.files) == set(windows)
        same = same and all(np.array_equal(old[k], windows[k]) for k in windows)
    if not same:
        raise SystemExit(f"停止：{out / 'windows.npz'} 的窗跟這次不一樣")


def save_new(out, name, arrays, record=None):
    """先寫到暫存檔再改名，中斷時不會留下半個檔；已經有的不覆蓋。

    ``record(sha256)`` 在改名以前呼叫：有分數檔，就一定已經有它的記錄。
    """
    target = out / name
    if target.exists():
        raise SystemExit(f"停止：{target} 已經存在，不覆蓋")
    partial = out / "partial.npz"
    np.savez_compressed(partial, **arrays)
    if record:
        record(sha(partial))
    os.replace(partial, target)


def check_saved(out, runs):
    """接著考以前，核對已經有的分數檔。回傳 {模型: sha256}。"""
    path = out / "scores.json"
    records = read_json(path) if path.exists() else {}
    files = {score_file(n): n for n in runs}
    found = {f"scores/{p.name}" for p in (out / "scores").iterdir()}
    bad = [f"{f}：不是這次考試的檔" for f in sorted(found - set(files))]
    bad += [f"{n}：記錄裡有它，但不在這次的名單上" for n in sorted(set(records) - set(runs))]
    partial = out / "partial.npz"
    for file, name in files.items():
        if file in found:
            if name not in records:
                bad.append(f"{name}：有分數檔，但沒有記錄")
            elif sha(out / file) != records[name]:
                bad.append(f"{name}：分數檔跟記錄的不一樣")
        elif name in records:
            # 剛好在記錄和改名之間中斷：暫存檔就是那一個，把改名做完
            if partial.is_file() and sha(partial) == records[name]:
                os.replace(partial, out / file)
            else:
                bad.append(f"{name}：有記錄，但分數檔不見了")
    if bad:
        raise SystemExit(f"停止：已經有的分數對不上：{'；'.join(bad)}")
    return records


def score_all(out, plan, windows, score_one):
    """逐一打分、存檔。``score_one(模型名, 是誰)`` 回傳要存的陣列。"""
    start(out, plan, windows)
    records = check_saved(out, plan["runs"])
    t0 = time.time()
    for name, info in plan["runs"].items():
        if name in records:
            print(f"{name}：已經有分數，跳過", flush=True)
            continue

        def record(digest, name=name):
            records[name] = digest
            write_json(out / "scores.json", records)

        save_new(out, score_file(name), score_one(name, info), record)
        print(f"{name}：打完分，{time.time() - t0:.0f} 秒", flush=True)
    write_json(out / "result.json", plan)
    print(f"完成：{len(plan['runs'])} 個模型")


# ---- 讀窗、打分（要 torch 和主機上的資料） ----


def load_inputs(rr, calibration, lock, smoke):
    """跟 ``student_rerun_eval.run`` 一樣準備所有的窗。

    回傳 (windows.npz 的陣列, 要打分的窗, vocab)。
    """
    sft, data, fm_train = rr.sft, rr.data, rr.fm_train
    context = data.RoadWindows.load()
    for what, got, key in (
        ("窗的總表", context.hash, "window_table_hash"),
        ("原本考卷的窗", data.uid_digest(context.test), "test_uid_sha256"),
        ("模擬考的窗", data.uid_digest(context.dev), "dev_uid_sha256"),
    ):
        if got != lock[key]:
            raise SystemExit(f"停止：{what}跟 12/19 那次不一樣")
    vocab = np.asarray(read_json(sft.VOCAB_MANIFEST)["id_vocab"])
    cal, cal_raw = fm_train.load_windows(calibration, vocab, ("label", "recording_group"))
    if not np.all(cal_raw["label"] == 0):
        raise SystemExit("停止：校準窗要全部是正常窗")
    ha, hb = fm_train.calibration_halves(len(cal.ids))
    parts = {"dev": context.dev, "test": context.dev if smoke else context.test}
    table = context.table
    dyno = np.array([getattr(s, "dyno", False) is True for s in context.segments])
    label = {p: table["label"][ids] for p, ids in parts.items()}
    group = np.asarray(cal_raw["recording_group"])
    windows = {
        **{f"{p}_uid": ids for p, ids in parts.items()},
        **{f"{p}_label": label[p] for p in parts},
        **{f"{p}_recording": context.recordings[ids].astype(str) for p, ids in parts.items()},
        **{f"{p}_bench": (label[p] == 0) & dyno[table["seg"][ids]] for p, ids in parts.items()},
        "cal_a_recording": group[ha].astype(str),
        "cal_b_recording": group[hb].astype(str),
    }
    sets = {
        "cal_a": rr.Windows(*(x[ha] for x in cal)),
        "cal_b": rr.Windows(*(x[hb] for x in cal)),
        **{p: data.encode(context.raw(ids), vocab) for p, ids in parts.items()},
    }
    recs = sft.whole_recordings(context, vocab, skip_part="test" if smoke else None)
    sets |= {f"rec|{name}": rec["win"] for name, rec in recs.items()}
    return windows, sets, vocab


def scorer(rr, base, sets, vocab, device):
    """替一個模型打分的函式。跟模擬考（``student_mock_exam.score``）用同樣的兩個函式。

    每條訊息各一個的模型，``rr.load`` 照訓練紀錄的 ``dense`` 開分數頭，一窗的分數是最高 5 條平均。
    """

    def score_one(name, info):
        folder = base / info.get("run", name)  # 最後一步的存檔，名字後面多了 @last
        model, head, fill = rr.load(folder, info["step"], vocab, device)
        saved = {}
        for part, x in sets.items():
            values = rr.fm_train.score_windows(model, x, device, head, fill=fill)
            saved |= {f"{part}|{c}": v for c, v in values.items()}
        del model
        rr.torch.cuda.empty_cache()
        return saved

    return score_one


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base", type=Path, default=jobs.RUNS, help="預設 student-road/runs")
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--expect", type=Path, required=True, help="要考的模型，相對於 --base")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--old-lock", type=Path, help=f"預設是 --base 底下的 {OLD_LOCK}")
    parser.add_argument("--smoke", action="store_true", help="只用模擬考的窗跑一個模型")
    parser.add_argument("--rules", choices=("2.3-18", "2.3-22"), default="2.3-18")
    parser.add_argument("--last", action="store_true", help="2.3-22：改考最後一步的存檔")
    parser.add_argument("--model-lock", type=Path, help="2.3-22：student_exam.py lock 寫的鎖定檔")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    if args.out.resolve().is_relative_to((args.base / NEW_RUNS).resolve()):
        raise SystemExit(f"停止：--out 不能放在 {NEW_RUNS} 裡面")
    revised = args.rules == "2.3-22"
    if not revised and (args.last or args.model_lock):
        raise SystemExit("停止：--last 和 --model-lock 要跟 --rules 2.3-22 一起用")
    expected = read_expected(args.expect)
    if revised:
        import student_exam as exam  # 它會匯入這支程式，所以用到才匯入

        exam.check_list(expected)
    elif not args.smoke:
        check_registered(expected)
    old_lock = args.old_lock or args.base / OLD_LOCK
    lock = read_json(old_lock)
    if lock.get("partial", True) and not args.smoke:
        raise SystemExit(f"停止：{old_lock} 是試跑的鎖定檔（partial），只有 --smoke 可以用")
    locked = {r["run"]: r for r in lock["runs"]}
    more = {}
    if revised:
        who = (args.base, locked, lock["calibration_sha256"], sha(old_lock), old_result(old_lock))
        runs, more = exam.plan(*who, args.model_lock, last=args.last, smoke=args.smoke)
    else:
        runs = plan_runs(args.base, expected, locked, lock["calibration_sha256"], args.smoke)

    import student_rerun_eval as rr  # 會匯入 torch，所以放在模型清單檢查完以後

    rr.verify({**lock, "runs": []})  # 打分程式、校準檔、vocab、metadata 都要跟 12/19 一樣
    if sha(args.calibration) != lock["calibration_sha256"]:
        raise SystemExit("停止：校準檔跟 12/19 那次不一樣")
    plan = {
        "smoke": args.smoke,
        "runs": runs,
        "calibration_sha256": lock["calibration_sha256"],
        "old_lock_sha256": sha(old_lock),
        "script_sha256": sha(__file__),
        **more,
    }
    windows, sets, vocab = load_inputs(rr, args.calibration, lock, args.smoke)
    score_one = scorer(rr, args.base, sets, vocab, rr.torch.device("cuda"))
    score_all(args.out, plan, windows, score_one)


if __name__ == "__main__":
    main()
