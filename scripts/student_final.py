"""期末考前要補的 65 次訓練，和它們用的兩張表逐訊息知識包（2.3-22 第四、五節）。

    PYTHONPATH=src:scripts python scripts/student_final.py packs [--out <資料夾>]  # 7 份，CPU
    PYTHONPATH=src:scripts python scripts/student_final.py jobs [--smoke]          # 65 次訓練
    PYTHONPATH=src:scripts python scripts/student_final.py inputs --name <模型>     # 訓練前記檔

規則寫在 docs/steps/2.3-22-exam-revision.md，訓練以前就寫好。這支程式不打分、不算成績。

- ``T-S1+dense``：B1，兩張表替每條訊息打分，全部類型都教。
- ``T-S1+dense-held-<類別>``：B2 兩張表，藏起一類。
- ``S1+dense-held-<類別>``：B2 老師模型，藏起同一類。

``packs`` 只用 numpy：表用 2.3-18 數好的那一份，每條訊息的分數在校準窗 A 半對齊。

``packs`` 開始前先核對來源是不是原來的那一份（表、老師模型的知識包跟 12/28 記下的雜湊比；
老師模型每條訊息的分數跟原始的 ``message-nll-union.npz`` 逐條比），7 份都寫完才留下
``complete.json``。``inputs`` 沒看到它、或知識包跟它記的不一樣，就不讓訓練開始。
"""

import argparse
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import student_rerun_jobs as rr_jobs
import student_retest_eval as retest
import student_table_teacher as tables_cli

from canfl.student import tables

RUNS = rr_jobs.RUNS
ROOT = "student-final-20261231"
PACKS = RUNS / ROOT / "packs-two-tables-msg"
TRIAL = rr_jobs.HOME / "data/can-fl/demo-runs/student-final-smoke-20261231"
SEEDS = (0, 1, 2, 3, 4)
GROUP = "S1+dense"  # 訓練程式的組別，三種都一樣
TABLES, TEACHER = "tables", "teacher"  # 分數是誰給的
MSG = "fm_msg_nll.npz"
PACK_FILES = ("manifest.json", "windows.npz", MSG)  # fm_train 的 S1+dense 會讀的
COPIED = ("windows.npz", "labels.npz")
OLD_PACKS = tables_cli.PACKS  # 2.3-18 的整窗知識包：12/28 做的時候記下了表和來源知識包的雜湊
OLD_FILES = ("windows.npz", "labels.npz", "fm_scores.npz", "manifest.json")
UNION = "message-nll-union.npz"  # 老師模型每條訊息的分數，12/19 的知識包就是從這裡取的
DONE = "complete.json"  # 7 份都做完、都核對過才有
# 12/29 主判的模型（S1+dense 種子 0）訓練前記下的輸入：K/all 每條訊息的分數、shared、校準窗
ANCHOR = RUNS / "student-dense-20261229/inputs/S1+dense-M-s0.json"
TOP = 5
FORMULA = (
    "2.3-22-v1: o=-log((N(prev,cur)+1/nid)/(N(prev)+1)), v=any unseen byte value; "
    "Z=(x-q50)/max(q99-q50,1) on calibration half A; frame 1: Z(v), others: max(Z(o),Z(v))"
)


class FinalError(SystemExit):
    """輸入不對：停下來。"""


# ---- 知識包（只用 numpy） ----


def commit():
    """跟 ``canfl.teacher.run.commit`` 一樣（那個模組會匯入 torch，測試會比對）。"""

    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout

    try:
        head = git("rev-parse", "--short", "HEAD").strip()
        dirty = git("status", "--porcelain", "--untracked-files=no").strip()
        return head + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        f = Path(__file__).resolve().parents[1] / ".commit"
        return f.read_text(encoding="utf-8").strip() if f.exists() else "unknown"


def load_tables(table_path, calibration_path):
    """數好的表和校準窗 A 半的對齊。數量、校準檔有一個對不上就停。"""
    counted, _, meta = tables.load(table_path)
    tables_cli.check_counts({"windows": meta["windows"], **counted.summary()})
    calibration_sha = retest.sha(calibration_path)
    tables_cli.check_calibration(calibration_sha)
    if calibration_sha != meta["calibration_sha256"]:
        raise FinalError("停止：校準檔跟數兩張表時用的不一樣")
    cal, _ = tables_cli.load_calibration(calibration_path)
    half_a, _ = tables.calibration_halves(len(cal["window_uid"]))
    alignment = tables.calibrate_messages(counted, cal["can_id"][half_a], cal["data"][half_a])
    return counted, alignment, meta, calibration_sha


def source_files(source, table_path, calibration_path, shared):
    """做知識包和訓練會讀到的每一個來源檔。"""
    files = {"table": table_path, "calibration": calibration_path, "union": source / UNION}
    files |= {f"shared/{f}": shared / f for f in tables_cli.SHARED_FILES}
    for name in tables_cli.PACK_NAMES:
        files |= {f"{name}/{f}": source / name / f for f in (*OLD_FILES, MSG)}
    return files


def hash_all(files):
    try:
        return {k: retest.sha(p) for k, p in files.items()}
    except OSError as e:
        raise FinalError(f"停止：來源檔讀不到：{e!r}") from e


def check_old_records(found, old_packs, anchor):
    """來源要跟以前記下的一樣。缺記錄、缺欄位也停。

    - 12/28 做整窗知識包時記下的：表、7 份來源知識包的窗、標籤、窗分數、manifest。
    - 12/29 主判的模型訓練前記下的：``K/all`` 每條訊息的分數、shared、校準窗。
    """
    for name in tables_cli.PACK_NAMES:
        try:
            old = retest.read_json(old_packs / name / "manifest.json")
            want = {f: old["source_pack_sha256"][f] for f in OLD_FILES}
            old_table = old["table_sha256"]
        except (OSError, KeyError, TypeError) as e:
            raise FinalError(f"停止：{old_packs / name} 沒有 12/28 記下的雜湊：{e!r}") from e
        if found["table"] != old_table:
            raise FinalError("停止：兩張表跟 12/28 做整窗知識包時用的不一樣")
        wrong = [f for f in OLD_FILES if found[f"{name}/{f}"] != want[f]]
        if wrong:
            raise FinalError(f"停止：{name} 的 {'、'.join(wrong)} 跟 12/28 記下的不一樣")
    keys = {f"all/{MSG}": f"pack/{MSG}", "all/windows.npz": "pack/windows.npz"}
    keys |= {"calibration": "calibration"}
    keys |= {f"shared/{f}": f"shared/{f}" for f in tables_cli.SHARED_FILES}
    try:
        old = retest.read_json(anchor)["files"]
        want = {k: old[theirs]["sha256"] for k, theirs in keys.items()}
    except (OSError, KeyError, TypeError) as e:
        raise FinalError(f"停止：{anchor} 沒有 12/29 記下的雜湊：{e!r}") from e
    wrong = [k for k in keys if found[k] != want[k]]
    if wrong:
        raise FinalError(f"停止：{'、'.join(wrong)} 跟 12/29 主判的模型訓練前記下的不一樣")


def read_teacher_scores(folder, uids):
    """老師模型每條訊息的分數：欄位、窗的順序、形狀、數值。"""
    with np.load(folder / MSG, allow_pickle=False) as z:
        if set(z.files) != {"window_uid", "msg_nll"}:
            raise FinalError(f"停止：{folder / MSG} 的欄位不對")
        msg_uids, msg = z["window_uid"], z["msg_nll"]
    if not np.array_equal(msg_uids, uids):
        raise FinalError(f"停止：{folder / MSG} 的窗編號或順序跟 windows.npz 不一樣")
    if msg.shape != (len(uids), tables_cli.WINDOW) or msg.dtype != np.float32:
        raise FinalError(f"停止：{folder / MSG} 應該是 窗數 × 128 的 float32，卻是 {msg.shape}")
    if not np.isfinite(msg).all() or msg.min() == msg.max():
        raise FinalError(f"停止：{folder / MSG} 有 NaN、無限大，或全部一樣")
    return msg


def check_teacher_scores(folder, uids, msg, union, trusted):
    """跟原始的那一份逐條相同，算得回鎖住的窗分數；``K/all`` 裡也有的窗，還要跟它逐條相同。

    回傳：這一份有幾窗也在 ``K/all`` 裡（那一份的雜湊 12/29 就記下了）。
    """
    with np.load(folder / "fm_scores.npz", allow_pickle=False) as z:
        top5 = z["score_top5"]
    cached, nll = union
    position = {u: i for i, u in enumerate(cached.tolist())}
    try:
        rows = nll[[position[u] for u in uids.tolist()]].astype(np.float32)
    except KeyError as e:
        raise FinalError(f"停止：{folder} 有窗不在 {UNION} 裡：{e}") from e
    if not np.array_equal(rows, msg):
        raise FinalError(f"停止：{folder / MSG} 跟 {UNION} 取出來的不一樣")
    error = np.abs(np.sort(msg.astype(np.float64), 1)[:, -TOP:].mean(1) - top5).max()
    if not error <= 1e-5:
        raise FinalError(f"停止：{folder / MSG} 算不回 fm_scores.npz 的窗分數（差 {error}）")
    where = {u: i for i, u in enumerate(trusted[0].tolist())}
    both = [(i, where[u]) for i, u in enumerate(uids.tolist()) if u in where]
    mine, theirs = (np.array(x, dtype=int) for x in zip(*both, strict=True)) if both else ([], [])
    if len(both) and not np.array_equal(msg[mine], trusted[1][theirs]):
        raise FinalError(f"停止：{folder / MSG} 跟 K/all 裡同一個窗的分數不一樣")
    return len(both)


def make_packs(
    source, table_path, calibration_path, out, version, old_packs=None, anchor=None, shared=None
):
    old_packs = OLD_PACKS if old_packs is None else old_packs
    anchor = ANCHOR if anchor is None else anchor
    shared = rr_jobs.SHARED if shared is None else shared
    if out.exists():
        raise FinalError(f"停止：{out} 已經存在，不覆蓋")
    files = source_files(source, table_path, calibration_path, shared)
    before = hash_all(files)  # 先算雜湊，再讀、再查；全部查完再算一次，中間被換掉就停
    check_old_records(before, old_packs, anchor)
    counted, alignment, meta, calibration_sha = load_tables(table_path, calibration_path)
    table_sha = before["table"]
    try:
        with np.load(source / UNION, allow_pickle=False) as z:
            union = z["window_uid"], z["msg_nll"]
    except (OSError, KeyError) as e:
        raise FinalError(f"停止：讀不到 {source / UNION}：{e!r}") from e
    if union[1].shape != (len(union[0]), tables_cli.WINDOW) or len(set(union[0].tolist())) != len(
        union[0]
    ):
        raise FinalError(f"停止：{source / UNION} 的形狀不對，或窗編號重複")
    union_sha = before["union"]
    ready, trusted = [], None
    for name in tables_cli.PACK_NAMES:  # 7 份都檢查、都算好，才開始寫檔；all 排第一
        folder = source / name
        held = None if name == "all" else name
        manifest, uids, ids, payload, _ = tables_cli.read_pack(
            folder, held, meta["window_table_hash"]
        )
        teacher_msg = read_teacher_scores(folder, uids)
        if trusted is None:
            trusted = (uids, teacher_msg)
        in_all = check_teacher_scores(folder, uids, teacher_msg, union, trusted)
        try:
            msg = tables.message_scores(counted, alignment, ids, payload)
        except ValueError as e:
            raise FinalError(f"停止：{folder} 的分數不能拿來教：{e}") from e
        if msg.shape != (len(uids), tables_cli.WINDOW):
            raise FinalError(f"停止：{folder} 的分數形狀是 {msg.shape}，應該是 窗數 × 128")
        source_sha = {f: before[f"{name}/{f}"] for f in (*OLD_FILES, MSG)}
        ready.append((name, folder, manifest, uids, msg, source_sha, in_all))
    if hash_all(files) != before:
        raise FinalError("停止：檢查的時候來源檔被換掉了，什麼都沒寫")
    for name, folder, manifest, uids, msg, source_sha, in_all in ready:
        dest = out / name
        dest.mkdir(parents=True)
        for file in COPIED:
            shutil.copyfile(folder / file, dest / file)
            if retest.sha(dest / file) != source_sha[file]:
                raise FinalError(f"停止：{dest / file} 跟來源不一樣")
        tables_cli.save_npz(dest / MSG, window_uid=uids, msg_nll=msg)
        made = {
            **{k: manifest[k] for k in tables_cli.CARRIED if k in manifest},
            "score_source": "two tables (order and value), one score per message, no FM",
            # fm_train 會把 fm_sha256 記進訓練紀錄：它說的是分數從哪裡來，跟 2.3-18 的填法一樣
            "fm": tables_cli.NAME,
            "fm_sha256": table_sha,
            "table": str(table_path),
            "table_sha256": table_sha,
            "calibration": str(calibration_path),
            "calibration_sha256": calibration_sha,
            "alignment": asdict(alignment),
            "formula": FORMULA,
            "source_pack": str(folder),
            "source_pack_sha256": source_sha,
            "source_fm": manifest["fm"],
            "source_fm_sha256": manifest["fm_sha256"],
            "source_union": str(source / UNION),
            "source_union_sha256": union_sha,
            "old_record": str(old_packs / name / "manifest.json"),
            # 老師模型每條訊息的分數怎麼核對的：全部跟 union 逐條比過；其中這麼多窗還跟 K/all 比過
            "teacher_scores_also_in_all": in_all,
            "teacher_scores_union_only": len(uids) - in_all,
            "commit": version,
            "scores_sha256": retest.sha(dest / MSG),
            "score_min": float(msg.min()),
            "score_max": float(msg.max()),
            "score_mean": float(msg.mean(dtype=np.float64)),
            "score_std": float(msg.std(dtype=np.float64)),
            "bytes": {f: (dest / f).stat().st_size for f in ("windows.npz", MSG)},
        }
        tables_cli.write_json(dest / "manifest.json", made)
        numbers = " ".join(f"{k}={made[f'score_{k}']:.4f}" for k in ("min", "max", "mean", "std"))
        print(
            f"{name}：{len(uids)} 窗 {numbers}；老師模型的分數有 {in_all} 窗也在 all 裡", flush=True
        )
    done = {
        "commit": version,
        "table_sha256": table_sha,
        "calibration_sha256": calibration_sha,
        "source_union_sha256": union_sha,
        "shared_sha256": {f: before[f"shared/{f}"] for f in tables_cli.SHARED_FILES},
        "anchor": str(anchor),
        "packs": {
            name: {
                "held_family": None if name == "all" else name,
                "source_pack": str(folder),
                "manifest_sha256": retest.sha(out / name / "manifest.json"),
                "windows_sha256": source_sha["windows.npz"],
                "scores_sha256": retest.sha(out / name / MSG),
                "teacher_scores_sha256": source_sha[MSG],
                "teacher_manifest_sha256": source_sha["manifest.json"],
                "teacher_scores_also_in_all": in_all,
                "teacher_scores_union_only": len(uids) - in_all,
            }
            for name, folder, _, uids, _, source_sha, in_all in ready
        },
    }
    if hash_all(files) != before:
        raise FinalError(f"停止：寫檔的時候來源檔被換掉了；{out} 不能用（沒有 {DONE}）")
    tables_cli.write_json(out / DONE, done)  # 最後才寫：沒有這個檔，訓練不會開始
    print(f"{alignment}\n7 份都做完、都核對過：{out / DONE}")


def packs(args):
    make_packs(
        args.source, args.table, args.calibration, args.out, commit(), args.old_packs, args.anchor
    )


# ---- 訓練清單 ----


def names():
    """{名稱: (分數是誰給的, 藏起來的類別, 種子)}，共 65 個。"""
    out = {f"T-{GROUP}-M-s{s}": (TABLES, None, s) for s in SEEDS}
    for prefix, source in (("T-", TABLES), ("", TEACHER)):
        for s in SEEDS:
            for family in rr_jobs.FAMILIES:
                out[f"{prefix}{GROUP}-held-{family}-M-s{s}"] = (source, family, s)
    return out


def pack_path(source, family, base=RUNS):
    root = PACKS if source == TABLES else tables_cli.SOURCE_PACKS
    return base / root.relative_to(RUNS) / (family or "all")


def train_line(name, trial=False):
    source, family, seed = names()[name]
    root = TRIAL if trial else RUNS / ROOT
    record = f"{rr_jobs.env()} scripts/student_final.py inputs --name {name} --to {root / 'inputs'}"
    parts = [
        f"{rr_jobs.env()} -m canfl.student.fm_train",
        f"--group {GROUP} --size M --seed {seed} --schedule T",
        f"--shared {rr_jobs.SHARED} --calibration {rr_jobs.CALIBRATION}",
        f"--pack {pack_path(source, family)} --out {root / 'runs' / name}",
    ]
    if family:
        parts.append(f"--held-family {family}")
    parts.append("--select-scale percentile")
    if trial:
        parts.append("--smoke")
    return rr_jobs.line(name, f"{record} && {' '.join(parts)}")


def trial_names():
    """三種各一個：種子 0，藏起來的是第一類。"""
    held = f"{GROUP}-held-{rr_jobs.FAMILIES[0]}-M-s0"
    return [f"T-{GROUP}-M-s0", f"T-{held}", held]


def jobs(args):
    chosen = trial_names() if args.smoke else names()
    print("\n".join(train_line(n, args.smoke) for n in chosen))


# ---- 訓練前記檔 ----


def check_everything(base, digest, files):
    """65 次訓練共用的檢查：7 份知識包、配對的老師模型知識包、shared、校準窗，全部要跟
    ``complete.json`` 記下的一樣。少一份、多一份、任何一個檔不一樣、缺一個欄位，都停。"""
    folder = pack_path(TABLES, None, base).parent
    done = retest.read_json(folder / DONE)
    if set(done["packs"]) != set(tables_cli.PACK_NAMES):
        raise FinalError(f"停止：{DONE} 記的不是登記的 7 份知識包")
    for name in tables_cli.PACK_NAMES:
        family = None if name == "all" else name
        want, made_folder = done["packs"][name], folder / name
        teacher = pack_path(TEACHER, family, base)
        made = retest.read_json(made_folder / "manifest.json")
        teacher_made = retest.read_json(teacher / "manifest.json")
        if not want["held_family"] == made["held_family"] == teacher_made["held_family"] == family:
            raise FinalError(f"停止：{name} 的知識包不是藏起 {family} 的那一份")
        if Path(made["source_pack"]) != teacher or Path(want["source_pack"]) != teacher:
            raise FinalError(f"停止：{made_folder} 不是從 {teacher} 做的")
        same = [  # 每一列的值要全部一樣：實際的檔、complete.json、manifest
            (
                "兩張表的 manifest.json",
                digest(made_folder / "manifest.json"),
                want["manifest_sha256"],
            ),
            (
                "兩張表的分數",
                digest(made_folder / MSG),
                want["scores_sha256"],
                made["scores_sha256"],
            ),
            (
                "兩張表的窗",
                digest(made_folder / "windows.npz"),
                want["windows_sha256"],
                made["source_pack_sha256"]["windows.npz"],
            ),
            (
                "老師模型的窗",
                digest(teacher / "windows.npz"),
                want["windows_sha256"],
            ),
            (
                "老師模型的分數",
                digest(teacher / MSG),
                want["teacher_scores_sha256"],
                made["source_pack_sha256"][MSG],
            ),
            (
                "老師模型的 manifest.json",
                digest(teacher / "manifest.json"),
                want["teacher_manifest_sha256"],
                made["source_pack_sha256"]["manifest.json"],
            ),
        ]
        wrong = [what for what, *values in same if len(set(values)) != 1]
        if wrong:
            raise FinalError(f"停止：{name} 的 {'、'.join(wrong)} 跟做知識包時記下的不一樣")
    shared = {f"shared/{f}": done["shared_sha256"][f] for f in tables_cli.SHARED_FILES}
    shared["calibration"] = done["calibration_sha256"]
    wrong = [k for k, v in shared.items() if files[k]["sha256"] != v]
    if wrong:
        raise FinalError(f"停止：{'、'.join(wrong)} 跟做知識包時記下的不一樣")
    return done


def describe_inputs(name, base=RUNS, digest=retest.sha):
    """這一次訓練會讀的檔和 sha256。知識包要跟做的時候記下的一樣。"""
    source, family, seed = names()[name]
    shared = base / rr_jobs.SHARED.relative_to(RUNS)
    pack = pack_path(source, family, base)
    paths = {"calibration": base / rr_jobs.CALIBRATION.relative_to(RUNS)}
    paths |= {f"shared/{f}": shared / f for f in tables_cli.SHARED_FILES}
    paths |= {f"pack/{f}": pack / f for f in PACK_FILES}
    files = {k: {"path": str(p), "sha256": digest(p)} for k, p in paths.items()}
    done = check_everything(base, digest, files)["packs"][family or "all"]
    keys = {"windows.npz": "windows_sha256"}  # 這一次要讀的三個檔，再跟記下的比一次
    if source == TABLES:
        keys |= {"manifest.json": "manifest_sha256", MSG: "scores_sha256"}
    else:
        keys |= {"manifest.json": "teacher_manifest_sha256", MSG: "teacher_scores_sha256"}
    wrong = [f for f in PACK_FILES if files[f"pack/{f}"]["sha256"] != done[keys[f]]]
    if wrong:
        raise FinalError(f"停止：{pack} 的 {'、'.join(wrong)} 跟做知識包時記下的不一樣")
    return {
        "name": name,
        "group": GROUP,
        "score_source": source,
        "held_family": family,
        "seed": seed,
        "files": files,
    }


def inputs(args):
    if args.name not in names():
        raise FinalError(f"停止：{args.name} 不是登記的 {len(names())} 個模型")
    try:
        found = describe_inputs(args.name, RUNS)
    except (OSError, KeyError) as e:
        raise FinalError(f"停止：{args.name} 的輸入檔讀不到或缺欄位：{e!r}") from e
    tables_cli.check_calibration(found["files"]["calibration"]["sha256"])
    path = args.to / f"{args.name}.json"
    if path.exists():
        if retest.read_json(path) != found:
            raise FinalError(f"停止：{path} 記下的檔跟現在的不一樣")
        print(f"{args.name}：輸入檔沒有變", flush=True)
        return
    args.to.mkdir(parents=True, exist_ok=True)
    retest.write_json(path, found)
    print(f"{args.name}：記下 {path}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ops = parser.add_subparsers(dest="op", required=True)
    p = ops.add_parser("packs")
    p.add_argument("--source", type=Path, default=tables_cli.SOURCE_PACKS, help="7 份來源知識包")
    p.add_argument("--table", type=Path, default=tables_cli.TABLE, help="2.3-18 數好的兩張表")
    p.add_argument("--calibration", type=Path, default=rr_jobs.CALIBRATION)
    p.add_argument("--out", type=Path, default=PACKS)
    p.add_argument("--old-packs", type=Path, default=OLD_PACKS, help="2.3-18 的整窗知識包")
    p.add_argument("--anchor", type=Path, default=ANCHOR, help="12/29 主判模型訓練前記下的輸入")
    j = ops.add_parser("jobs")
    j.add_argument("--smoke", action="store_true", help="三種訓練各試跑 4 步")
    i = ops.add_parser("inputs")
    i.add_argument("--name", required=True)
    i.add_argument("--to", type=Path, default=RUNS / ROOT / "inputs")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    {"packs": packs, "jobs": jobs, "inputs": inputs}[args.op](args)


if __name__ == "__main__":
    main()
