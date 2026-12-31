"""學生模型定案以後的四件補充（2.3-24）：40 次訓練，和用現有分數整理的五張表。

    export PYTHONPATH=src:scripts
    python scripts/student_followup.py public                  # 丙的填空窗，只做一次，不用顯示卡
    python scripts/student_followup.py inputs --base <2.3-19 的分數> \\
        --base-last <2.3-19 最後一步的分數> --supp <2.3-23 的分數>     # 開跑前全部核對一次
    python scripts/student_followup.py jobs [--smoke]          # 40 次（試跑 3 次）的工作清單
    python scripts/student_followup.py inputs --name <模型>     # 每次訓練前記檔，工作清單會自己叫
    python scripts/student_followup.py seal --name <模型>       # 練完當場記權重，工作清單會自己叫
    python scripts/student_followup.py score --out <分數>       # 要顯示卡，只打模擬考
    python scripts/student_followup.py report --scores <分數> --base <…> --base-last <…> \\
        --supp <…> --out <結果>
    python scripts/student_followup.py tables --base <…> --supp <…> --out <結果> \\
        --exam <2.3-22 挑中存檔的分數> --clean <clean-windows.npz>

規則寫在 docs/steps/2.3-24-student-followup.md，訓練以前就寫好。

- 甲 ``S1-long``：只練填空，步數跟 ``S1+dense`` 一樣。5 次。
- 乙 ``S1+dense-refill-<類>``：藏起一類的知識包，放回那一類的一小批窗。6 類 × 5 次。
- 丙 ``S1+dense-public``：填空只用老師模型的 28,909 個公開正常訓練窗。5 次。
- 丁 ``tables``：只讀已經存下來的分數檔，不載入模型、不打分；沒有存的寫「沒有存」。

沿用的舊模型、舊分數，要跟兩份更早的紀錄一樣：2.3-23 的報表、2.3-22 的 ``model-lock.json``。這兩個檔
自己的 sha256 寫在登記文件裡。乙的「完全沒放回」只有挑出來的存檔打過分，最後一步的由 ``score`` 補。

新練的模型只在模擬考打分。``score`` 的輸出只能放在這一步自己的資料夾；``report`` 收到的分數檔裡有
考卷的窗就停。只有 ``tables`` 會讀期末考的分數檔，而且只讀。
"""

import argparse
import functools
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import student_exam as exam_cli
import student_final as final
import student_gates as sg
import student_lead as lead
import student_mock_exam as mock
import student_rerun_jobs as rr_jobs
import student_retest_eval as retest
import student_supplement as supp
import student_table_teacher as tables_cli
import student_teacher_compare as compare

from canfl.student import gates as G
from canfl.student import tables as two_tables

RUNS = rr_jobs.RUNS
ROOT = "student-followup-20270101"
TRIAL = rr_jobs.HOME / "data/can-fl/demo-runs/student-followup-smoke-20270101"
PUBLIC = RUNS / ROOT / "public-normal"  # 丙的填空窗
SEEDS = G.SEEDS
FAMILIES = rr_jobs.FAMILIES
FULL, NONE, LABELS = "S1+dense", "S1", "C"
LONG, REFILL, CLOUD = "S1-long", "S1+dense-refill", "S1+dense-public"
PARTS = {LONG: "甲", REFILL: "乙", CLOUD: "丙"}
LAST = "@last"  # 最後一步的存檔，名字後面都有這個
SELECTED = "挑出來的存檔"
NOT_SAVED = "沒有存"

# 更早的紀錄。檔案自己的 sha256 寫在登記文件裡（2.3-23、2.3-22 的執行紀錄和結果）
SUPP_REPORT = RUNS / supp.ROOT / "report/result.json"
SUPP_REPORT_SHA = "552db9383c01c46790cd46709436d2ea0fa1bebe07a8b6666b2ca1fa3a6d7f0c"
MODEL_LOCK = RUNS / final.ROOT / "model-lock.json"
MODEL_LOCK_SHA = "69602564aa86a92a991118723b5cc5eaccf52148754a02b5798927975f970452"
JUDGE = RUNS / final.ROOT / "judge/result.json"
JUDGE_SHA = "817fcfbbd87c61afe4efe15376cb1a77dfcdb6064937fda5d3701ff91df3a93a"

# 登記的數字。跟 fm_train 一樣（測試會比對）；那個模組會匯入 torch，所以這裡另外寫
REFILL_WINDOWS = {
    "accelerator": 79,
    "correlated_signal": 45,
    "fuzzing": 3,
    "max_speedometer": 141,
    "reverse_light_off": 40,
    "reverse_light_on": 47,
}
ATTACK_SHARE, ATTACK_SEED = 0.05, 2315
PACK_WINDOWS = 8192
PUBLIC_WINDOWS = tables_cli.EXPECTED["windows"]  # 28,909
BATCH = 32
REFILL_FIELDS = (
    "pack_refill",
    "pack_refill_pack_uid_sha256",
    "pack_refill_windows",
    "pack_refill_uid_sha256",
    "pack_removed_uid_sha256",
    "pack_windows",
    "pack_used_uid_sha256",
)
FILL_FIELDS = (
    "fill_source",
    "fill_path",
    "fill_windows",
    "fill_uid_sha256",
    "fill_batches_per_pass",
)
FILL_TERM = {LONG: "local_mlm", REFILL: "local_mlm", CLOUD: "public_mlm"}  # 填空的損失
HASHES = ("config_sha256", "metrics_sha256", "checkpoint_sha256")
SCORE_TERM = "fm_score_msg"  # 從 score_from_step 那一步才有
FILL_ONLY = (NONE, LONG)  # 沒有分數頭的組：分數檔只能有填空，其他的兩種都要有

# 同種子的舊模型，訓練前記下的檔一定要有這些（丙不讀本地窗）
PACK_KEYS = tuple(f"pack/{f}" for f in final.PACK_FILES)
OLD_KEYS = {
    LONG: ("calibration", *(f"shared/{f}" for f in tables_cli.SHARED_FILES)),
    REFILL: ("calibration", *(f"shared/{f}" for f in tables_cli.SHARED_FILES), *PACK_KEYS),
    CLOUD: ("calibration", "shared/manifest.json", "shared/dev.npz", *PACK_KEYS),
}

# 判定的說法：（區間下限 > 0, 區間包含 0, 區間上限 < 0），照登記的三張表
WORDS = {
    "甲": (
        "多練填空不能解釋這個進步",
        "分不出來：不能把進步歸給老師模型的分數",
        "多練填空就夠，老師模型的分數沒有幫助",
    ),
    "乙": (
        "放回少量無標籤資料以後，被藏那一類的偵測率變好",
        "分不出來：沒有證據支持更新有用，寫成限制",
        "放回以後反而變差",
    ),
    "丙": (
        "車上的資料讓偵測率變好",
        "在 ROAD 這一台車上看不出差別（不是證明一樣好）",
        "只在雲端練比較好",
    ),
}
SIDES = ("區間下限 > 0", "區間包含 0", "區間上限 < 0")
KEYS = supp.KEYS
MAIN = "tpr10_at_fpr1"  # 甲、丙的主要指標
FAMILY_KEYS = {  # 乙：被藏那一類的指標（注入和偽裝各算再平均）；誤報是整個模型的
    "tpr_at_fpr1": ("被藏那一類，誤報 1% 時的偵測率", True),
    "tpr_own": ("被藏那一類，偵測率（原門檻）", True),
    "auroc": ("被藏那一類，AUROC", False),
    "fpr_own": ("攻擊開始前誤報", True),
}
FAMILY_MAIN = "tpr_at_fpr1"
CLASS_KEYS = {"tpr_at_fpr1": True, "tpr_own": True, "auroc": False}


class FollowupError(SystemExit):
    """輸入不對：停下來，不給數字。"""


def stopped(problems):
    """很多個問題一起說；太多就只列前 20 個。"""
    more = [f"還有 {len(problems) - 20} 個問題沒有列"] if len(problems) > 20 else []
    return FollowupError("停止：\n" + "\n".join([*problems[:20], *more]))


class NotSaved(Exception):
    """丁要的分數檔沒有存。不補算，表裡寫「沒有存」。"""


# ---- 訓練清單 ----


def names():
    """{名稱: (哪一種, 藏起來的類別, 種子)}，共 40 個。"""
    out = {f"{LONG}-M-s{s}": (LONG, None, s) for s in SEEDS}
    out |= {f"{REFILL}-{f}-M-s{s}": (REFILL, f, s) for s in SEEDS for f in FAMILIES}
    return out | {f"{CLOUD}-M-s{s}": (CLOUD, None, s) for s in SEEDS}


def held_pack(family, base=RUNS):
    """老師模型打分的知識包；``family`` 是 None 就是全部類型的那一份。"""
    return final.pack_path(final.TEACHER, family, base)


def train_line(name, trial=False):
    kind, family, seed = names()[name]
    root = TRIAL if trial else RUNS / ROOT
    program = f"{rr_jobs.env()} scripts/student_followup.py"
    record = f"{program} inputs --name {name} --to {root}/inputs"
    seal_it = f"{program} seal --name {name}{' --smoke' if trial else ''}"
    parts = [
        f"{rr_jobs.env()} -m canfl.student.fm_train",
        f"--group {LONG if kind == LONG else FULL} --size M --seed {seed} --schedule T",
        f"--shared {rr_jobs.SHARED} --calibration {rr_jobs.CALIBRATION}",
        f"--out {root}/runs/{name}",
    ]
    if kind != LONG:
        parts.append(f"--pack {held_pack(family)}")
    if kind == REFILL:
        parts.append(f"--held-family {family} --pack-refill {held_pack(None)}")
    if kind == CLOUD:
        parts.append(f"--fill-source public --public-windows {PUBLIC}")
    parts.append("--select-scale percentile")
    if trial:
        parts.append("--smoke")
    return rr_jobs.line(name, f"{record} && {' '.join(parts)} && {seal_it}")


def trial_names():
    """三種各試跑一次，都用種子 0。"""
    return [f"{LONG}-M-s0", f"{REFILL}-{FAMILIES[0]}-M-s0", f"{CLOUD}-M-s0"]


def jobs(args):
    chosen = trial_names() if args.smoke else names()
    print("\n".join(train_line(n, args.smoke) for n in chosen))


# ---- 丙的填空窗 ----


def teacher_windows(base, digest=retest.sha):
    """老師模型的 28,909 個訓練窗，12/28 數兩張表的時候記下的：窗數、編號雜湊、窗總表雜湊。"""
    path = base / tables_cli.TABLE.relative_to(RUNS)
    made = base / tables_cli.PACKS.relative_to(RUNS) / "all/manifest.json"
    if digest(path) != retest.read_json(made)["table_sha256"]:
        raise FollowupError(f"停止：{path} 跟 12/28 記下的不一樣")
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
    if meta["windows"] != PUBLIC_WINDOWS:
        raise FollowupError(f"停止：老師模型的訓練窗是 {meta['windows']}，不是 {PUBLIC_WINDOWS}")
    return meta


def make_public(context, base, out, version):
    """從 ROAD 取出老師模型的公開正常訓練窗，存成跟 ``local.npz`` 一樣的格式。

    訓練照檔案裡的順序一批一批拿，所以跟本地窗一樣先打散（同一個種子）。
    """
    if out.exists():
        raise FollowupError(f"停止：{out} 已經存在，不覆蓋")
    known = teacher_windows(base)
    shared = retest.read_json(base / rr_jobs.SHARED.relative_to(RUNS) / "manifest.json")
    if not context.hash == known["window_table_hash"] == shared["window_table_hash"]:
        raise FollowupError("停止：ROAD 的窗總表跟以前記下的不一樣")
    ids = np.flatnonzero(context.public_normal)
    if len(ids) != PUBLIC_WINDOWS or two_tables.digest(ids) != known["window_uid_sha256"]:
        raise FollowupError(f"停止：找到 {len(ids)} 個公開正常窗，跟老師模型的訓練窗不一樣")
    if context.vocab().tolist() != shared["id_vocab"]:
        raise FollowupError("停止：ID 清單跟 shared 的不一樣")
    context.validate_training(ids, "public")
    order = np.random.default_rng(shared["local_seed"]).permutation(ids)
    out.mkdir(parents=True)
    tables_cli.save_npz(out / "windows.npz", **context.raw(order))
    recordings, counts = np.unique(context.recordings[order], return_counts=True)
    made = {
        "source": "public_normal",
        "commit": version,
        "window_table_hash": context.hash,
        "id_vocab": shared["id_vocab"],
        "windows": len(order),
        "order_seed": shared["local_seed"],
        "window_uid_sha256": two_tables.digest(order),
        "sorted_uid_sha256": two_tables.digest(ids),
        "windows_sha256": retest.sha(out / "windows.npz"),
        "recordings": dict(zip(recordings.tolist(), counts.tolist(), strict=True)),
    }
    tables_cli.write_json(out / "manifest.json", made)  # 最後才寫：沒有這個檔，訓練不會開始
    print(f"寫好 {out}：{len(order):,} 窗", flush=True)


def public(args):
    from canfl.student import data  # 會匯入 torch

    make_public(data.RoadWindows.load(), RUNS, args.out, final.commit())


# ---- 訓練前記檔（只用 numpy） ----


def read_pack_index(folder):
    """一份知識包：manifest、窗編號、哪些是攻擊、哪一類、錄製組。彼此對不上就停。"""
    made = retest.read_json(folder / "manifest.json")
    with np.load(folder / "windows.npz", allow_pickle=False) as z:
        uids = z["window_uid"]
    with np.load(folder / "labels.npz", allow_pickle=False) as z:
        labels = {k: z[k] for k in ("window_uid", "is_attack", "family", "recording_group")}
    if two_tables.digest(uids) != made["window_uid_sha256"] or not np.array_equal(
        uids, labels["window_uid"]
    ):
        raise FollowupError(f"停止：{folder} 的窗跟它的 manifest 或 labels.npz 不一樣")
    if len(uids) != PACK_WINDOWS:
        raise FollowupError(f"停止：{folder} 有 {len(uids)} 窗，應該是 {PACK_WINDOWS}")
    return made, uids, labels | {"is_attack": labels["is_attack"].astype(bool)}


def refill_plan(held, everything, family, folder):
    """放回哪些、拿掉哪些，照登記的規則自己算一次。回傳訓練紀錄裡應該看到的欄位。

    ``held``、``everything``：``read_pack_index`` 的結果；``folder``：全部類型那一份的位置。
    """
    (made, uids, _), (all_made, all_uids, labels) = held, everything
    if made["held_family"] != family or all_made["held_family"] is not None:
        raise FollowupError(f"停止：不是藏起 {family} 的知識包，或不是全部類型的那一份")
    if made["fm_sha256"] != all_made["fm_sha256"]:
        raise FollowupError("停止：兩份知識包的分數不是同一個老師模型打的")
    if made["window_table_hash"] != all_made["window_table_hash"]:
        raise FollowupError("停止：兩份知識包的窗總表不一樣")
    attack = labels["is_attack"]
    normals, attacks = int((~attack).sum()), np.flatnonzero(attack)
    count = round(normals * ATTACK_SHARE / (1 - ATTACK_SHARE))
    kept = np.random.default_rng(ATTACK_SEED).choice(attacks, count, replace=False)
    back = np.sort(all_uids[kept[labels["family"][kept].astype(str) == family]])
    if len(back) != REFILL_WINDOWS[family]:
        raise FollowupError(
            f"停止：{family} 要放回 {len(back)} 窗，登記的是 {REFILL_WINDOWS[family]}"
        )
    if np.intersect1d(back, uids).size:
        raise FollowupError(f"停止：要放回的窗已經在藏起 {family} 的知識包裡")
    added = np.setdiff1d(uids, all_uids)  # 由小到大
    if len(added) < len(back):
        raise FollowupError(f"停止：補進來的窗只有 {len(added)} 個，不夠換 {len(back)} 個")
    removed = added[: len(back)]
    used = np.union1d(np.setdiff1d(uids, removed), back)
    return {
        "pack_refill": str(folder),
        "pack_refill_pack_uid_sha256": all_made["window_uid_sha256"],
        "pack_refill_windows": len(back),
        "pack_refill_uid_sha256": two_tables.digest(back),
        "pack_removed_uid_sha256": two_tables.digest(removed),
        "pack_windows": len(used),
        "pack_used_uid_sha256": two_tables.digest(used),
    }


def check_overlap(packs, dev, more_uids=()):
    """知識包（和丙的填空窗）跟模擬考沒有共用的窗。

    模擬考的 1,760 窗比窗編號和攻擊的錄製組；攻擊開始前的 1,508 窗沒有編號，比錄製檔的名字。
    """
    used = np.concatenate([np.asarray(more_uids, np.int64), *(uids for _, uids, _ in packs)])
    same = np.intersect1d(used, dev["window_uid"])
    if same.size:
        raise FollowupError(f"停止：訓練用的窗有 {same.size} 個也在模擬考裡")
    exam_groups = set(dev["recording_group"][dev["label"] > 0].astype(str))
    files = {x for n in mock.CLEAN for x in (n, n.removesuffix("_masquerade"))}
    for made, _, labels in packs:
        groups = set(labels["recording_group"][labels["is_attack"]].astype(str))
        both = (groups & exam_groups) | (set(made["recordings"]) & files)
        if both:
            raise FollowupError(f"停止：知識包和模擬考有同一個錄製檔，{sorted(both)}")
    return {"checked_windows": len(np.unique(used)), "mock_windows": len(dev["label"]), "shared": 0}


def old_record(base, kind, family, seed):
    """同種子的舊模型訓練前記下的檔：甲、丙比 2.3-19 的 ``S1+dense``，乙比 2.3-22 藏起一類的。"""
    if kind == REFILL:
        path = base / final.ROOT / "inputs" / f"{FULL}-held-{family}-M-s{seed}.json"
    else:
        path = base / mock.NEW_ROOT / "inputs" / f"{FULL}-M-s{seed}.json"
    return retest.read_json(path)["files"]


def compare_files(files, old, what, need):
    """``need`` 的每一個檔，舊紀錄都要有，而且一樣。舊紀錄少一個就停，不能當成不用比。"""
    absent = [k for k in need if k not in files or not (old.get(k) or {}).get("sha256")]
    if absent:
        raise FollowupError(f"停止：{what} 訓練前記下的檔少了 {'、'.join(absent)}，沒辦法比")
    wrong = [k for k in need if files[k]["sha256"] != old[k]["sha256"]]
    if wrong:
        raise FollowupError(f"停止：{'、'.join(wrong)} 跟 {what} 訓練前記下的不一樣")


def describe_inputs(name, base=RUNS, digest=retest.sha):
    """這一次訓練會讀的檔和 sha256，要跟同種子的舊模型記下的一樣；加上預期的放回、填空內容。"""
    kind, family, seed = names()[name]
    shared, everything = base / rr_jobs.SHARED.relative_to(RUNS), held_pack(None, base)
    paths = {"calibration": base / rr_jobs.CALIBRATION.relative_to(RUNS)}
    # 丙不讀本地窗
    paths |= {
        f"shared/{f}": shared / f
        for f in tables_cli.SHARED_FILES
        if kind != CLOUD or f != "local.npz"
    }
    if kind != LONG:
        files = (*final.PACK_FILES, "labels.npz")
        paths |= {f"pack/{f}": held_pack(family, base) / f for f in files}
    if kind == REFILL:
        paths |= {f"all/{f}": everything / f for f in (*final.PACK_FILES, "labels.npz")}
    fill = base / PUBLIC.relative_to(RUNS)
    if kind == CLOUD:
        paths |= {f"public/{f}": fill / f for f in ("manifest.json", "windows.npz")}
    files = {k: {"path": str(p), "sha256": digest(p)} for k, p in paths.items()}
    compare_files(files, old_record(base, kind, family, seed), "同種子的舊模型", OLD_KEYS[kind])
    found = {"name": name, "group": kind, "held_family": family, "seed": seed, "files": files}
    if kind == LONG:
        return found
    # 舊模型沒有讀 labels.npz，上面沒有比；它的雜湊 12/28 做兩張表的知識包時記下了
    packs = {"pack": family or "all"} | ({"all": "all"} if kind == REFILL else {})
    for key, pack in packs.items():
        made = base / tables_cli.PACKS.relative_to(RUNS) / pack / "manifest.json"
        if files[f"{key}/labels.npz"]["sha256"] != retest.read_json(made)["source_pack_sha256"].get(
            "labels.npz"
        ):
            raise FollowupError(f"停止：{pack} 的 labels.npz 跟 12/28 記下的不一樣")
    with np.load(shared / "dev.npz", allow_pickle=False) as z:
        dev = {k: z[k] for k in ("window_uid", "label", "recording_group")}
    mine = read_pack_index(held_pack(family, base))
    if kind == REFILL:
        theirs = {k.replace("all/", "pack/"): v for k, v in files.items() if k.startswith("all/")}
        plain = old_record(base, CLOUD, None, seed)
        compare_files(theirs, plain, f"2.3-19 的 {FULL}", PACK_KEYS)
        whole = read_pack_index(everything)
        found["refill"] = refill_plan(mine, whole, family, everything)
        found["overlap"] = check_overlap([mine, whole], dev)
        return found
    known = teacher_windows(base, digest)
    made = retest.read_json(fill / "manifest.json")
    with np.load(fill / "windows.npz", allow_pickle=False) as z:
        uids = z["window_uid"]
    if (
        made["source"] != "public_normal"
        or made["windows_sha256"] != files["public/windows.npz"]["sha256"]
        or made["window_table_hash"] != known["window_table_hash"]
        or len(uids) != PUBLIC_WINDOWS
        or made["window_uid_sha256"] != two_tables.digest(uids)
        or two_tables.digest(np.sort(uids)) != known["window_uid_sha256"]
    ):
        raise FollowupError(f"停止：{fill} 不是老師模型的那 {PUBLIC_WINDOWS:,} 個訓練窗")
    found["fill"] = {
        "fill_source": "public",
        "fill_path": str(fill),
        "fill_windows": len(uids),
        "fill_uid_sha256": made["window_uid_sha256"],
        "fill_batches_per_pass": len(uids) // BATCH,
    }
    found["overlap"] = check_overlap([mine], dev, uids)
    return found


def read_inputs(name, base, digest):
    try:
        return describe_inputs(name, base, digest)
    except (OSError, KeyError, ValueError) as e:
        raise FollowupError(f"停止：{name} 的輸入檔讀不到或缺欄位：{e!r}") from e


def write_once(path, found):
    """記下來；已經記過的要一樣。"""
    if path.exists():
        if retest.read_json(path) != found:
            raise FollowupError(f"停止：{path} 記下的跟現在的不一樣")
        print(f"{path.stem}：跟上次記的一樣", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    retest.write_json(path, found)
    print(f"{path.stem}：記下 {path}", flush=True)


def held_names():
    """{(類別, 種子): 2.3-22 的模型名稱}，乙的「完全沒放回」。"""
    return {
        (family, seed): n
        for n, (source, family, seed) in final.names().items()
        if source == final.TEACHER and family
    }


def old_models():
    """要沿用的 50 個：[(哪個資料夾, 模型資料夾, 是不是最後一步, 組別, 藏起來的類別, 種子)]。

    2.3-19 的 ``S1+dense``、``S1`` 挑出來的和最後一步的，2.3-22 藏起一類的 ``S1+dense`` 挑出來的。
    """
    rows = [
        (key, mock.run_path(g, s), is_last, g, None, s)
        for key, is_last in (("base", False), ("base_last", True))
        for g in (FULL, NONE)
        for s in SEEDS
    ]
    return rows + [
        ("supp", f"{final.ROOT}/runs/{n}", False, FULL, f, s) for (f, s), n in held_names().items()
    ]


def read_record(path, want, what):
    """以前寫下的紀錄；檔案自己的 sha256 要等於登記文件寫的。"""
    if not path.is_file():
        raise FollowupError(f"停止：找不到 {path}（{what}）")
    if retest.sha(path) != want:
        raise FollowupError(f"停止：{path} 的 sha256 不是登記文件寫的那一個（{what}）")
    return retest.read_json(path)


def read_lock(path):
    """2.3-22 考試前寫的模型鎖定檔。``student_exam.read_model_lock`` 會連程式有沒有換過一起查，
    訓練程式後來加了選項，所以這裡只讀內容。"""
    return read_record(path, MODEL_LOCK_SHA, "2.3-22 的模型鎖定檔")


def lock_row(lock, run, last=False):
    """鎖定檔記的一個存檔 →（步數、三個檔的 sha256 等等, 當時核對權重的紀錄）。"""
    name = f"{run}{LAST}" if last else run
    rows = lock[exam_cli.FINAL_STEP] if last else {**lock["reused"], **lock[exam_cli.SELECTED]}
    if name not in rows or name not in lock["weights"]["models"]:
        raise FollowupError(f"停止：2.3-22 的模型鎖定檔沒有 {name}")
    return rows[name], lock["weights"]["models"][name]


def components(group):
    return ("fill",) if group in FILL_ONLY else ("fill", "head")


def check_components(z, group, where):
    """只練填空的只能有填空，其他的填空和分數頭都要有；多一個、少一個、窗數不同、不是數字都算錯。"""
    parts = ("cal_a", "cal_b", "dev", *(f"rec|{n}" for n in mock.CLEAN))
    want = {f"{p}|{c}" for p in parts for c in components(group)}
    if set(z) != want:
        extra, less = sorted(set(z) - want), sorted(want - set(z))
        return [f"{where}（{group}）：多了 {extra or '沒有'}，少了 {less or '沒有'}"]
    bad = [k for k in sorted(want) if z[k].ndim != 1 or not np.isfinite(z[k]).all()]
    bad += [p for p in parts if len({z[f"{p}|{c}"].shape for c in components(group)}) != 1]
    return [f"{where}：{'、'.join(bad)} 的形狀不對，或有 NaN"] if bad else []


def score_folders(args):
    return {"base": args.base, "base_last": args.base_last, "supp": args.supp}


def folder_hashes(folders):
    files = ("plan.json", "result.json", "scores.json", "windows.npz")
    return {k: {f: retest.sha(p / f) for f in files} for k, p in folders.items()}


def report_problems(report, key, folder, digest=retest.sha):
    """2.3-23 的報表記了 ``base``、``supp`` 的 ``scores.json`` 和 ``windows.npz``。"""
    return [
        f"{folder / f} 跟 2.3-23 報表記的 sha256 不一樣"
        for f, field in (("scores.json", "scores_sha256"), ("windows.npz", "windows_sha256"))
        if digest(folder / f) != report[field][key]
    ]


def check_old_scores(folders, report, lock):
    """沿用的舊分數，跟更早的紀錄比；不碰模型資料夾，所以 ``report`` 也會做一次。

    ``report``：2.3-23 的報表；``lock``：2.3-22 的模型鎖定檔。
    """
    bad = [x for k in ("base", "supp") for x in report_problems(report, k, folders[k])]
    kinds = {x["result_sha256"]: x["checkpoint"] for x in lock["mock_exams"].values()}
    for key, kind in (("base", exam_cli.SELECTED), ("base_last", exam_cli.FINAL_STEP)):
        path = folders[key] / "result.json"
        if kinds.get(retest.sha(path)) != kind:
            bad.append(f"{path} 不是 2.3-22 鎖定檔記的那一份打分紀錄（{kind}）")
    docs = {k: retest.read_json(p / "result.json") for k, p in folders.items()}
    saved = {k: retest.read_json(p / "scores.json") for k, p in folders.items()}
    bad += [
        f"{p / 'plan.json'} 跟 result.json 不一樣"
        for k, p in folders.items()
        if retest.read_json(p / "plan.json") != docs[k]
    ]
    for key, run, last, group, family, seed in old_models():
        row, _ = lock_row(lock, run, last)
        want = {"group": group, "seed": seed, "held_family": family}
        want |= {k: row[k] for k in ("step", *HASHES)}
        info, where = docs[key]["runs"].get(run) or {}, folders[key] / "result.json"
        bad += [
            f"{where} 的 {run}：{k} 是 {info.get(k, '沒有記錄')}，應該是 {v}"
            for k, v in want.items()
            if k not in info or info[k] != v
        ]
        z = supp.read_run(folders[key], run, saved[key])
        bad += check_components(z, group, folders[key] / retest.score_file(run))
    if bad:
        raise stopped(bad)


def check_trained(path, group, family, seed, row, digest):
    """一個舊模型的設定、訓練紀錄：是誰、挑中哪一步、最後一步，都要跟鎖定檔一樣。回傳問題。"""
    absent = [f for f in ("config.json", "metrics.json") if not (path / f).is_file()]
    if absent:
        return [f"沒有 {path / f}" for f in absent]
    bad = [
        f"{path / f'{k}.json'} 跟鎖定檔記的不一樣"
        for k in ("config", "metrics")
        if digest(path / f"{k}.json") != row[f"{k}_sha256"]
    ]
    config, metrics = (retest.read_json(path / f"{k}.json") for k in ("config", "metrics"))
    want = {"group": group, "size": "M", "seed": seed, "held_family": family, "smoke": False}
    want["steps"] = exam_cli.LAST_STEP[group]
    bad += [
        f"{path / 'config.json'}：{k} 是 {config.get(k, '沒有記錄')}，應該是 {v}"
        for k, v in want.items()
        if k not in config or config[k] != v
    ]
    dev = metrics["development"]
    best = max(map(int, dev), key=lambda k: (dev[str(k)]["macro_auc"], -k))
    said = {
        "selected_step": (metrics["selected_step"], best),
        "鎖定檔挑中的步數": (row["selected_step"], best),
        "最後一筆損失的步數": (metrics["loss"][-1]["step"], want["steps"]),
    }
    return bad + [
        f"{path / 'metrics.json'}：{k} 是 {found}，應該是 {right}"
        for k, (found, right) in said.items()
        if found != right
    ]


def read_arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def dev_gaps(stored, mine, labels, group):
    """開發集的分數跟訓練當時存的比，規則同 2.3-22 的 ``verify-weights``：相對誤差 1e-4 以內。"""
    trained_as = NONE if group in FILL_ONLY else FULL
    mine = {k.removeprefix("dev|"): v for k, v in mine.items() if k.startswith("dev|")}
    return exam_cli.check_dev_scores(stored, mine, labels, SimpleNamespace(trained_as=trained_as))


def check_old_models(base, folders, lock, digest):
    """沿用的 50 個存檔：模型資料夾、打分紀錄、分數檔是同一個模型的。回傳沒辦法比開發集分數的。

    兩個種子的分數檔連同 sha256 一起對調，打分紀錄看不出來；拿分數檔裡開發集的部分，
    跟那個模型訓練當時存的 ``dev-step-<步數>.npz`` 比就看得出來。那個檔的 sha256 在鎖定檔裡。
    """
    bad, alone = [], []
    for key, run, last, group, family, seed in old_models():
        path, (row, weight) = base / run, lock_row(lock, run, last)
        bad += check_trained(path, group, family, seed, row, digest)
        step = row["step"]
        want = exam_cli.LAST_STEP[group] if last else row["selected_step"]
        if step != want:
            bad.append(f"{run}：鎖定檔記的是第 {step} 步，應該是第 {want} 步")
        for file, known in (
            (path / f"step-{step}.pt", row["checkpoint_sha256"]),
            (path / f"dev-step-{step}.npz", weight.get("dev_step_sha256")),
        ):
            if known is None and "note" in weight:  # 12/19 的舊模型，當時就沒有這個檔
                alone.append(f"{run}{LAST if last else ''}")
            elif not file.is_file():
                bad.append(f"沒有 {file}")
            elif digest(file) != known:
                bad.append(f"{file} 跟鎖定檔記的不一樣")
            elif file.suffix == ".npz":
                scores = read_arrays(folders[key] / retest.score_file(run))
                labels = supp.read_windows(folders[key])[0]
                _, wrong = dev_gaps(read_arrays(file), scores, labels, group)
                where = folders[key] / retest.score_file(run)
                bad += [f"{where} 不是這個模型打的：{x}" for x in wrong]
    if bad:
        raise stopped(bad)
    return alone


def check_reused(args, digest):
    """沿用的舊分數、舊模型，全部互相核對一次。"""
    folders = score_folders(args)
    missing = [f"--{k.replace('_', '-')}" for k, p in folders.items() if p is None]
    if missing:
        raise FollowupError(f"停止：沒有給 --name，就要給 {'、'.join(missing)}")
    for path in folders.values():
        refuse_exam(path)
    report = read_record(args.supp_report, SUPP_REPORT_SHA, "2.3-23 的報表")
    lock = read_lock(args.model_lock)
    mock.load_scores(args.base)  # 名單、是不是正式打分、每一個分數檔的 sha256
    mock.load_scores(args.base_last, last=True)
    supp.load_scores(args.supp)
    lead.same_windows(list(folders.values()))
    check_old_scores(folders, report, lock)
    alone = check_old_models(RUNS, folders, lock, digest)
    print(f"沒有訓練時的開發集分數可以比的 {len(alone)} 個：{'、'.join(alone) or '沒有'}")
    found = {"folders": folder_hashes(folders), "models": len(old_models())}
    found |= {"supp_report_sha256": SUPP_REPORT_SHA, "model_lock_sha256": MODEL_LOCK_SHA}
    return found | {"no_dev_scores": alone}


def inputs(args):
    """``--name``：一次訓練，記下它會讀的檔。沒有給：開跑前把 40 次和沿用的東西全部核對一次。"""
    digest = functools.cache(retest.sha)  # 很多次訓練共用的檔只讀一次
    if args.name is None:
        reused = check_reused(args, digest)
        for name in names():
            found = read_inputs(name, RUNS, digest)
            tables_cli.check_calibration(found["files"]["calibration"]["sha256"])
        write_once(args.to / "reused.json", reused)
        print(f"{len(names())} 次訓練的輸入、{reused['models']} 個沿用的存檔和分數都對", flush=True)
        return
    if args.name not in names():
        raise FollowupError(f"停止：{args.name} 不是登記的 {len(names())} 個模型")
    found = read_inputs(args.name, RUNS, digest)
    tables_cli.check_calibration(found["files"]["calibration"]["sha256"])
    write_once(args.to / f"{args.name}.json", found)


# ---- 練完當場封存 ----


def describe_seal(name, home, digest=retest.sha):
    """練完的一個模型：設定、訓練紀錄、留下的權重檔、每個存檔的開發集分數，各是哪個 sha256。"""
    folder, record = home / "runs" / name, home / "inputs" / f"{name}.json"
    config, metrics = (retest.read_json(folder / f"{k}.json") for k in ("config", "metrics"))
    keep = {metrics["selected_step"], config["steps"]}
    want = {f"step-{s}.pt" for s in keep}
    want |= {f"dev-step-{s}.npz" for s in config["checkpoints"]}
    found = {p.name for pattern in ("step-*.pt", "dev-step-*.npz") for p in folder.glob(pattern)}
    if found != want or not keep <= set(config["checkpoints"]):
        raise FollowupError(f"停止：{folder} 的存檔不對，差在 {sorted(found ^ want)}")
    for step in keep:
        _, bad = exam_cli.check_stored_step(folder / f"step-{step}.pt", step)
        if bad:
            raise FollowupError(f"停止：{folder}：{'；'.join(bad)}")
    files = {f: digest(folder / f) for f in ("config.json", "metrics.json", *sorted(want))}
    return {"name": name, "inputs_sha256": digest(record), "files": files}


def seal(args):
    """工作清單在訓練成功以後馬上叫。打分以前要跟這裡記的一樣，所以練完以後權重不能換。"""
    if args.name not in names():
        raise FollowupError(f"停止：{args.name} 不是登記的 {len(names())} 個模型")
    home = TRIAL if args.smoke else RUNS / ROOT
    try:
        found = describe_seal(args.name, home)
    except (OSError, KeyError, ValueError) as e:
        raise FollowupError(f"停止：{args.name} 還沒練完，或檔案讀不到：{e!r}") from e
    write_once(home / "seals" / f"{args.name}.json", found)


def check_seal(name, home, digest):
    path = home / "seals" / f"{name}.json"
    if not path.is_file():
        return ["沒有練完當場記下的檔（seal）"]
    sealed, now = retest.read_json(path), describe_seal(name, home, digest)
    if sealed == now:
        return []
    old, new = sealed.get("files", {}), now["files"]
    wrong = [f for f in sorted({*old, *new}) if old.get(f) != new.get(f)]
    return [f"{'、'.join(wrong) or '輸入檔的紀錄'} 跟練完當場記下的不一樣"]


# ---- 打分以前：核對新模型 ----


def expected(name, base, found):
    """訓練紀錄裡應該看到的設定。``found``：``describe_inputs`` 的結果。"""
    kind, family, seed = names()[name]
    shared = retest.read_json(base / rr_jobs.SHARED.relative_to(RUNS) / "manifest.json")
    want = {k: v for k, v in lead.expected(supp.PLAIN).items() if k not in lead.SUBSET_FIELDS}
    want |= {"group": FULL, "seed": seed, "held_family": family}
    want |= {"local_uid_sha256": shared["local_uid_sha256"]}
    if kind == LONG:
        only = {"group": LONG, "score_from_step": None, "dense": False}
        return want | only | {"pack": None, "pack_uid_sha256": None, "pack_fm_sha256": None}
    pack = held_pack(family, base)
    made = retest.read_json(pack / "manifest.json")
    want |= {"pack": str(pack), "pack_fm_sha256": made["fm_sha256"]}
    want["pack_uid_sha256"] = made["window_uid_sha256"]
    if kind == REFILL:
        return want | found["refill"]
    want |= {"local_uid_sha256": None, "local_windows": 0, "local_batches_per_pass": 0}
    return want | found["fill"]


def reference_run(name):
    """同種子的舊模型：甲、丙是 2.3-19 的 ``S1+dense``，乙是 2.3-22 藏起同一類的。"""
    kind, family, seed = names()[name]
    if kind == REFILL:
        return f"{final.ROOT}/runs/{held_names()[family, seed]}"
    return mock.run_path(FULL, seed)


def check_settings(config, want, old, run):
    """設定要跟登記的一樣，其他的要跟同種子的舊模型一樣；多一個、少一個欄位都算錯。"""
    bad = [
        f"{k}：{config.get(k, '沒有記錄')}，應該是 {v}"
        for k, v in want.items()
        if k not in config or config[k] != v
    ]
    skip = {*want, "commit", "gpu", "exclude_dev_recordings"}
    bad += [
        f"{k}：{config.get(k, '沒有記錄')}，{run} 是 {old.get(k, '沒有記錄')}"
        for k in sorted((set(config) | set(old)) - skip)
        if k not in config or k not in old or config[k] != old[k]
    ]
    if config.get("exclude_dev_recordings", "沒有記錄") not in (None, []):
        bad.append(f"exclude_dev_recordings：{config.get('exclude_dev_recordings', '沒有記錄')}")
    if not lead.COMMIT.fullmatch(str(config.get("commit"))):
        bad.append(f"提交編號不對：{config.get('commit')}")
    if retest.GPU not in str(config.get("gpu")):
        bad.append(f"顯示卡是 {config.get('gpu')}")
    return bad


def check_losses(config, metrics, kind):
    """每一筆損失：步數一筆不少（每 100 步和每個存檔）、該有的項剛好有、都是有限的數字。

    教分數的項從 ``score_from_step`` 那一步才有；以前的每一筆只能有填空。
    """
    rows, start = metrics.get("loss") or [], config.get("score_from_step")
    want = sorted({*range(100, config["steps"] + 1, 100), *config["checkpoints"]})
    found = [x.get("step") for x in rows]
    if found != want:
        last = found[-1] if found else "沒有"
        said = f"有 {len(found)} 筆、最後一筆是第 {last} 步"
        return [f"loss：{said}，應該有 {len(want)} 筆、最後一筆是第 {want[-1]} 步"]
    bad = []
    for row in rows:
        terms = {FILL_TERM[kind]} | ({SCORE_TERM} if start and row["step"] >= start else set())
        values = {k: v for k, v in row.items() if k != "step"}
        if set(values) != terms:
            bad.append(f"第 {row['step']} 步是 {sorted(values)}，應該是 {sorted(terms)}")
        elif not all(np.isfinite(v) for v in values.values()):
            bad.append(f"第 {row['step']} 步有 NaN 或無限大")
    return [f"loss：{len(bad)} 筆不對，第一筆：{bad[0]}"] if bad else []


def check_training(config, metrics, kind, family):
    """存檔步數、損失項、挑存檔用的類別，要跟這一種的登記一樣。"""
    steps, dev, bad = config.get("checkpoints") or [], metrics["development"], []
    if set(map(int, dev)) != set(steps):
        bad.append(f"development：有 {len(dev)} 個存檔的成績，跟 checkpoints 的步數不一樣")
    bad += check_losses(config, metrics, kind)
    held = set(compare.classes_of(family)) if family else set()
    kept = set(G.CLASSES10.values()) - held
    parts = {"fill"} if kind == LONG else {"fill", "head"}

    def right(row):
        found = row["per_class"]
        return set(found) == kept and abs(np.mean(list(found.values())) - row["macro_auc"]) < 1e-9

    wrong = [
        step
        for step, row in dev.items()
        if set(row["components"]) != parts
        or not all(map(right, (row, *row["components"].values())))
    ]
    if wrong:
        bad.append(f"development：第 {'、'.join(wrong)} 步的成績不是只用該用的 {len(kept)} 類算的")
    found = {how: set(x) for how, x in metrics["held_family_development"].items()}
    if found != ({"max": held, "mean": held} if family else {}):
        bad.append(f"held_family_development：{found}，藏起來的應該是 {sorted(held)}")
    return bad


def check_model(base, name, digest=retest.sha):
    """一個模型 → ({存檔: (第幾步, 四個檔的 sha256)}, 放回或填空的紀錄, 問題)。不印也不回傳成績。"""
    kind, family, _ = names()[name]
    path = base / ROOT / "runs" / name
    absent = [f for f in ("config.json", "metrics.json") if not (path / f).is_file()]
    if absent:
        return None, None, [f"沒有 {'、'.join(absent)}"]
    try:
        config = retest.read_json(path / "config.json")
        metrics = retest.read_json(path / "metrics.json")
        found = describe_inputs(name, base, digest)
        record = base / ROOT / "inputs" / f"{name}.json"
        bad = []
        if not record.is_file():
            bad.append("沒有訓練前記下的檔")
        elif retest.read_json(record) != found:
            bad.append("訓練前記下的檔跟現在的不一樣")
        run = reference_run(name)
        old = retest.read_json(base / run / "config.json")
        bad += check_settings(config, expected(name, base, found), old, run)
        bad += check_training(config, metrics, kind, family)
        dev = metrics["development"]
        best = max(map(int, dev), key=lambda k: (dev[str(k)]["macro_auc"], -k))
        chosen, last = metrics["selected_step"], int(config["steps"])
    except (OSError, KeyError, TypeError, ValueError, AttributeError, SystemExit) as e:
        return None, None, [f"訓練紀錄或輸入檔不對：{e!r}"]
    if best != chosen:
        bad.append(f"selected_step：{chosen}，照成績應該挑第 {best} 步")
    files = [f"{k}-{s}.{x}" for k, x in (("step", "pt"), ("dev-step", "npz")) for s in {best, last}]
    gone = [f for f in files if not (path / f).is_file()]
    if gone:
        return None, None, [*bad, f"沒有 {'、'.join(gone)}"]
    try:
        bad += check_seal(name, base / ROOT, digest)
    except (OSError, KeyError, TypeError, ValueError, SystemExit) as e:
        bad.append(f"練完當場記下的檔沒辦法核對：{e}")

    def hashes(step):
        files = {
            "config": "config.json",
            "metrics": "metrics.json",
            "checkpoint": f"step-{step}.pt",
            "dev_step": f"dev-step-{step}.npz",
        }
        return step, {f"{k}_sha256": digest(path / f) for k, f in files.items()}

    return {False: hashes(best), True: hashes(last)}, found.get("refill", found.get("fill")), bad


def identity(name):
    kind, family, seed = names()[name]
    return {"part": PARTS[kind], "group": kind, "held_family": family, "seed": seed}


def run_name(name, last=False):
    return f"{ROOT}/runs/{name}{LAST if last else ''}"


def plan_models(base, smoke=False):
    """要打分的：40 個模型，各考挑出來的存檔和最後一步的存檔。"""
    out, wrong, digest = {}, [], functools.cache(retest.sha)
    for name in names():
        if smoke and not (base / ROOT / "runs" / name / "metrics.json").is_file():
            continue
        steps, extra, bad = check_model(base, name, digest)
        if bad:
            wrong.append(f"{name}：{'；'.join(bad)}")
            continue
        for last, (step, hashes) in steps.items():
            out[run_name(name, last)] = (
                {"run": run_name(name), "last": last, "step": step} | identity(name) | hashes
            )
            if extra:  # 報表要用，那時候不讀訓練紀錄
                out[run_name(name, last)]["windows"] = extra
    if wrong:
        raise stopped(wrong)
    if not out:
        raise FollowupError("停止：還沒有練好的模型")
    return dict(list(out.items())[:2]) if smoke else out


def held_last_names():
    """{打分紀錄裡的名稱: (類別, 種子)}：2.3-22 藏起一類的 30 個 ``S1+dense``，最後一步的存檔。"""
    return {f"{final.ROOT}/runs/{n}{LAST}": key for key, n in held_names().items()}


def plan_held_last(base, lock, digest, smoke=False):
    """乙的「完全沒放回」，最後一步也要打分。核對的規則跟沿用的舊模型一樣。

    鎖定檔記了這 30 個的設定、訓練紀錄和挑中的權重；最後一步的權重（除非剛好挑中）沒有更早的雜湊，
    靠 ``check_weights``：要打得出訓練當時的開發集分數，而那一份分數要算得出鎖定的訓練紀錄。
    """
    out, wrong, step = {}, [], exam_cli.LAST_STEP[FULL]
    for name, (family, seed) in list(held_last_names().items())[: 1 if smoke else None]:
        run = name.removesuffix(LAST)
        path, (row, weight) = base / run, lock_row(lock, run)
        chosen = row["step"]
        # 已知的雜湊後放：挑中的剛好是最後一步時，兩個檔名一樣，不能被 None 蓋掉
        files = {f"step-{step}.pt": None, f"dev-step-{step}.npz": None}
        files |= {f"step-{chosen}.pt": row["checkpoint_sha256"]}
        files |= {f"dev-step-{chosen}.npz": weight["dev_step_sha256"]}
        bad = [f"沒有 {path / f}" for f in files if not (path / f).is_file()]
        bad += check_trained(path, FULL, family, seed, row, digest)
        if not bad:
            bad = [
                f"{path / f} 跟鎖定檔記的不一樣"
                for f, known in files.items()
                if known and digest(path / f) != known
            ]
        if bad:
            wrong += bad
            continue
        info = {"run": run, "last": True, "step": step, "part": PARTS[REFILL]}
        info |= {"group": FULL, "held_family": family, "seed": seed}
        info |= {k: row[k] for k in ("config_sha256", "metrics_sha256")}
        info["checkpoint_sha256"] = digest(path / f"step-{step}.pt")
        info["dev_step_sha256"] = digest(path / f"dev-step-{step}.npz")
        out[name] = info
    if wrong:
        raise stopped(wrong)
    return out


# ---- 打分 ----


def refuse_exam(path):
    """路徑指到期末考的資料夾就停。"""
    for part in Path(path).resolve().parts:
        exam = re.search(r"(^|[^a-z])exam", part, re.IGNORECASE) and "mock" not in part.lower()
        if part == final.ROOT or part.startswith("test-20") or exam:
            raise FollowupError(f"停止：{path} 指到期末考的資料夾；這一步只能用模擬考")


def scored_uids(rr, context, windows, sets):
    """實際送進模型的每一組窗，在 ROAD 窗總表裡是哪幾窗。

    校準窗的編號在校準檔裡，切兩半的方法跟打分時同一個函式。整段錄製打分的 4 檔沒有自己的編號，
    就列那一段錄製在總表裡的每一窗：只要考卷有一窗來自同一段，就算重疊。
    """
    with np.load(rr_jobs.CALIBRATION, allow_pickle=False) as z:
        ids, groups = z["window_uid"], z["recording_group"].astype(str)
    halves = dict(zip(("cal_a", "cal_b"), rr.fm_train.calibration_halves(len(ids)), strict=True))
    out = {k: ids[half] for k, half in halves.items()} | {"dev": windows["dev_uid"]}
    for k, x in out.items():
        same = k == "dev" or np.array_equal(groups[halves[k]], windows[f"{k}_recording"])
        if not same or len(x) != len(sets[k].ids):
            raise FollowupError(f"停止：要打分的 {k} 跟它的窗編號對不起來")
    names_ = np.array([s.name.split("#")[0] for s in context.segments])
    return out | {
        f"rec|{n}": np.flatnonzero(np.isin(context.table["seg"], np.flatnonzero(names_ == n)))
        for n in mock.CLEAN
    }


def refuse_exam_windows(windows, sets, uids, exam_uids):
    """要打分的只能是校準窗、模擬考的窗、模擬考組 4 個偽裝檔，而且沒有一窗在考卷裡。

    ``uids``：``scored_uids`` 的結果，每一組都要有編號，一組一組比。
    """
    want = {"cal_a", "cal_b", "dev", *(f"rec|{n}" for n in mock.CLEAN)}
    if set(sets) != want or any(k.startswith("test") for k in windows):
        raise FollowupError(f"停止：要打分的窗不對，差在 {sorted(set(sets) ^ want)}")
    blank = [k for k in sorted(want) if len(uids.get(k, ())) == 0]
    if blank or not len(exam_uids):
        raise FollowupError(f"停止：{'、'.join(blank) or '考卷'} 沒有窗編號，沒辦法核對")
    for k in sorted(want):
        same = np.intersect1d(uids[k], exam_uids).size
        if same:
            raise FollowupError(f"停止：要打分的 {k} 裡有期末考的考卷，{same} 窗")


def check_weights(rr, base, models, labels, score_one):
    """打分以前，每個存檔先替開發集重新打分，跟訓練當時存的比（同 2.3-22 的 ``verify-weights``）。

    訓練當時存的那一份，也要算得出訓練紀錄寫的 AUROC。全部看完，有任何問題就停，什麼都不存。
    """
    rows, bad = {}, []
    for name, info in models.items():
        folder, step, group = base / info["run"], info["step"], info["group"]
        try:
            stored = read_arrays(folder / f"dev-step-{step}.npz")
            gaps, wrong = dev_gaps(stored, score_one(name, info), labels, group)
            metrics = retest.read_json(folder / "metrics.json")
            who = SimpleNamespace(family=info["held_family"])
            if not wrong:
                wrong = exam_cli.check_dev_record(stored, metrics, step, who, rr.fm_train)
            wrong += exam_cli.check_stored_step(folder / f"step-{step}.pt", step)[1]
        except Exception as e:  # torch.load 對壞檔會丟很多種例外；全部看完再一起停
            gaps, wrong = {}, [f"載不起來或打不出分數：{' '.join(str(e).split())[:300] or repr(e)}"]
        rows[name] = {k: info[k] for k in ("step", "checkpoint_sha256", "dev_step_sha256")}
        rows[name]["largest_gap"] = gaps
        said = "、".join(f"{c} {g:.2g}" for c, g in gaps.items()) or "沒有算"
        print(f"  {name}：最大差 {said}{'；**不能用**' if wrong else ''}", flush=True)
        bad += [f"{name}（{folder / f'step-{step}.pt'}）：{x}" for x in wrong]
    if bad:
        raise FollowupError("停止：權重跟訓練時的開發集分數對不上\n" + "\n".join(bad))
    return {"tolerance": exam_cli.WEIGHT_GAP, "models": rows}


def score(args):
    """新模型的兩種存檔、乙「完全沒放回」的最後一步，只在模擬考打分。

    窗和打分的函式跟 ``student_mock_exam``、期末考的一樣。
    """
    home = (TRIAL if args.smoke else RUNS / ROOT).resolve()
    refuse_exam(args.out)
    if home not in args.out.resolve().parents:
        raise FollowupError(f"停止：分數只能放在 {home} 底下，不是 {args.out}")
    lock_path = RUNS / retest.OLD_LOCK
    lock = retest.read_json(lock_path)
    model_lock = read_lock(args.model_lock)
    models = plan_models(RUNS, args.smoke)
    models |= plan_held_last(RUNS, model_lock, functools.cache(retest.sha), args.smoke)

    import student_rerun_eval as rr  # 會匯入 torch

    rr.verify({**lock, "runs": []})
    # smoke=True：「考卷」的位置放的是模擬考的窗，考卷組的偽裝檔不讀
    windows, sets, vocab = retest.load_inputs(rr, rr_jobs.CALIBRATION, lock, smoke=True)
    context = rr.data.RoadWindows.load()
    found = mock.clean_index(context, retest.read_json(rr.sft.META))
    windows, sets = mock.keep_only_mock(windows, sets, found)
    refuse_exam_windows(windows, sets, scored_uids(rr, context, windows, sets), context.test)
    plan = {
        "smoke": args.smoke,
        "runs": models,
        "calibration_sha256": lock["calibration_sha256"],
        "old_lock_sha256": retest.sha(lock_path),
        "model_lock_sha256": MODEL_LOCK_SHA,
        "script_sha256": retest.sha(__file__),
    }
    device = rr.torch.device("cuda")
    only_dev = retest.scorer(rr, RUNS, {"dev": sets["dev"]}, vocab, device)
    checked = check_weights(rr, RUNS, models, windows["dev_label"], only_dev)
    retest.start(args.out, plan, windows)  # ``score_all`` 會再核對一次，當成接著跑
    retest.write_json(args.out / "weights.json", checked)
    retest.score_all(args.out, plan, windows, retest.scorer(rr, RUNS, sets, vocab, device))
    check_new_scores(RUNS, args.out)  # 中斷過再接著打的，封存以前也要是對的模型打的
    write_once(score_seal_path(args.out), describe_scores(args.out))


# ---- 打完分封存（只用 numpy） ----

SCORE_FILES = ("plan.json", "result.json", "weights.json", "windows.npz", "scores.json")
SCORE_KEYS = ("step", "checkpoint_sha256", "dev_step_sha256")


def score_seal_path(folder):
    """放在分數資料夾外面：``$N/mock`` 的封存是 ``$N/seals/scores-mock.json``。"""
    folder = folder.resolve()
    return folder.parent / "seals" / f"scores-{folder.name}.json"


def describe_scores(folder):
    """一次打分的全部檔案；每一個存檔（第幾步、哪個權重）綁住它的分數檔。"""
    runs = retest.read_json(folder / "result.json")["runs"]
    return {
        "files": {f: retest.sha(folder / f) for f in SCORE_FILES},
        "models": {
            run: {k: info[k] for k in SCORE_KEYS}
            | {"scores_sha256": retest.sha(folder / retest.score_file(run))}
            for run, info in runs.items()
        },
    }


def check_score_seal(folder):
    """分數資料夾要跟打完分當場封存的一樣。回傳封存檔的 sha256。"""
    path = score_seal_path(folder)
    if not path.is_file():
        raise FollowupError(f"停止：沒有 {path}（打完分當場的封存），這一份分數不能用")
    try:
        sealed, now = retest.read_json(path), describe_scores(folder)
        old = sealed["files"] | {retest.score_file(n): x for n, x in sealed["models"].items()}
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as e:
        raise FollowupError(f"停止：{folder} 或 {path} 讀不到或缺欄位：{e!r}") from e
    new = now["files"] | {retest.score_file(n): x for n, x in now["models"].items()}
    wrong = [
        f"{folder / f} 跟 {path} 封存的不一樣" for f in {**old, **new} if old.get(f) != new.get(f)
    ]
    if wrong:
        raise stopped(wrong)
    return retest.sha(path)


def check_new_scores(base, folder):
    """每一個分數檔裡開發集的部分，要跟那個存檔訓練當時存的 ``dev-step-<步數>.npz`` 一樣。

    分數檔連同所有雜湊一起對調，資料夾自己看不出來；這裡看得出來。
    """
    runs, bad = retest.read_json(folder / "result.json")["runs"], []
    labels = supp.read_windows(folder)[0]
    for run, info in runs.items():
        dev = base / info["run"] / f"dev-step-{info['step']}.npz"
        path = folder / retest.score_file(run)
        absent = [f"沒有 {p}" for p in (dev, path) if not p.is_file()]
        if absent:
            bad += absent
        elif retest.sha(dev) != info["dev_step_sha256"]:
            bad.append(f"{dev} 跟打分時記下的不一樣")
        else:
            _, wrong = dev_gaps(read_arrays(dev), read_arrays(path), labels, info["group"])
            bad += [f"{path} 不是這個存檔打的：{x}" for x in wrong]
    if bad:
        raise stopped(bad)


# ---- 讀分數（只用 numpy） ----


def check_weight_record(folder, runs):
    """打分以前核對權重的結果，要是對這一批存檔做的，而且都過。"""
    doc = retest.read_json(folder / "weights.json")
    bad = sorted(set(doc["models"]) ^ set(runs))
    for name in set(doc["models"]) & set(runs):
        row, want = doc["models"][name], set(components(runs[name]["group"]))
        gaps = row["largest_gap"]
        fine = set(gaps) == want and all(g <= exam_cli.WEIGHT_GAP for g in gaps.values())
        if not fine or any(row[k] != runs[name].get(k) for k in SCORE_KEYS):
            bad.append(name)
    if bad:
        raise FollowupError(f"停止：{folder / 'weights.json'} 的權重核對跟打分的模型不一樣：{bad}")


def load_scores(folder):
    """（{(名稱, 是不是最後一步): 模擬考的數字}, {名稱: 打分時記下的是誰},
    {(類別, 種子): 「完全沒放回」最後一步的數字}）。"""
    result = retest.read_json(folder / "result.json")
    saved = retest.read_json(folder / "scores.json")
    want = {run_name(n, last): (n, last) for n in names() for last in (False, True)}
    held = held_last_names()
    if result["smoke"] or set(result["runs"]) != {*want, *held}:
        raise FollowupError(
            f"停止：{folder} 不是正式打分：要有 {len(names())} 個模型的兩種存檔，"
            f"加 {len(held)} 個舊模型的最後一步"
        )
    check_weight_record(folder, result["runs"])
    labels, clean = supp.read_windows(folder)

    def read(run, who):
        info = result["runs"][run]
        if any(k not in info or info[k] != v for k, v in who.items()):
            raise FollowupError(f"停止：{folder} 記的 {run} 不是登記的那一個")
        z = supp.read_run(folder, run, saved)
        bad = check_components(z, info["group"], folder / retest.score_file(run))
        if bad:
            raise FollowupError(f"停止：{'；'.join(bad)}")
        return info, supp.numbers(z, clean, labels)

    out, infos, old = {}, {}, {}
    for run, (name, last) in want.items():
        who = identity(name) | {"run": run_name(name), "last": last}
        who |= {"step": exam_cli.LAST_STEP[FULL]} if last else {}  # 三種的最後一步都一樣
        info, out[name, last] = read(run, who)
        if last:
            infos[name]["last_step"] = info["step"]
        else:
            infos[name] = info
    for run, (family, seed) in held.items():
        who = {"run": run.removesuffix(LAST), "group": FULL, "held_family": family, "seed": seed}
        who |= {"last": True, "step": exam_cli.LAST_STEP[FULL]}
        old[family, seed] = read(run, who)[1]
    return out, infos, old


def no_exam_windows(folder):
    """``windows.npz`` 裡有考卷的窗就停。"""
    refuse_exam(folder)
    with np.load(folder / "windows.npz", allow_pickle=False) as z:
        exam = sorted(k for k in z.files if k.startswith("test"))
    if exam:
        raise FollowupError(f"停止：{folder} 有期末考的窗（{'、'.join(exam)}）")


# ---- 算（只用 numpy） ----


def decide(part, ci):
    """登記的三種說法。用沒有四捨五入的數字，嚴格跟 0 比；不是有限的數字就停。"""
    low, high = ci["low"], ci["high"]
    if not (np.isfinite([low, high]).all() and low <= high):
        raise FollowupError(f"停止：{part} 的區間是 [{low}, {high}]，沒辦法判定")
    which = 0 if low > 0 else 2 if high < 0 else 1
    return {"side": SIDES[which], "words": WORDS[part][which], "interval": ci}


def pairs(first, second, keys=KEYS):
    return {k: supp.pair(first, second, k) for k in keys}


def class_pairs(first, second):
    """每一類攻擊各自的數字，同種子相減。"""

    def of_class(models, name):
        return {s: m["per_class"][name] for s, m in models.items()}

    return {
        n: pairs(of_class(first, n), of_class(second, n), CLASS_KEYS) for n in G.CLASSES10.values()
    }


def compare_two(first, second):
    """甲、丙：10 類平均的配對、每一類、攻擊開始前的誤報窗數。"""
    return {
        "pairs": pairs(first, second),
        "per_class": class_pairs(first, second),
        "false_alarms": [supp.alarm_counts(first), supp.alarm_counts(second)],
    }


def family_numbers(model, family):
    """被藏那一類的數字：注入和偽裝各算再平均。誤報是整個模型的。"""
    rows = [model["per_class"][n] for n in compare.classes_of(family)]
    out = {k: float(np.mean([r[k] for r in rows])) for k in CLASS_KEYS}
    return out | {"fpr_own": model["fpr_own"]}


def by_family(models):
    """``models``：{(類別, 種子): 數字} → {種子: {類別: 被藏那一類的數字}}。"""
    if set(models) != {(f, s) for f in FAMILIES for s in SEEDS}:
        raise FollowupError("停止：6 類 × 5 個種子沒有剛好湊齊")
    return {s: {f: family_numbers(models[f, s], f) for f in FAMILIES} for s in SEEDS}


def six_mean(rates):
    """每個種子先平均 6 類。"""
    return {
        s: {k: float(np.mean([row[f][k] for f in FAMILIES])) for k in FAMILY_KEYS}
        for s, row in rates.items()
    }


def compare_families(first, second):
    """乙：兩邊都是 ``by_family`` 的結果。6 類平均的配對，和每一類各自的配對。"""
    return {
        "pairs": pairs(six_mean(first), six_mean(second), FAMILY_KEYS),
        "families": {
            f: pairs({s: first[s][f] for s in SEEDS}, {s: second[s][f] for s in SEEDS}, FAMILY_KEYS)
            for f in FAMILIES
        },
    }


def verdicts(new, base, held):
    """三個判定。只看主要指標；其他的數字都在這之後才算。"""
    refill = six_mean(by_family(new[REFILL]))
    none = six_mean(by_family(held))
    found = {
        "甲": supp.pair(base[FULL], new[LONG], MAIN),
        "乙": supp.pair(refill, none, FAMILY_MAIN),
        "丙": supp.pair(base[FULL], new[CLOUD], MAIN),
    }
    return {part: decide(part, x["diff"]) for part, x in found.items()}


def split(models, last):
    """{種類: {種子 或 (類別, 種子): 數字}}。"""
    out = {k: {} for k in PARTS}
    for name, (kind, family, seed) in names().items():
        out[kind][(family, seed) if kind == REFILL else seed] = models[name, last]
    return out


def whole_pack(models):
    """全部類型都在的 ``S1+dense``，每一類都用同一個種子的那個模型。"""
    return {(f, s): models[s] for f in FAMILIES for s in SEEDS}


def details(new, base, held):
    """每一件「另外列」的數字，挑出來的存檔和最後一步共用。"""
    refill, full = by_family(new[REFILL]), by_family(whole_pack(base[FULL]))
    return {
        "甲": {
            "S1+dense_minus_S1-long": compare_two(base[FULL], new[LONG]),
            "S1-long_minus_S1": compare_two(new[LONG], base[NONE]),
        },
        "乙": {
            "refill_minus_held": compare_families(refill, by_family(held)),
            "full_minus_refill": compare_families(full, refill),
            "false_alarms_refill": supp.alarm_counts(new[REFILL]),
            "false_alarms_held": supp.alarm_counts(held),
        },
        "丙": {"S1+dense_minus_public": compare_two(base[FULL], new[CLOUD])},
    }


def refill_counts(infos):
    """每一類實際放回幾窗，訓練時記下的；5 個種子要一樣，也要跟登記的表一樣。"""
    out = {}
    for f in FAMILIES:
        found = [infos[f"{REFILL}-{f}-M-s{s}"]["windows"] for s in SEEDS]
        if any(x != found[0] for x in found) or set(found[0]) != set(REFILL_FIELDS):
            raise FollowupError(f"停止：{f} 的 5 個種子放回的窗不一樣，或缺欄位")
        if found[0]["pack_refill_windows"] != REFILL_WINDOWS[f]:
            raise FollowupError(f"停止：{f} 放回的窗數跟登記的不一樣")
        out[f] = {k: v for k, v in found[0].items() if k != "pack_refill"}
    return out


def fill_windows(infos):
    found = [infos[f"{CLOUD}-M-s{s}"]["windows"] for s in SEEDS]
    if any(x != found[0] for x in found) or found[0]["fill_windows"] != PUBLIC_WINDOWS:
        raise FollowupError("停止：丙的 5 個種子填空用的窗不一樣，或窗數不對")
    return {k: v for k, v in found[0].items() if k != "fill_path"}


# ---- 寫報表 ----


def main_text(part, found, sides, title, rate_pair):
    """判定、主要指標的 5 對數字。"""
    out = [f"**{found['side']}：{found['words']}。**", ""]
    return out + supp.pairs_table(supp.pair_rows(title, sides, rate_pair, True))


def other_rows(found, sides, keys, skip=None):
    rows = []
    for k, (title, is_rate) in keys.items():
        if k != skip:
            rows += supp.pair_rows(title, sides, found[k], is_rate)
    return supp.pairs_table(rows)


def class_table(per_class, sides):
    """每一類：各 5 次平均和配對差。"""
    titles = {"tpr_at_fpr1": "誤報 1%", "tpr_own": "原門檻", "auroc": "AUROC"}
    rows = []
    for name, x in per_class.items():
        cells = []
        for k, is_rate in CLASS_KEYS.items():
            cells += [supp.show(np.mean(x[k][side]), is_rate) for side in ("first", "second")]
            cells.append(supp.show_diff(x[k]["diff"], is_rate))
        rows.append([f"`{name}`", *cells])
    head = [f"{titles[k]}，{t}" for k in CLASS_KEYS for t in (*sides, "差 [區間]")]
    return mock.table(["攻擊", *head], rows)


def two_section(found, sides, skip):
    """一組配對的表：10 類平均、每一類、誤報窗數。"""
    out = other_rows(found["pairs"], sides, KEYS, skip)
    out += ["每一類（5 次平均；比例的差是百分點）：", "", *class_table(found["per_class"], sides)]
    alarms = dict(zip(sides, found["false_alarms"], strict=True))
    out += ["攻擊開始前的誤報，5 次加起來（窗數／總窗數，比率）：", ""]
    return out + supp.alarm_table(alarms, {t: t for t in sides})


def family_section(found, sides):
    rows = []
    for f, x in found["families"].items():
        for k, (title, is_rate) in FAMILY_KEYS.items():
            means = [supp.show(np.mean(x[k][side]), is_rate) for side in ("first", "second")]
            rows.append([f"`{f}`", title, *means, supp.show_diff(x[k]["diff"], is_rate)])
    return mock.table(["藏起來的類別", "指標（5 次平均）", *sides, "差 [區間]"], rows, right=2)


def readme(result):
    said, picked, last = result["判定"], result[SELECTED], result["最後一步"]
    full, long, none = f"`{FULL}`", f"`{LONG}`", f"`{NONE}`"
    out = ["# 學生模型定案以後的補充（2.3-24）", ""]
    out += ["只在模擬考上算成績，新模型沒有考期末考。規則在 2.3-24 的登記。", ""]
    out += ["區間＝5 個同種子的差，平均 ± 2.776 × 標準差 ÷ √5。比例的差是百分點。", ""]
    out += ["這三件都是看過以前的結果以後才提的假設。", ""]
    rows = [
        [p, x["side"], x["words"], supp.show_diff(x["interval"], True)] for p, x in said.items()
    ]
    out += mock.table(["", "結果", "說法", "主要指標的差 [區間]"], rows, right=4)

    one = picked["甲"]
    out += ["## 甲、沒有老師，填空多練到同樣步數", ""]
    sides, found = (full, long), one["S1+dense_minus_S1-long"]
    out += main_text("甲", said["甲"], sides, KEYS[MAIN][0], found["pairs"][MAIN])
    out += ["另外列：", "", *two_section(found, sides, MAIN)]
    out += [f"### {long} − {none}（多練 2,048 步本身的效果）", ""]
    out += two_section(one["S1-long_minus_S1"], (long, none), None)
    out += ["### 甲，不挑存檔（最後一步）", ""]
    out += other_rows(last["甲"]["S1+dense_minus_S1-long"]["pairs"], sides, KEYS)
    out += other_rows(last["甲"]["S1-long_minus_S1"]["pairs"], (long, none), KEYS)
    out += [
        "這個對照答不了「知識包的窗」和「老師模型的分數」哪一個有用。",
        f"{none} 有 13 個存檔可以挑，{long} 跟 {full} 有 17 個。",
        "",
    ]

    two = picked["乙"]
    out += ["## 乙、把藏起來的那一類放回一小批", ""]
    sides, found = ("放回", "完全沒放回"), two["refill_minus_held"]
    title = f"{FAMILY_KEYS[FAMILY_MAIN][0]}（6 類平均）"
    out += main_text("乙", said["乙"], sides, title, found["pairs"][FAMILY_MAIN])
    out += [
        "另外列（6 類平均）：",
        "",
        *other_rows(found["pairs"], sides, FAMILY_KEYS, FAMILY_MAIN),
    ]
    out += ["每一類各自的數字：", "", *family_section(found, sides)]
    rows = [[f"`{f}`", x["pack_refill_windows"]] for f, x in result["放回"].items()]
    out += ["每一類實際放回幾窗（注入和偽裝合在一起）：", "", *mock.table(["類別", "窗數"], rows)]
    out += ["離整份都在的知識包還差多少：", ""]
    gap = ("整份都在", "放回")
    out += other_rows(two["full_minus_refill"]["pairs"], gap, FAMILY_KEYS)
    out += family_section(two["full_minus_refill"], gap)
    out += ["攻擊開始前的誤報，30 個模型加起來（窗數／總窗數，比率）：", ""]
    alarms = {"放回": two["false_alarms_refill"], "完全沒放回": two["false_alarms_held"]}
    out += supp.alarm_table(alarms, {k: k for k in alarms})
    out += ["### 乙，不挑存檔（最後一步）", ""]
    out += ["放回 − 完全沒放回（只列，不判）：", ""]
    out += other_rows(last["乙"]["refill_minus_held"]["pairs"], sides, FAMILY_KEYS)
    out += family_section(last["乙"]["refill_minus_held"], sides)
    out += ["整份都在 − 放回：", ""]
    out += other_rows(last["乙"]["full_minus_refill"]["pairs"], gap, FAMILY_KEYS)
    out += family_section(last["乙"]["full_minus_refill"], gap)
    out += [
        "- 挑哪一類放回去用了標籤，這是控制實驗；蒸餾本身不用標籤。",
        "- 六類放回的窗數不一樣，不推論「最少要放多少」。",
        "- 放回以後那一類就不算沒看過：這答的是「更新有沒有用」，不是「零日攻擊」。",
        "- 訓練前核對過：知識包和模擬考沒有共用的窗。",
        "",
    ]

    out += ["## 丙、只在雲端練：填空只用公開的正常資料", ""]
    sides, found = ("本地", "只在雲端練"), picked["丙"]["S1+dense_minus_public"]
    out += main_text("丙", said["丙"], sides, KEYS[MAIN][0], found["pairs"][MAIN])
    out += ["另外列（攻擊開始前誤報的差只報、不判）：", "", *two_section(found, sides, MAIN)]
    out += ["### 丙，不挑存檔（最後一步）", ""]
    out += other_rows(last["丙"]["S1+dense_minus_public"]["pairs"], sides, KEYS)
    out += [
        f"- 填空用的是老師模型的 {result['填空']['fill_windows']:,} 個公開正常訓練窗，"
        "本地的是 112,613 個；差別可能只是資料比較多。",
        "- 校準和門檻仍然用本地的校準窗。",
        "- ROAD 只有一台車，公開和本地的資料來自同一台車。這是集中訓練，不是聯邦學習。",
        "",
    ]
    out += ["## 每個模型挑中的步數", ""]
    rows = [[f"`{g}`", *(f"{x[str(s)]:,}" for s in SEEDS)] for g, x in result["步數"].items()]
    return "\n".join(out + mock.table(["教法", *(f"種子 {s}" for s in SEEDS)], rows)) + "\n"


def write_result(out, result, words):
    text = json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False)
    out.mkdir(parents=True)
    (out / "result.json").write_text(text + "\n", encoding="utf-8")
    (out / "README.md").write_text(words, encoding="utf-8")
    print(words)


def selected_steps(infos):
    out = {}
    for name, info in infos.items():
        group = name.removesuffix(f"-M-s{info['seed']}")
        out.setdefault(group, {})[str(info["seed"])] = info["step"]
    return out


def report(args):
    if args.out.exists():
        raise FollowupError(f"停止：{args.out} 已經存在，不覆蓋")
    folders = {"scores": args.scores} | score_folders(args)
    for path in folders.values():
        no_exam_windows(path)
    earlier = read_record(args.supp_report, SUPP_REPORT_SHA, "2.3-23 的報表")
    check_old_scores(score_folders(args), earlier, read_lock(args.model_lock))
    if folder_hashes(score_folders(args)) != retest.read_json(args.reused)["folders"]:
        raise FollowupError(f"停止：沿用的舊分數跟開跑前記下的不一樣（{args.reused}）")
    lead.same_windows(list(folders.values()))
    sealed = check_score_seal(args.scores)
    check_new_scores(RUNS, args.scores)
    models, infos, held_last = load_scores(args.scores)
    base = mock.by_group(*mock.load_scores(args.base))
    base_last = mock.by_group(*mock.load_scores(args.base_last, last=True))
    supplement, _ = supp.load_scores(args.supp)
    held = {key: supplement[n] for key, n in held_names().items()}
    new, new_last = split(models, False), split(models, True)
    said = verdicts(new, base, held)  # 先判定，下面的都不影響它
    result = {
        "判定": said,
        SELECTED: details(new, base, held),
        "最後一步": details(new_last, base_last, held_last),
        "放回": refill_counts(infos),
        "填空": fill_windows(infos),
        "步數": selected_steps(infos),
        "models": {n: {SELECTED: models[n, False], "最後一步": models[n, True]} for n in names()},
        "reused_models": {
            **{f"{g}-M-s{s}": base[g][s] for g in (FULL, NONE) for s in SEEDS},
            **{f"{g}-M-s{s}{LAST}": base_last[g][s] for g in (FULL, NONE) for s in SEEDS},
            **{held_names()[key]: m for key, m in held.items()},
            **{f"{held_names()[key]}{LAST}": m for key, m in held_last.items()},
        },
        "sha256": folder_hashes(folders),
        "records_sha256": {
            "supp_report": SUPP_REPORT_SHA,
            "model_lock": MODEL_LOCK_SHA,
            "reused": retest.sha(args.reused),
            "weights": retest.sha(args.scores / "weights.json"),
            "score_seal": sealed,
        },
        "script_sha256": retest.sha(__file__),
    }
    write_result(args.out, result, readme(result))


# ---- 丁：只讀存下來的分數 ----

TOPS = (0.05, 0.176)
RUNS_OF = (1, 2, 3)  # 連續幾窗
TEACHER = "老師模型自己"
MASQUERADE = {  # 考卷組的偽裝檔 → 類別；水溫那一檔只用它攻擊開始前的窗
    "correlated_signal_attack_3_masquerade": "masq_correlated_signal",
    "max_speedometer_attack_2_masquerade": "masq_max_speedometer",
    "reverse_light_off_attack_1_masquerade": "masq_reverse_light_off",
    "reverse_light_on_attack_1_masquerade": "masq_reverse_light_on",
}


def attempt(what, *args):
    """跑得出來就回傳結果；檔案沒有存就回傳 {"沒有存": 哪一個}。"""
    try:
        return what(*args)
    except NotSaved as e:
        return {NOT_SAVED: str(e)}


def missing(x):
    return isinstance(x, dict) and NOT_SAVED in x


class Files:
    """丁讀的檔都從這裡拿：讀過的每一個都記下 sha256；沒有的丟 ``NotSaved``，只影響用到它的那一格。

    ``notes``：哪些檔跟以前的紀錄比過、哪些因為紀錄不在而沒有比。
    """

    def __init__(self, args):
        self.args, self.sha256, self.notes, self.kept = args, {}, [], {}

    def need(self, path):
        if not path.is_file():
            raise NotSaved(str(path))
        if str(path) not in self.sha256:
            self.sha256[str(path)] = retest.sha(path)
        return path

    def digest(self, path):
        return self.sha256[str(self.need(path))]

    def json(self, path):
        return retest.read_json(self.need(path))

    def npz(self, path):
        return read_arrays(self.need(path))

    def once(self, what, *args):
        """同一件事只做一次；上次是「沒有存」，這次也是。"""
        key = (what.__name__, *args)
        if key not in self.kept:
            self.kept[key] = attempt(what, *args)
        if missing(self.kept[key]):
            raise NotSaved(self.kept[key][NOT_SAVED])
        return self.kept[key]

    def record(self, path, want, what):
        """以前寫下的紀錄。不在就回傳 None、記一筆；在，但內容變了，就停。"""
        if not path.is_file():
            note = f"{what}（{path}）不在，沒有拿來核對"
            self.notes += [] if note in self.notes else [note]
            return None
        self.need(path)
        return read_record(path, want, what)

    def lock(self):
        return self.record(self.args.model_lock, MODEL_LOCK_SHA, "2.3-22 的模型鎖定檔")

    def judge(self):
        return self.record(self.args.judge, JUDGE_SHA, "2.3-22 的判定結果")

    def clean(self):
        """期末考每一檔、攻擊開始前的窗。"""

        def read_clean():
            path, judge = self.need(self.args.clean), self.judge()
            if judge and judge["inputs_sha256"]["clean_windows"] != self.digest(path):
                raise FollowupError(f"停止：{path} 跟 2.3-22 判定時用的不一樣")
            return sg.load_clean(path)

        return self.once(read_clean)


def top5(nll):
    return np.sort(nll, axis=1)[:, -5:].mean(axis=1)


def recording(files, name):
    """老師模型整段打分的一個檔 → (每一窗的分數, 每一窗有沒有注入)。切窗同 ``capture.tile``。"""
    z = files.npz(files.args.teacher / "capture-nll" / f"{name}_0.npz")
    nll, injected = z["nll"], z["injected"].astype(bool)
    size, starts = sg.WINDOW, list(range(0, len(nll) - sg.WINDOW + 1, sg.WINDOW))
    if starts[-1] + size < len(nll):
        starts.append(len(nll) - size)
    scores = top5(np.stack([nll[s : s + size] for s in starts]))
    return G.finite(scores, name), np.array([injected[s : s + size].any() for s in starts])


def teacher_reference(files):
    """老師模型在考卷 3,090 窗的分數和自己的門檻。雜湊要跟 12/19 鎖定檔記的一樣。"""
    old, lock = files.json(files.args.old_lock), files.lock()
    if lock and files.digest(files.args.old_lock) != lock["old_lock_sha256"]:
        raise FollowupError(f"停止：{files.args.old_lock} 不是 2.3-22 核對過的 12/19 鎖定檔")
    npz = files.args.teacher_reference
    doc = npz.with_suffix(".json")
    if (
        files.digest(npz) != old["teacher_reference_sha256"]
        or files.digest(doc) != old["teacher_reference_json_sha256"]
    ):
        raise FollowupError("停止：老師模型的考卷分數跟 12/19 鎖定檔記的不一樣")
    z = files.npz(npz)
    return z["window_uid"], z["score_top5"], float(files.json(doc)["q99"])


def teacher_recordings(files, counts, alarms):
    """整段打分的偽裝檔。用老師模型自己的門檻算一次誤報，要跟以前記下的一樣，才是同一個老師模型。"""
    q99 = teacher_reference(files)[2]
    found = {n: recording(files, n) for n in counts}
    now = {n: int((found[n][0][:c] > q99).sum()) for n, c in counts.items()}
    if now != alarms:
        raise FollowupError(f"停止：老師模型的誤報窗數是 {now}，以前記下的是 {alarms}")
    return found


class Exam:
    """期末考已經存下來的分數。只讀檔；每一個分數檔先核對。

    這次考的（``--exam``）要等於它自己的 ``scores.json``，打分紀錄要等於模型鎖定檔，同一個存檔的
    模擬考部分要跟 ``--base`` 的一樣；沿用 12/19 的（``--old-exam``）要等於模型鎖定檔記的。
    兩種都再跟 2.3-22 判定時記下的 sha256 比一次。
    """

    def __init__(self, files):
        self.files, args = files, files.args
        here = [d for d in (args.exam, args.old_exam) if (d / "windows.npz").is_file()]
        if not here:
            raise NotSaved(str(args.exam / "windows.npz"))
        for d in here:
            files.need(d / "windows.npz")
        sg.check_same_windows(here)
        self.uids = sg.read_npz(here[0] / "windows.npz")["test_uid"]
        self.labels, n_a, n_b = sg.load_test_labels(here[0] / "windows.npz")
        self.sizes = {"cal_a": n_a, "cal_b": n_b, "test": len(self.labels)}
        judge = files.judge()
        known = judge["inputs_sha256"]["eval_windows"] if judge else None
        if known and not {files.digest(d / "windows.npz") for d in here} <= set(known):
            raise FollowupError("停止：期末考的 windows.npz 跟 2.3-22 判定時用的不一樣")
        self.check_plan()

    def check_plan(self):
        """打分紀錄的每一欄，要跟考試前的模型鎖定檔一樣。"""
        files, folder, lock = self.files, self.files.args.exam, self.files.lock()
        if lock is None:
            return
        docs = [attempt(files.json, folder / f) for f in ("result.json", "plan.json")]
        if any(map(missing, docs)):
            files.notes.append(f"{folder} 的打分紀錄不在，沒有跟模型鎖定檔比")
            return
        if docs[0] != docs[1] or docs[0].get("smoke") is not False:
            raise FollowupError(
                f"停止：{folder} 的 plan.json 和 result.json 不一樣，或不是正式打分"
            )
        exam_cli.check_against_lock(folder, docs[0], exam_cli.SELECTED, lock, MODEL_LOCK_SHA)

    def path(self, run):
        files, args = self.files, self.files.args
        for folder in (args.exam, args.old_exam):
            path = folder / retest.score_file(run)
            if not path.is_file():
                continue
            if folder == args.exam:
                known = {"打分時的 scores.json": files.json(folder / "scores.json").get(run)}
            else:
                lock = files.lock()
                if lock is None:  # 12/19 的分數檔只有鎖定檔記了 sha256
                    raise NotSaved(str(args.model_lock))
                known = {"模型鎖定檔": lock["reused_scores"].get(run, {}).get("sha256")}
            judge = files.judge()
            if judge:
                row = judge["runs"].get(run.replace("/", "__"), {})
                known["2.3-22 的判定結果"] = row.get("sha256")
            wrong = [k for k, v in known.items() if v != files.digest(path)]
            if wrong:
                raise FollowupError(
                    f"停止：{path} 跟{'、'.join(wrong)}記下的 sha256 不一樣，或沒有記錄"
                )
            files.once(self.same_as_mock, run, path)
            return path
        raise NotSaved(run)

    def same_as_mock(self, run, path):
        """同一個存檔，期末考和模擬考各替模擬考的窗打過一次分，要一樣。"""
        files, folder = self.files, self.files.args.base
        parts = [folder / f for f in ("result.json", "scores.json", retest.score_file(run))]
        if not all(p.is_file() for p in parts):
            files.notes.append(f"{run}：模擬考的分數不在，沒有拿來跟期末考的分數檔比")
            return True
        doc = files.json(parts[0])
        for p in parts[1:]:
            files.need(p)
        exams = [(exam_cli.SELECTED, folder, doc)]
        _, wrong = exam_cli.compare_mock_scores(run, read_arrays(path), exams)
        if wrong:
            raise FollowupError(f"停止：{'；'.join(wrong)}")
        return True

    def metrics(self, group):
        """{種子: 期末考的數字}，算法跟期末考的四關同一個函式。"""
        out, clean = {}, self.files.clean()
        sizes = self.sizes | {f"rec|{n}": v["total"] for n, v in clean.items()}
        for s in SEEDS:
            path = self.path(mock.run_path(group, s))
            cal_a, cal_b, test, normal, _ = sg.load_run(path, sg.SCORES[group], sizes, clean)
            out[s] = G.model_metrics(cal_a, cal_b, test, self.labels, normal)
        return out

    def recordings(self, group, seed):
        """（{偽裝檔: 整段每一窗合併以後的分數}, 自己的門檻）。"""
        path, clean = self.path(mock.run_path(group, seed)), self.files.clean()
        sizes = {k: self.sizes[k] for k in ("cal_a", "cal_b")}
        sizes |= {f"rec|{n}": v["total"] for n, v in clean.items()}
        sg.load_run(path, sg.SCORES[group], sizes | {"test": self.sizes["test"]}, clean)
        z = read_arrays(path)
        parts = {p: {c: z[f"{p}|{c}"] for c in components(group)} for p in sizes}
        fused = {n: G.fuse(parts["cal_a"], parts[f"rec|{n}"]) for n in G.CLEAN_COUNTS}
        return fused, G.q99(G.fuse(parts["cal_a"], parts["cal_b"]))


def one_percent(normal, attack, labels):
    """一份分數：正常窗定誤報 1% 的門檻，每一類的偵測率和 AUROC。"""
    at1 = float(np.sort(normal)[-mock.rank_at_1_percent(len(normal))])
    rows = {
        name: {
            "auroc": G.auroc(normal, attack[labels == k]),
            "tpr_at_fpr1": G.alarm_rate(attack[labels == k], at1),
        }
        for k, name in G.CLASSES10.items()
    }
    mean = {k: float(np.mean([r[k] for r in rows.values()])) for k in ("auroc", "tpr_at_fpr1")}
    return {"auroc10": mean["auroc"], "tpr10_at_fpr1": mean["tpr_at_fpr1"], "per_class": rows}


def clean_part(found, counts):
    return np.concatenate([found[n][0][:c] for n, c in counts.items()])


def teacher_exam(files, exam):
    uids, scores, _ = teacher_reference(files)
    if not np.array_equal(uids, exam.uids):
        raise FollowupError("停止：老師模型的考卷分數，窗的順序跟學生模型的不一樣")
    found = teacher_recordings(files, G.CLEAN_COUNTS, G.TEACHER_ALARMS)
    row = one_percent(clean_part(found, G.CLEAN_COUNTS), scores, exam.labels)
    return {"runs": 1, "per_seed": {"凍結的": row}, "mean": row}


def average(per_seed):
    """幾次的平均，每一類也平均。"""
    rows = list(per_seed.values())
    keys = ("auroc", "tpr_at_fpr1")
    return {k: float(np.mean([r[k] for r in rows])) for k in ("auroc10", "tpr10_at_fpr1")} | {
        "per_class": {
            n: {k: float(np.mean([r["per_class"][n][k] for r in rows])) for k in keys}
            for n in G.CLASSES10.values()
        }
    }


def student_exam_rows(exam, group):
    found = exam.metrics(group)
    return {"runs": len(found), "per_seed": found, "mean": average(found)}


def align_table(files, exam):
    """丁一。"""
    if missing(exam):
        return exam
    out = {TEACHER: attempt(teacher_exam, files, exam)}
    return out | {f"`{g}`": attempt(student_exam_rows, exam, g) for g in (FULL, LABELS, NONE)}


def mock_folder(files, key):
    """模擬考的一個分數資料夾（``base`` 或 ``supp``）→ windows.npz 的內容、每個分數檔的 sha256。"""
    folder = getattr(files.args, key)
    windows, saved = files.npz(folder / "windows.npz"), files.json(folder / "scores.json")
    no_exam_windows(folder)
    report = files.record(files.args.supp_report, SUPP_REPORT_SHA, "2.3-23 的報表")
    wrong = report_problems(report, key, folder, files.digest) if report else []
    if wrong:
        raise FollowupError(f"停止：{'；'.join(wrong)}")
    return windows, saved


def mock_scores(files, key, run, group):
    """一個模型在模擬考的分數檔；要跟打分時記下的一樣，該有的分數一種都不能少。"""
    saved, path = files.once(mock_folder, files, key)[1], getattr(files.args, key)
    path = files.need(path / retest.score_file(run))
    if files.digest(path) != saved.get(run):
        raise FollowupError(f"停止：{path} 跟打分時記下的不一樣，或沒有記錄")
    z = read_arrays(path)
    bad = check_components(z, group, path)
    if bad:
        raise FollowupError(f"停止：{'；'.join(bad)}")
    return z


def mock_windows(files):
    """模擬考的（標籤, 窗編號, 每一檔攻擊開始前的窗）。兩個資料夾都在就要一樣。"""
    here = [k for k in ("base", "supp") if (getattr(files.args, k) / "windows.npz").is_file()]
    if not here:
        raise NotSaved(str(files.args.base / "windows.npz"))
    for k in here:
        files.need(getattr(files.args, k) / "windows.npz")
        no_exam_windows(getattr(files.args, k))
    lead.same_windows([getattr(files.args, k) for k in here])
    z = files.npz(getattr(files.args, here[0]) / "windows.npz")
    return z["dev_label"], z["dev_uid"], {n: z[f"clean|{n}|index"] for n in mock.CLEAN}


def teacher_mock(files):
    """老師模型在模擬考的分數：（1,760 窗, 1,508 個攻擊開始前的窗）。"""
    labels, uids, _ = files.once(mock_windows, files)
    z = files.npz(files.args.teacher / "msgscores-dev.npz")
    ids, nll, theirs = z["dev_idx"], z["dev_nll"], z["dev_label"]
    if not np.array_equal(np.sort(ids), np.sort(uids)):
        raise FollowupError("停止：老師模型的模擬考分數不是同一批窗")
    order = np.argsort(ids)[np.searchsorted(np.sort(ids), uids)]
    if not np.array_equal(theirs[order], labels):
        raise FollowupError("停止：老師模型的模擬考分數，標籤跟學生模型的不一樣")
    found = teacher_recordings(files, mock.CLEAN, mock.TEACHER_ALARMS)
    return top5(nll[order]), clean_part(found, mock.CLEAN)


def ranks(x):
    """名次，同分用平均名次。"""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def correlations(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return {
        "windows": len(a),
        "spearman": float(np.corrcoef(ranks(a), ranks(b))[0, 1]),
        "pearson": float(np.corrcoef(a, b)[0, 1]),
    }


def likeness(files):
    """丁二：分數頭自己的窗分數（不合併填空），跟老師模型的窗分數。"""
    dev_teacher, clean_teacher = files.once(teacher_mock, files)
    labels, _, clean = files.once(mock_windows, files)
    attack = labels > 0

    def one(seed):
        z = mock_scores(files, "base", mock.run_path(FULL, seed), FULL)
        normal = np.concatenate([z[f"rec|{n}|head"][clean[n]] for n in mock.CLEAN])
        return {
            "正常窗": correlations(normal, clean_teacher),
            "攻擊窗": correlations(z["dev|head"][attack], dev_teacher[attack]),
        }

    return {"per_seed": {str(s): attempt(one, s) for s in SEEDS}, "逐訊息": NOT_SAVED}


def beyond_teacher(files):
    """丁三：每一類，在同一批 1,508 個正常窗、誤報 1% 的偵測率。三欄各讀各的檔。"""

    def rates(key, run_of):
        labels, _, clean = files.once(mock_windows, files)
        found = [
            supp.numbers(mock_scores(files, key, run_of(s), FULL), clean, labels) for s in SEEDS
        ]
        return {n: [m["per_class"][n]["tpr_at_fpr1"] for m in found] for n in G.CLASSES10.values()}

    def teacher():
        dev, clean = files.once(teacher_mock, files)
        found = one_percent(clean, dev, files.once(mock_windows, files)[0])["per_class"]
        return {n: [x["tpr_at_fpr1"]] for n, x in found.items()}

    def held_run(family, seed):
        return f"{final.ROOT}/runs/{held_names()[family, seed]}"

    full, alone = attempt(rates, "base", functools.partial(mock.run_path, FULL)), attempt(teacher)
    held = {f: attempt(rates, "supp", functools.partial(held_run, f)) for f in FAMILIES}
    rows = {}
    for name in G.CLASSES10.values():
        columns = {
            f"`{FULL}`，全包": full,
            f"`{FULL}`，藏起那一類": held[name.removeprefix("masq_")],
            TEACHER: alone,
        }
        rows[name] = {k: x if missing(x) else x[name] for k, x in columns.items()}
    return rows


def spread(x):
    return {
        "windows": len(x),
        "median": float(np.median(x)),
        "p90": float(np.quantile(x, 0.9)),
        "p99": float(np.quantile(x, 0.99)),
    }


def pack_scores(files):
    """丁四：老師模型給知識包每一窗的分數。同分的，窗編號小的先。"""
    pack = files.args.pack
    known = files.json(files.args.pack_record)["source_pack_sha256"]
    wrong = [f for f in ("fm_scores.npz", "labels.npz") if files.digest(pack / f) != known[f]]
    if wrong:
        raise FollowupError(f"停止：{'、'.join(wrong)} 跟 12/28 記下的不一樣")
    z, labels = files.npz(pack / "fm_scores.npz"), files.npz(pack / "labels.npz")
    uids, scores = z["window_uid"], z["score_top5"].astype(np.float64)
    attack, family = labels["is_attack"].astype(bool), labels["family"].astype(str)
    if not np.array_equal(uids, labels["window_uid"]):
        raise FollowupError("停止：fm_scores.npz 和 labels.npz 的窗不一樣")
    kinds = {"正常窗": ~attack, "攻擊窗": attack}
    kinds |= {f"`{f}`": attack & (family == f) for f in sorted(set(family[attack].tolist()))}
    order, tops = np.lexsort((uids, -scores)), {}
    for share in TOPS:
        top = order[: round(share * len(order))]
        tops[f"{100 * share:g}%"] = {
            "windows": len(top),
            "inside": {k: int(mask[top].sum()) for k, mask in kinds.items()},
            "attack_share": float(attack[top].mean()),
        }
    return {"scores": {k: spread(scores[m]) for k, m in kinds.items()}, "tops": tops}


def on_alarm(over, n):
    """第 i 窗算不算警報：連同前面 n−1 窗都超過門檻。"""
    over, out = np.asarray(over, bool), np.asarray(over, bool).copy()
    for back in range(1, n):
        out[back:] &= over[:-back]
        out[:back] = False
    return out


def alarm_times(on):
    """連在一起的算一次。"""
    on = np.asarray(on, bool)
    return int((on & ~np.concatenate([[False], on[:-1]])).sum())


def in_a_row(scores, threshold, injected, minutes):
    """一個模型、一個門檻，N＝1、2、3。"""
    out = {}
    for n in RUNS_OF:
        clean = {f: on_alarm(scores[f][:c] > threshold, n) for f, c in G.CLEAN_COUNTS.items()}
        windows = sum(int(x.sum()) for x in clean.values())
        times = sum(alarm_times(x) for x in clean.values())
        row = {
            "windows": windows,
            "times": times,
            "windows_per_minute": windows / minutes,
            "times_per_minute": times / minutes,
        }
        if injected is None:
            row["attack"] = NOT_SAVED
        else:
            row["attack"] = {
                k: float(on_alarm(scores[f] > threshold, n)[injected[f]].mean())
                for f, k in MASQUERADE.items()
            }
        out[str(n)] = row
    return out


def both_thresholds(scores, own, injected, minutes):
    at1 = G.fpr1_threshold(np.concatenate([scores[f][:c] for f, c in G.CLEAN_COUNTS.items()]))
    return {
        "誤報 1% 的門檻": in_a_row(scores, at1, injected, minutes),
        "自己的門檻": in_a_row(scores, own, injected, minutes),
    }


def clean_minutes(clean):
    """1,321 窗一共幾分鐘。逐窗的時間沒有存，用「攻擊開始 − 1 秒」：正常窗從第 0 窗連續到那時候，
    所以每一檔最多差不到一窗。"""
    return sum(v["start"] - sg.MARGIN_S for v in clean.values()) / 60


def consecutive(files, exam):
    """丁五。分鐘數從正常窗的檔來；哪些窗有注入，從老師模型的整段打分來。"""
    clean = attempt(files.clean)
    if missing(clean):
        return clean

    def teacher():
        found = teacher_recordings(files, G.CLEAN_COUNTS, G.TEACHER_ALARMS)
        if any(len(x[0]) != clean[n]["total"] for n, x in found.items()):
            raise FollowupError("停止：老師模型和學生模型的整段窗數不一樣")
        return found, teacher_reference(files)[2]

    minutes, found, injected = clean_minutes(clean), attempt(teacher), None
    if not missing(found):
        found, q99 = found
        injected = {n: x[1] for n, x in found.items()}
        scores = {n: x[0] for n, x in found.items()}
        found = {"凍結的": both_thresholds(scores, q99, injected, minutes)}

    def student():
        return {
            str(s): both_thresholds(*exam.recordings(FULL, s), injected, minutes) for s in SEEDS
        }

    return {
        "minutes": minutes,
        "models": {TEACHER: found, f"`{FULL}`": exam if missing(exam) else attempt(student)},
        "injected_classes": {
            n: NOT_SAVED for n in G.CLASSES10.values() if n not in MASQUERADE.values()
        },
    }


# ---- 丁的表格 ----


def exam_text(found):
    out = ["## 一、對齊表（期末考）", ""]
    out += [
        "1,321 個攻擊開始前的正常窗、2,004 個攻擊窗、10 類；門檻是各自第 14 高的正常窗分數。",
        "",
    ]
    if missing(found):
        return [*out, f"{NOT_SAVED}：{found[NOT_SAVED]}", ""]
    for key, mean10, title, is_rate in (
        ("tpr_at_fpr1", "tpr10_at_fpr1", "偵測率（誤報約 1%）", True),
        ("auroc", "auroc10", "AUROC", False),
    ):
        rows = []
        for who, x in found.items():
            if missing(x):
                rows.append([who, "", NOT_SAVED, *[""] * len(G.CLASSES10)])
                continue
            m = x["mean"]
            cells = [m[mean10], *(m["per_class"][n][key] for n in G.CLASSES10.values())]
            rows.append([who, x["runs"], *(supp.show(v, is_rate) for v in cells)])
        head = [f"{title}，平均", "次數", "10 類平均", *(f"`{n}`" for n in G.CLASSES10.values())]
        out += mock.table(head, rows)
    return out


def likeness_text(found):
    out = ["## 二、像不像（模擬考）", ""]
    out += [f"`{FULL}` 分數頭的窗分數（不合併填空）和老師模型的窗分數。", ""]
    if missing(found):
        return [*out, f"{NOT_SAVED}：{found[NOT_SAVED]}", ""]
    rows, models = [], [found["per_seed"][str(s)] for s in SEEDS]
    for kind in ("正常窗", "攻擊窗"):
        for key in ("spearman", "pearson"):
            x = [None if missing(m) else m[kind][key] for m in models]
            n = next((f"（{m[kind]['windows']:,}）" for m in models if not missing(m)), "")
            x.append(None if None in x else np.mean(x))
            cells = [NOT_SAVED if v is None else f"{v:.3f}" for v in x]
            rows.append([f"{kind}{n}", key.capitalize(), *cells])
    head = ["", "相關", *(f"種子 {s}" for s in SEEDS), "平均"]
    return [
        *out,
        *mock.table(head, rows, right=2),
        f"逐訊息的學生模型輸出：{found['逐訊息']}。",
        "",
    ]


def beyond_text(found):
    out = ["## 三、為什麼超過老師（模擬考）", ""]
    out += ["同一批 1,508 個正常窗，誤報 1% 時的偵測率；學生模型是 5 次平均。", ""]
    columns = list(next(iter(found.values())))
    rows = [
        [f"`{n}`", *(NOT_SAVED if missing(x) else supp.show(np.mean(x), True) for x in r.values())]
        for n, r in found.items()
    ]
    return out + mock.table(["攻擊", *columns], rows)


def pack_text(found):
    out = ["## 四、知識包裡的分數", ""]
    if missing(found):
        return [*out, f"{NOT_SAVED}：{found[NOT_SAVED]}", ""]
    out += ["老師模型給每一窗的分數。每一類的注入和偽裝合在一起。", ""]
    rows = []
    for kind, x in found["scores"].items():
        cells = [f"{x['windows']:,}", *(f"{x[k]:.3f}" for k in ("median", "p90", "p99"))]
        for top in found["tops"].values():
            n = top["inside"][kind]
            cells.append(f"{n:,}（{100 * n / top['windows']:.1f}%）")
        rows.append([kind, *cells])
    tops = [f"最高 {k}（{x['windows']:,} 窗）裡" for k, x in found["tops"].items()]
    head = ["", "窗數", "中位數", "第 90 百分位", "第 99 百分位", *tops]
    return [*out, *mock.table(head, rows), "括號裡是佔那一組最高分的窗幾成。", ""]


def consecutive_text(found):
    out = ["## 五、連續幾窗才報（期末考）", ""]
    if missing(found):
        return [*out, f"{NOT_SAVED}：{found[NOT_SAVED]}", ""]
    out += [
        f"攻擊開始前的 1,321 窗，一共約 {found['minutes']:.2f} 分鐘。",
        "連同前面 N−1 窗都超過門檻，這一窗才算警報；連在一起的警報算一次。",
        "",
    ]
    rows = []
    for who, models in found["models"].items():
        if missing(models):
            rows.append([who, "", "", NOT_SAVED, *[""] * (2 + len(MASQUERADE))])
            continue
        for threshold in ("誤報 1% 的門檻", "自己的門檻"):
            for n in map(str, RUNS_OF):
                x = [m[threshold][n] for m in models.values()]
                cells = [
                    f"{np.mean([r[k] for r in x]):.2f}"
                    for k in ("times_per_minute", "windows_per_minute")
                ]
                if any(r["attack"] == NOT_SAVED for r in x):
                    cells += [NOT_SAVED] * (1 + len(MASQUERADE))
                else:
                    rates = [np.mean([r["attack"][k] for r in x]) for k in MASQUERADE.values()]
                    cells += [supp.show(v, True) for v in (np.mean(rates), *rates)]
                rows.append([who, threshold, n, *cells])
    classes = [f"`{n}`" for n in MASQUERADE.values()]
    head = ["誰", "門檻", "N", "每分鐘幾次警報", "每分鐘幾窗警報", "偵測率，4 類平均", *classes]
    out += mock.table(head, rows, right=2)
    return out + [
        "- 偵測率用的是整段錄製裡有注入的窗，跟第一張表的 2,004 個攻擊窗不是同一批，不能直接比。",
        f"- 注入的 6 類：學生模型的整段分數{NOT_SAVED}，考卷的攻擊窗也不是連續的，所以不列。",
        "- 逐窗的時間沒有存。分鐘數用每一檔「攻擊開始 − 1 秒」加起來，每一檔最多差不到一窗。",
        "",
    ]


def make_tables(args):
    """丁：五張表。不匯入 torch、不載入模型。"""
    if args.out.exists():
        raise FollowupError(f"停止：{args.out} 已經存在，不覆蓋")
    for folder in (args.base, args.supp):
        refuse_exam(folder)
    files = Files(args)
    exam = attempt(Exam, files)
    result = {
        "note": "事後分析，只報不判。期末考的部分只讀已經存下來的分數檔。",
        "一": align_table(files, exam),
        "二": attempt(likeness, files),
        "三": beyond_teacher(files),
        "四": attempt(pack_scores, files),
        "五": consecutive(files, exam),
        "沒有核對的": files.notes,
        "sha256": files.sha256,
        "script_sha256": retest.sha(__file__),
    }
    out = ["# 用現有的分數整理的表（2.3-24 丁）", "", result["note"], ""]
    out += exam_text(result["一"]) + likeness_text(result["二"]) + beyond_text(result["三"])
    out += pack_text(result["四"]) + consecutive_text(result["五"])
    out += ["## 讀了哪些檔", ""]
    out += [f"{len(files.sha256)} 個檔，每一個的 sha256 都在 `result.json`。", ""]
    out += [f"- {x}" for x in files.notes] + [""] * bool(files.notes)
    write_result(args.out, result, "\n".join(out))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ops = parser.add_subparsers(dest="op", required=True)

    def old_scores(p, required):
        p.add_argument("--base", type=Path, required=required, help="2.3-19 挑出來的存檔的分數")
        p.add_argument("--supp", type=Path, required=required, help="2.3-23 的 75 個模型的分數")

    def earlier(p, report=True):
        if report:
            p.add_argument("--supp-report", type=Path, default=SUPP_REPORT, help="2.3-23 的報表")
        p.add_argument("--model-lock", type=Path, default=MODEL_LOCK, help="2.3-22 的模型鎖定檔")

    p = ops.add_parser("public", help="取出丙的填空窗")
    p.add_argument("--out", type=Path, default=PUBLIC)
    p = ops.add_parser("inputs", help="訓練前核對、記檔")
    p.add_argument("--name", help="一次訓練；沒有給就全部核對一次")
    p.add_argument("--to", type=Path, default=RUNS / ROOT / "inputs")
    old_scores(p, False)
    p.add_argument("--base-last", type=Path, help="2.3-19 最後一步的分數")
    earlier(p)
    p = ops.add_parser("seal", help="練完當場記下權重和開發集分數的 sha256")
    p.add_argument("--name", required=True)
    p.add_argument("--smoke", action="store_true", help="試跑的模型")
    p = ops.add_parser("jobs", help="工作清單")
    p.add_argument("--smoke", action="store_true", help="三種各試跑 4 步")
    p = ops.add_parser("score", help="在模擬考打分")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true", help="只替一個練好的新模型、一個舊模型打分")
    earlier(p, report=False)
    p = ops.add_parser("report", help="甲、乙、丙的判定")
    p.add_argument("--scores", type=Path, required=True, help="score 寫的資料夾")
    old_scores(p, True)
    p.add_argument("--base-last", type=Path, required=True, help="2.3-19 最後一步的分數")
    p.add_argument("--reused", type=Path, default=RUNS / ROOT / "inputs/reused.json")
    earlier(p)
    p.add_argument("--out", type=Path, required=True)
    p = ops.add_parser("tables", help="丁的五張表")
    old_scores(p, True)
    p.add_argument("--exam", type=Path, required=True, help="2.3-22 挑中存檔的打分資料夾")
    p.add_argument("--old-exam", type=Path, default=(RUNS / retest.OLD_LOCK).parent / "result")
    p.add_argument("--old-lock", type=Path, default=RUNS / retest.OLD_LOCK)
    earlier(p)
    p.add_argument("--judge", type=Path, default=JUDGE, help="2.3-22 的判定結果，只拿來核對")
    p.add_argument("--clean", type=Path, required=True, help="student_gates.py windows 寫的檔")
    p.add_argument(
        "--teacher",
        type=Path,
        default=rr_jobs.HOME / "data/can-fl/teacher-road/runs/scr-data-ep3-s0-20261127",
        help="老師模型的資料夾，要有 capture-nll/ 和 msgscores-dev.npz",
    )
    p.add_argument(
        "--teacher-reference",
        type=Path,
        default=RUNS / "road-student-d25-20261129/teacher-test-reference.npz",
    )
    p.add_argument("--pack", type=Path, default=mock.PACK)
    p.add_argument("--pack-record", type=Path, default=tables_cli.PACKS / "all/manifest.json")
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    commands = {"public": public, "inputs": inputs, "seal": seal, "jobs": jobs, "score": score}
    commands |= {"report": report, "tables": make_tables}
    try:
        commands[args.op](args)
    except G.GateError as e:
        raise FollowupError(f"停止：{e}") from e


if __name__ == "__main__":
    main()
