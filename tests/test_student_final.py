"""2.3-22 訓練這一邊：兩張表逐訊息的知識包、65 次訓練的清單、訓練前記檔。全部是假資料。"""

import importlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from canfl.student import tables

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
MODULES = (
    "student_rerun_jobs",
    "student_table_teacher",
    "student_retest_eval",
    "student_final",
)
FAMILIES = (
    "correlated_signal",
    "max_speedometer",
    "reverse_light_off",
    "reverse_light_on",
    "fuzzing",
    "accelerator",
)
COUNTS = {"windows": 3, "pairs": 9, "ids": 3, "values": 27}  # 假的表應該數到的


@pytest.fixture
def final(tmp_path, monkeypatch):
    """把家目錄換成暫存資料夾，重新匯入腳本，所有路徑就都在裡面。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    before = {name: sys.modules.pop(name, None) for name in MODULES}
    try:
        module = importlib.import_module("student_final")
        monkeypatch.setattr(module.tables_cli, "EXPECTED", COUNTS)
        yield module
    finally:
        for name, old in before.items():
            sys.modules.pop(name, None)
            if old is not None:
                sys.modules[name] = old


# ---- 清單 ----


def registered():
    """照工作單的表：名稱 → (知識包, 藏起來的類別, 種子)。"""
    new = "student-final-20261231/packs-two-tables-msg"
    old = "student-fm-guided-20261129/K"
    want = {f"T-S1+dense-M-s{s}": (f"{new}/all", None, s) for s in range(5)}
    for s in range(5):
        for f in FAMILIES:
            want[f"T-S1+dense-held-{f}-M-s{s}"] = (f"{new}/{f}", f, s)
            want[f"S1+dense-held-{f}-M-s{s}"] = (f"{old}/{f}", f, s)
    return want


def option(command, flag):
    words = command.split()
    assert words.count(flag) <= 1
    return words[words.index(flag) + 1] if flag in words else None


def check_line(final, line, root):
    name, command = line.split("\t")
    pack, family, seed = registered()[name]
    record, training = command.split(" && PYTHONPATH")[1:]  # 先記檔，再訓練
    assert "scripts/student_final.py inputs" in record and option(record, "--name") == name
    assert Path(option(record, "--to")) == root / "inputs"
    assert "-m canfl.student.fm_train" in training
    want = {
        "--group": "S1+dense",
        "--size": "M",
        "--seed": str(seed),
        "--schedule": "T",
        "--held-family": family,
        "--select-scale": "percentile",
        "--feat": None,
        "--pack-subset": None,
        "--shuffle-targets": None,
        "--exclude-dev-recordings": None,
    }
    assert {k: option(training, k) for k in want} == want
    paths = {
        "--shared": final.rr_jobs.SHARED,
        "--calibration": final.rr_jobs.CALIBRATION,
        "--pack": final.RUNS / pack,
        "--out": root / "runs" / name,
    }
    assert {k: Path(option(training, k)) for k in paths} == paths
    return name


def test_names(final):
    assert set(final.names()) == set(registered()) and len(final.names()) == 65
    kinds = Counter((source, family is not None) for source, family, _ in final.names().values())
    assert kinds == {("tables", False): 5, ("tables", True): 30, ("teacher", True): 30}
    assert final.rr_jobs.FAMILIES == FAMILIES


def test_jobs(final, capsys):
    final.main(["jobs"])
    lines = capsys.readouterr().out.splitlines()
    root = final.RUNS / "student-final-20261231"
    names = [check_line(final, x, root) for x in lines]
    assert names == list(final.names()) and len(set(names)) == 65
    assert not any("--smoke" in x for x in lines)
    final.main(["jobs", "--smoke"])
    lines = capsys.readouterr().out.splitlines()
    assert final.TRIAL.as_posix().endswith("demo-runs/student-final-smoke-20261231")
    assert [check_line(final, x, final.TRIAL) for x in lines] == [
        "T-S1+dense-M-s0",
        "T-S1+dense-held-correlated_signal-M-s0",
        "S1+dense-held-correlated_signal-M-s0",
    ]
    assert all(x.endswith("--select-scale percentile --smoke") for x in lines)


def test_only_the_training_side_is_here(final):
    for op in ("score", "report"):
        with pytest.raises(SystemExit):
            final.main([op])


# ---- 知識包 ----


def windows(rng, n, new=False):
    """128 條訊息的窗，3 個 ID，第 1 個位元組是 10 × ID；``new``：有些是沒出現過的值。"""
    ids = rng.integers(1, 4, (n, 128))
    data = np.zeros((n, 128, 8), np.uint8)
    data[..., 0] = 10 * ids + (rng.random((n, 128)) < 0.1) * new
    data[..., 1] = rng.integers(0, 2, (n, 128)) * (ids > 0)
    return ids, data


@pytest.fixture
def host(final):
    """假的主機資料夾：表、校準窗、12/19 的鎖定檔、shared、7 份老師模型的知識包。"""
    cli, rng = final.tables_cli, np.random.default_rng(0)
    calibration = final.rr_jobs.CALIBRATION
    calibration.parent.mkdir(parents=True)
    ids, data = windows(rng, 9, new=True)
    uids = np.arange(20, 29)
    group = np.array(["rec"] * 9)
    np.savez(
        calibration,
        window_uid=uids,
        can_id=ids,
        data=data,
        label=np.zeros(9, int),
        recording_group=group,
    )
    made = {"calibration_uid_sha256": tables.digest(uids)}
    calibration.with_name("manifest.json").write_text(json.dumps(made), encoding="utf-8")
    cli.OLD_LOCK.parent.mkdir(parents=True)
    lock = {"partial": False, "calibration_sha256": cli.sha(calibration)}
    cli.OLD_LOCK.write_text(json.dumps(lock), encoding="utf-8")
    cli.TABLE.parent.mkdir(parents=True)
    counted = tables.count([windows(rng, 3)])
    assert {"windows": 3, **counted.summary()} == COUNTS
    meta = {"windows": 3, "window_table_hash": "table-hash"}
    meta["calibration_sha256"] = cli.sha(calibration)
    tables.save(cli.TABLE, counted, tables.Alignment(0.0, 1.0, 0.0, 1.0), meta)
    final.rr_jobs.SHARED.mkdir(parents=True)
    for file in cli.SHARED_FILES:
        (final.rr_jobs.SHARED / file).write_text(file, encoding="utf-8")
    union_uids = np.arange(700)[::-1]  # 老師模型每條訊息的分數，原始的那一份
    union = rng.random((700, 128))
    cli.SOURCE_PACKS.mkdir(parents=True)
    np.savez(cli.SOURCE_PACKS / final.UNION, window_uid=union_uids, msg_nll=union)
    for k, name in enumerate(cli.PACK_NAMES):
        pack = cli.SOURCE_PACKS / name
        pack.mkdir(parents=True)
        ids, data = windows(rng, 6, new=True)
        # 沒有照大小排：順序也要一樣。藏起一類的知識包有 4 窗跟 all 一樣（編號 0～3）
        uids = np.arange(6)[::-1] if k == 0 else np.array([100 * k + 1, 3, 2, 100 * k, 1, 0])
        rest = {"ts": np.zeros((6, 128)), "gap_ms": np.ones((6, 128))}
        rest["dlc"] = np.full((6, 128), 8)
        np.savez(pack / "windows.npz", window_uid=uids, can_id=ids, data=data, **rest)
        seen = np.arange(6) % 2 == 0
        msg = union[699 - uids].astype(np.float32)
        top5 = np.sort(msg.astype(float), 1)[:, -5:].mean(1).astype(np.float32)  # 存的是 float32
        np.savez(pack / "fm_scores.npz", window_uid=uids, score_top5=top5, teacher_seen=seen)
        np.savez(pack / "labels.npz", window_uid=uids, is_attack=~seen)
        np.savez(pack / "fm_msg_nll.npz", window_uid=uids, msg_nll=msg)
        np.savez(pack / "fm_feat_msg32.npz", window_uid=uids, feat=np.zeros((6, 128, 32)))
        manifest = {
            "kind": "label-free",
            "held_family": None if name == "all" else name,
            "window_table_hash": "table-hash",
            "window_uid_sha256": tables.digest(uids),
            "pack_size": 6,
            "fm": "made-up-fm",
            "fm_sha256": "0" * 64,
            "pca_explained_share": {},
        }
        (pack / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        old = cli.PACKS / name  # 12/28 做整窗知識包時記下的
        old.mkdir(parents=True)
        record = {
            "table_sha256": cli.sha(cli.TABLE),
            "source_pack_sha256": {f: cli.sha(pack / f) for f in RECORDED},
        }
        (old / "manifest.json").write_text(json.dumps(record), encoding="utf-8")
    write_anchor(final)
    return final


RECORDED = ("windows.npz", "labels.npz", "fm_scores.npz", "manifest.json")  # 12/28 記下的四個檔


def write_anchor(final):
    """12/29 主判的模型訓練前記下的輸入。"""
    cli = final.tables_cli
    paths = {"calibration": final.rr_jobs.CALIBRATION}
    paths |= {f"shared/{f}": final.rr_jobs.SHARED / f for f in cli.SHARED_FILES}
    paths |= {f"pack/{f}": cli.SOURCE_PACKS / "all" / f for f in ("windows.npz", "fm_msg_nll.npz")}
    files = {k: {"path": str(p), "sha256": cli.sha(p)} for k, p in paths.items()}
    final.ANCHOR.parent.mkdir(parents=True, exist_ok=True)
    final.ANCHOR.write_text(json.dumps({"files": files}), encoding="utf-8")


def by_hand(counted, alignment, ids, data):
    """照 2.3-22 第四節一條一條算，不用被測的打分函式。"""
    out = np.zeros(ids.shape)
    spread_o = max(alignment.order_q99 - alignment.order_median, 1)
    spread_v = max(alignment.value_q99 - alignment.value_median, 1)
    for w in range(ids.shape[0]):
        for i in range(ids.shape[1]):
            new = any(not counted.seen[ids[w, i], b, data[w, i, b]] for b in range(8))
            score = (float(new) - alignment.value_median) / spread_v
            if i:
                a, b = int(ids[w, i - 1]), int(ids[w, i])
                seen_pair = counted.pair_count[a * 4096 + b]
                total = counted.pair_count[a * 4096 : (a + 1) * 4096].sum()
                o = -np.log((seen_pair + 1 / counted.nid) / (total + 1))
                score = max(score, (o - alignment.order_median) / spread_o)
            out[w, i] = score
    return out.astype(np.float32)


def snapshot(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*.*")}


def test_packs(host):
    cli = host.tables_cli
    before = snapshot(cli.SOURCE_PACKS)
    table_before = cli.TABLE.read_bytes()
    host.main(["packs"])
    assert snapshot(cli.SOURCE_PACKS) == before and cli.TABLE.read_bytes() == table_before
    counted, _, _ = tables.load(cli.TABLE)
    cal = dict(np.load(host.rr_jobs.CALIBRATION))
    half_a, _ = tables.calibration_halves(9)
    alignment = tables.calibrate_messages(counted, cal["can_id"][half_a], cal["data"][half_a])
    assert sorted(p.name for p in host.PACKS.iterdir()) == sorted(("all", *FAMILIES, host.DONE))
    done = json.loads((host.PACKS / host.DONE).read_text(encoding="utf-8"))
    assert set(done["packs"]) == {"all", *FAMILIES}
    assert done["table_sha256"] == cli.sha(cli.TABLE)
    assert done["source_union_sha256"] == cli.sha(cli.SOURCE_PACKS / host.UNION)
    assert done["calibration_sha256"] == cli.sha(host.rr_jobs.CALIBRATION)
    assert done["shared_sha256"] == {
        f: cli.sha(host.rr_jobs.SHARED / f) for f in ("manifest.json", "local.npz", "dev.npz")
    }
    assert host.OLD_FILES == RECORDED
    for name in ("all", *FAMILIES):
        pack, source = host.PACKS / name, cli.SOURCE_PACKS / name
        assert done["packs"][name] == {
            "held_family": None if name == "all" else name,
            "source_pack": str(source),
            "manifest_sha256": cli.sha(pack / "manifest.json"),
            "windows_sha256": cli.sha(source / "windows.npz"),
            "scores_sha256": cli.sha(pack / "fm_msg_nll.npz"),
            "teacher_scores_sha256": cli.sha(source / "fm_msg_nll.npz"),
            "teacher_manifest_sha256": cli.sha(source / "manifest.json"),
            "teacher_scores_also_in_all": 6 if name == "all" else 4,
            "teacher_scores_union_only": 0 if name == "all" else 2,
        }
        files = ["fm_msg_nll.npz", "labels.npz", "manifest.json", "windows.npz"]
        assert sorted(p.name for p in pack.iterdir()) == files
        for file in ("windows.npz", "labels.npz"):
            assert (pack / file).read_bytes() == (source / file).read_bytes()
        with np.load(pack / "windows.npz") as z:
            uids, ids, data = z["window_uid"], z["can_id"], z["data"]
        with np.load(pack / "fm_msg_nll.npz", allow_pickle=False) as z:
            assert set(z.files) == {"window_uid", "msg_nll"}
            np.testing.assert_array_equal(z["window_uid"], uids)
            msg = z["msg_nll"]
        assert msg.shape == (6, 128) and msg.dtype == np.float32
        np.testing.assert_array_equal(msg, tables.message_scores(counted, alignment, ids, data))
        np.testing.assert_allclose(msg, by_hand(counted, alignment, ids, data), rtol=1e-6)
        assert len(np.unique(msg)) > 2  # 不是只有 0 和 1：順序表真的有用到
        made = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
        assert made["held_family"] == (None if name == "all" else name)
        assert made["window_uid_sha256"] == tables.digest(uids)
        assert (made["kind"], made["pack_size"]) == ("label-free", 6)
        assert made["fm"] == "two-tables"
        assert made["fm_sha256"] == made["table_sha256"] == cli.sha(cli.TABLE)
        assert made["calibration_sha256"] == cli.sha(host.rr_jobs.CALIBRATION)
        assert made["alignment"] == {
            "order_median": alignment.order_median,
            "order_q99": alignment.order_q99,
            "value_median": alignment.value_median,
            "value_q99": alignment.value_q99,
        }
        assert made["formula"] == host.FORMULA and made["formula"].startswith("2.3-22-v1")
        found = [made["score_min"], made["score_max"], made["score_mean"]]
        assert found == pytest.approx([msg.min(), msg.max(), msg.mean(dtype=float)])
        assert made["scores_sha256"] == cli.sha(pack / "fm_msg_nll.npz")
        assert made["source_pack"] == str(source)
        want = ("windows.npz", "labels.npz", "fm_scores.npz", "fm_msg_nll.npz", "manifest.json")
        assert made["source_pack_sha256"] == {f: cli.sha(source / f) for f in want}
        assert (made["source_fm"], made["source_fm_sha256"]) == ("made-up-fm", "0" * 64)
        assert made["source_union_sha256"] == cli.sha(cli.SOURCE_PACKS / host.UNION)
        in_all = 6 if name == "all" else 4
        assert (made["teacher_scores_also_in_all"], made["teacher_scores_union_only"]) == (
            in_all,
            6 - in_all,
        )
        assert "pca_explained_share" not in made
    again = snapshot(host.PACKS)
    with pytest.raises(SystemExit, match="不覆蓋"):
        host.main(["packs"])
    assert snapshot(host.PACKS) == again


def test_packs_need_no_torch(host, tmp_path):
    code = (
        "import sys; sys.modules['torch'] = None\n"  # 之後 import torch 就會出錯
        "import student_final as f\n"
        f"f.tables_cli.EXPECTED = {COUNTS}\n"
        "f.main(['packs'])\n"
    )
    path = os.pathsep.join(map(str, (REPO / "src", SCRIPTS)))
    env = os.environ | {"PYTHONPATH": path, "PYTHONUTF8": "1", "HOME": str(tmp_path)}
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, encoding="utf-8"
    )
    assert done.returncode == 0, done.stderr
    assert (host.PACKS / "accelerator/manifest.json").is_file()


def test_commit_is_the_one_of_the_training_program(final):
    from canfl.teacher import run

    assert final.commit() == run.commit()


def change_npz(path, **changes):
    with np.load(path) as z:
        values = dict(z)
    np.savez(path, **(values | changes))


def record_again(host, name):
    """來源知識包改了以後，把 12/28 的記錄也改掉：測的是後面的檢查。"""
    cli = host.tables_cli
    path = cli.PACKS / name / "manifest.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["source_pack_sha256"] = {f: cli.sha(cli.SOURCE_PACKS / name / f) for f in RECORDED}
    path.write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize("problem", ["counts", "lock", "table", "constant", "uids", "frames"])
def test_nothing_is_written_when_something_is_wrong(host, monkeypatch, problem):
    cli = host.tables_cli
    last = cli.SOURCE_PACKS / cli.PACK_NAMES[-1] / "windows.npz"
    if problem == "counts":
        monkeypatch.setattr(cli, "EXPECTED", COUNTS | {"values": 26})
        message = "do not match"
    elif problem == "lock":
        change_npz(host.rr_jobs.CALIBRATION, extra=np.zeros(1))
        message = "differs from the one locked"
    elif problem == "table":  # 校準檔和鎖定檔一致，但表是用另一份校準檔對齊的
        change_npz(host.rr_jobs.CALIBRATION, extra=np.zeros(1))
        lock = {"partial": False, "calibration_sha256": cli.sha(host.rr_jobs.CALIBRATION)}
        cli.OLD_LOCK.write_text(json.dumps(lock), encoding="utf-8")
        message = "校準檔跟數兩張表時用的不一樣"
    elif problem == "constant":  # 每一條都是沒出現過的 ID，分數全部一樣
        change_npz(last, can_id=np.full((6, 128), 9))
        monkeypatch.setattr(
            tables, "calibrate_messages", lambda *_: tables.Alignment(1e6, 1e6, 0.0, 0.0)
        )
        message = "不能拿來教"
    elif problem == "uids":
        change_npz(last, window_uid=np.arange(6))
        message = "differ from the manifest"
    else:
        ids, data = windows(np.random.default_rng(1), 6, new=True)
        change_npz(last, can_id=ids[:, :64], data=data[:, :64])
        message = "形狀"
    record_again(host, cli.PACK_NAMES[-1])
    write_anchor(host)  # 12/29 的記錄也跟著改：測的是後面的檢查
    with pytest.raises(SystemExit, match=message):
        host.main(["packs"])
    assert not host.PACKS.exists()


# ---- 訓練前記檔 ----

NAMES = (
    "T-S1+dense-M-s0",
    "T-S1+dense-held-fuzzing-M-s1",
    "S1+dense-held-fuzzing-M-s1",
)


def test_inputs_are_written_once_and_compared_afterwards(host, capsys):
    host.main(["packs"])
    folder = host.RUNS / "student-final-20261231/inputs"
    for name in NAMES:
        host.main(["inputs", "--name", name])
        path = folder / f"{name}.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert (saved["name"], saved["group"]) == (name, "S1+dense")
        want = {
            "calibration": host.rr_jobs.CALIBRATION,
            **{f"shared/{f}": host.rr_jobs.SHARED / f for f in host.tables_cli.SHARED_FILES},
            **{
                f"pack/{f}": host.RUNS / registered()[name][0] / f
                for f in ("manifest.json", "windows.npz", "fm_msg_nll.npz")
            },
        }
        assert {k: Path(x["path"]) for k, x in saved["files"].items()} == want
        assert all(x["sha256"] == host.tables_cli.sha(x["path"]) for x in saved["files"].values())
        before = path.read_bytes()
        host.main(["inputs", "--name", name])
        assert "沒有變" in capsys.readouterr().out and path.read_bytes() == before
    assert len(list(folder.iterdir())) == 3  # 沒有留下暫存檔
    (host.rr_jobs.SHARED / "dev.npz").write_text("changed", encoding="utf-8")
    with pytest.raises(SystemExit, match="shared/dev.npz 跟做知識包時記下的不一樣"):
        host.main(["inputs", "--name", NAMES[0]])
    with pytest.raises(SystemExit, match="shared/dev.npz 跟做知識包時記下的不一樣"):
        host.main(["inputs", "--name", "T-S1+dense-M-s3"])  # 還沒記過檔的種子也不能用新的
    assert len(list(folder.iterdir())) == 3 and path.read_bytes() == before


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("file", ["windows.npz", "fm_msg_nll.npz"])
def test_inputs_stop_when_a_pack_file_changed(host, name, file):
    host.main(["packs"])
    path = host.RUNS / registered()[name][0] / file
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(SystemExit, match="跟做知識包時記下的不一樣"):
        host.main(["inputs", "--name", name])
    assert not (host.RUNS / "student-final-20261231/inputs").exists()


def test_inputs_stop_on_a_wrong_name_missing_pack_or_calibration(host):
    with pytest.raises(SystemExit, match="不是登記的 65 個模型"):
        host.main(["inputs", "--name", "S1+dense-M-s0"])  # 2.3-19 練過的
    with pytest.raises(SystemExit, match="讀不到"):
        host.main(["inputs", "--name", NAMES[0]])  # 知識包還沒做
    host.main(["packs"])
    host.rr_jobs.CALIBRATION.write_text("changed", encoding="utf-8")
    with pytest.raises(SystemExit, match="calibration 跟做知識包時記下的不一樣"):
        host.main(["inputs", "--name", NAMES[0]])
    assert not (host.RUNS / "student-final-20261231/inputs").exists()


# ---- 來源是不是原來的那一份（2.3-22 的 Codex 檢查找到的漏洞） ----


def teacher_scores(host, name="fuzzing"):
    return host.tables_cli.SOURCE_PACKS / name / "fm_msg_nll.npz"


def reverse_messages(host):  # 窗編號、每窗最高 5 條的平均都不變，只有窗內順序反過來
    with np.load(teacher_scores(host)) as z:
        change_npz(teacher_scores(host), msg_nll=z["msg_nll"][:, ::-1])
    return "取出來的不一樣"


def one_column(host):  # 會被訓練程式自動展開成每條都一樣
    with np.load(teacher_scores(host)) as z:
        change_npz(teacher_scores(host), msg_nll=z["msg_nll"][:, :1])
    return "窗數 × 128"


def all_the_same(host):
    change_npz(teacher_scores(host), msg_nll=np.ones((6, 128), np.float32))
    return "全部一樣"


def other_order(host):
    with np.load(teacher_scores(host)) as z:
        change_npz(teacher_scores(host), window_uid=z["window_uid"][::-1])
    return "順序跟 windows.npz 不一樣"


def other_table(host):  # 數量一樣、內容不一樣的表：只能靠 12/28 記下的雜湊認出來
    cli = host.tables_cli
    counted, alignment, meta = tables.load(cli.TABLE)
    used = np.flatnonzero(counted.pair_count)
    counted.pair_count[used[0]] += 100
    cli.TABLE.unlink()
    tables.save(cli.TABLE, counted, alignment, meta)
    return "兩張表跟 12/28"


def other_windows(host):
    cli = host.tables_cli
    pack = cli.SOURCE_PACKS / "fuzzing"
    ids, data = windows(np.random.default_rng(5), 6, new=True)
    change_npz(pack / "windows.npz", can_id=ids, data=data)
    return "windows.npz 跟 12/28 記下的不一樣"


def no_old_record(host):
    (host.tables_cli.PACKS / "fuzzing" / "manifest.json").write_text("{}", encoding="utf-8")
    return "沒有 12/28 記下的雜湊"


def no_union(host):
    (host.tables_cli.SOURCE_PACKS / host.UNION).unlink()
    return "讀不到"


@pytest.mark.parametrize(
    "damage",
    [
        reverse_messages,
        one_column,
        all_the_same,
        other_order,
        other_table,
        other_windows,
        no_old_record,
        no_union,
    ],
)
def test_packs_stop_when_a_source_is_not_the_original(host, damage):
    with pytest.raises(SystemExit, match=damage(host)):
        host.main(["packs"])
    assert not host.PACKS.exists()


def replace_folder(src, dest):
    for path in dest.iterdir():
        path.unlink()
    for path in src.iterdir():
        (dest / path.name).write_bytes(path.read_bytes())


def test_inputs_stop_when_a_whole_pack_is_in_the_wrong_folder(host):
    host.main(["packs"])
    replace_folder(host.PACKS / "all", host.PACKS / "fuzzing")  # 沒藏起 fuzzing 的那一份
    with pytest.raises(SystemExit, match="停止"):
        host.main(["inputs", "--name", "T-S1+dense-held-fuzzing-M-s1"])
    with pytest.raises(SystemExit, match="停止"):
        host.main(["inputs", "--name", "S1+dense-held-fuzzing-M-s1"])  # 配對的另一邊也不開始
    assert not (host.RUNS / "student-final-20261231/inputs").exists()


def test_inputs_stop_when_the_teacher_pack_is_another_family(host):
    host.main(["packs"])
    source = host.tables_cli.SOURCE_PACKS
    replace_folder(source / "all", source / "fuzzing")
    with pytest.raises(SystemExit, match="停止"):
        host.main(["inputs", "--name", "S1+dense-held-fuzzing-M-s1"])


KEYS = (
    "held_family",
    "source_pack",
    "manifest_sha256",
    "windows_sha256",
    "scores_sha256",
    "teacher_scores_sha256",
    "teacher_manifest_sha256",
)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("where", ["all", "max_speedometer"])
def test_inputs_stop_when_a_recorded_value_is_missing(host, name, key, where):
    """65 次訓練都要 7 份的紀錄齊全：別份知識包缺一個欄位也不開始。"""
    host.main(["packs"])
    path = host.PACKS / host.DONE
    done = json.loads(path.read_text(encoding="utf-8"))
    del done["packs"][where][key]
    path.write_text(json.dumps(done), encoding="utf-8")
    with pytest.raises(SystemExit, match="缺欄位"):
        host.main(["inputs", "--name", name])


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("key", ["scores_sha256", "source_pack_sha256", "held_family"])
def test_inputs_stop_when_a_manifest_value_is_missing(host, name, key):
    host.main(["packs"])
    path = host.PACKS / "reverse_light_on/manifest.json"
    made = json.loads(path.read_text(encoding="utf-8"))
    del made[key]
    path.write_text(json.dumps(made), encoding="utf-8")
    with pytest.raises(SystemExit, match="停止"):
        host.main(["inputs", "--name", name])


@pytest.mark.parametrize("name", NAMES)
def test_inputs_stop_until_all_seven_packs_are_done(host, name):
    host.main(["packs"])
    (host.PACKS / host.DONE).unlink()  # 像是做到一半
    with pytest.raises(SystemExit, match="讀不到"):
        host.main(["inputs", "--name", name])
    assert not (host.RUNS / "student-final-20261231/inputs").exists()


# ---- 第二次複查找到的（student-final/04-codex-recheck-train） ----


def test_packs_stop_when_union_and_pack_are_both_reversed(host):
    """union 和老師模型的知識包一起改：窗分數算得回來，但跟 K/all 裡同一個窗的不一樣。"""
    cli = host.tables_cli
    with np.load(teacher_scores(host)) as z:
        uids, msg = z["window_uid"], z["msg_nll"].copy()
    row = uids.tolist().index(3)  # 這個窗 all 裡也有
    msg[row] = msg[row, ::-1]
    change_npz(teacher_scores(host), msg_nll=msg)
    with np.load(cli.SOURCE_PACKS / host.UNION) as z:
        union_uids, union = z["window_uid"], z["msg_nll"].copy()
    spot = union_uids.tolist().index(3)
    union[spot] = union[spot, ::-1]
    # all 用同一個窗，所以 all 的分數不改就會先被 union 擋下來：這裡連 12/29 的記錄一起看
    with pytest.raises(SystemExit, match="取出來的不一樣|同一個窗的分數不一樣"):
        change_npz(cli.SOURCE_PACKS / host.UNION, msg_nll=union)
        host.main(["packs"])
    assert not host.PACKS.exists()


def test_packs_stop_when_all_differs_from_the_record_of_the_main_models(host):
    """K/all 每條訊息的分數、union、12/28 的窗分數都一起改，12/29 記下的雜湊還是認得出來。"""
    cli = host.tables_cli
    path = cli.SOURCE_PACKS / "all" / "fm_msg_nll.npz"
    with np.load(path) as z:
        change_npz(path, msg_nll=z["msg_nll"][:, ::-1])
    with np.load(cli.SOURCE_PACKS / host.UNION) as z:
        union_uids, union = z["window_uid"], z["msg_nll"].copy()
    rows = 699 - np.arange(6)
    assert union_uids[rows].tolist() == list(range(6))
    union[rows] = union[rows, ::-1]
    change_npz(cli.SOURCE_PACKS / host.UNION, msg_nll=union)
    with pytest.raises(SystemExit, match="fm_msg_nll.npz 跟 12/29 主判的模型訓練前記下的不一樣"):
        host.main(["packs"])
    host.ANCHOR.unlink()
    with pytest.raises(SystemExit, match="沒有 12/29 記下的雜湊"):
        host.main(["packs"])
    assert not host.PACKS.exists()


def test_packs_stop_when_the_window_scores_cannot_be_reproduced(host):
    cli = host.tables_cli
    path = cli.SOURCE_PACKS / "fuzzing" / "fm_scores.npz"
    with np.load(path) as z:
        top5 = z["score_top5"].copy()
    top5[2] += 2e-5
    change_npz(path, score_top5=top5)
    record_again(host, "fuzzing")  # 連 12/28 的記錄都一起改了
    with pytest.raises(SystemExit, match="算不回"):
        host.main(["packs"])
    top5[2] -= 1.2e-5  # 在容許的誤差裡
    change_npz(path, score_top5=top5)
    record_again(host, "fuzzing")
    host.main(["packs"])


@pytest.mark.parametrize("when", ["checking", "writing"])
def test_packs_stop_when_a_source_changes_while_they_are_made(host, monkeypatch, when):
    """先算雜湊、查完再算一次：中間被換成全部一樣的分數，不會被記成正確的。"""
    real = {"checking": tables.message_scores, "writing": host.tables_cli.write_json}[when]
    calls = []

    def swap(*args, **kwargs):
        calls.append(1)
        if len(calls) == 7:  # 檢查到最後一份，或寫到最後一份
            change_npz(teacher_scores(host), msg_nll=np.ones((6, 128), np.float32))
        return real(*args, **kwargs)

    if when == "checking":
        monkeypatch.setattr(tables, "message_scores", swap)
    else:
        monkeypatch.setattr(host.tables_cli, "write_json", swap)
    with pytest.raises(SystemExit, match="被換掉"):
        host.main(["packs"])
    assert not (host.PACKS / host.DONE).exists()  # 沒有完成標記，訓練不會開始
    assert host.PACKS.exists() == (when == "writing")
    if when == "writing":
        with pytest.raises(SystemExit, match="讀不到"):
            host.main(["inputs", "--name", "S1+dense-held-fuzzing-M-s1"])


def test_inputs_stop_when_packs_are_gone_although_the_record_is_complete(host):
    host.main(["packs"])
    for name in FAMILIES:
        for path in (host.PACKS / name).iterdir():
            if name != "fuzzing" or path.name != "manifest.json":
                path.unlink()
    with pytest.raises(SystemExit, match="讀不到"):
        host.main(["inputs", "--name", "T-S1+dense-M-s0"])  # 只用 all，也要 7 份都在
    with pytest.raises(SystemExit, match="讀不到"):
        host.main(["inputs", "--name", "S1+dense-held-fuzzing-M-s1"])  # 配對的另一邊不見了
    done = json.loads((host.PACKS / host.DONE).read_text(encoding="utf-8"))
    done["packs"] = {"all": done["packs"]["all"]}
    (host.PACKS / host.DONE).write_text(json.dumps(done), encoding="utf-8")
    with pytest.raises(SystemExit, match="不是登記的 7 份"):
        host.main(["inputs", "--name", "T-S1+dense-M-s0"])


@pytest.mark.parametrize("side", ["tables", "teacher"])
def test_inputs_stop_when_scores_and_the_record_changed_but_not_the_manifest(host, side):
    host.main(["packs"])
    cli = host.tables_cli
    folder = (host.PACKS if side == "tables" else cli.SOURCE_PACKS) / "fuzzing"
    change_npz(folder / "fm_msg_nll.npz", msg_nll=np.ones((6, 128), np.float32))
    done = json.loads((host.PACKS / host.DONE).read_text(encoding="utf-8"))
    key = "scores_sha256" if side == "tables" else "teacher_scores_sha256"
    done["packs"]["fuzzing"][key] = cli.sha(folder / "fm_msg_nll.npz")
    (host.PACKS / host.DONE).write_text(json.dumps(done), encoding="utf-8")
    for name in NAMES:  # 連只用 all 的也不開始
        with pytest.raises(SystemExit, match="分數 跟做知識包時記下的不一樣"):
            host.main(["inputs", "--name", name])
