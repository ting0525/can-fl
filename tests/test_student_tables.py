"""The two counting tables (control for the Student retest). Made-up data only; no torch needed."""

import ast
import hashlib
import importlib
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from canfl.student import tables

ROOT = Path(__file__).parents[1]


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("student_table_teacher")


def window(ids, first_bytes=None):
    """One window: byte 0 is 10 for ID 1, 20 for ID 2, 30 for ID 3; the other bytes are 0."""
    data = np.zeros((len(ids), 8), np.uint8)
    data[:, 0] = [10 * i for i in ids] if first_bytes is None else first_bytes
    return np.array(ids), data


def stack(*windows):
    return tuple(np.stack(x) for x in zip(*windows, strict=True))


# Two normal windows. Pairs: (1,1) once, (1,2) five times, (2,1) four times, so the rows are
# row[1] = 6 and row[2] = 4. IDs {1, 2}, so nid = 3. ID 2 was seen with byte 0 = 20 and 21.
NORMAL = stack(
    window([1, 2, 1, 2, 1, 2]),
    window([1, 1, 2, 1, 2, 1], [10, 10, 20, 10, 21, 10]),
)


def nll(times, row, nid=3):
    return -math.log((times + 1 / nid) / (row + 1))


@pytest.fixture
def counted():
    return tables.count([NORMAL])


def test_counts_of_the_hand_example(counted):
    code = tables.ID_LIMIT
    assert counted.pair_count[[code + 1, code + 2, 2 * code + 1]].tolist() == [1, 5, 4]
    assert counted.row[[1, 2, 3]].tolist() == [6, 4, 0]
    assert counted.nid == 3
    # ID 1: (byte 0 = 10) + seven zero positions = 8; ID 2: {20, 21} + seven zeros = 9
    assert counted.summary() == {"pairs": 3, "ids": 2, "values": 17}
    one_by_one = tables.count([(NORMAL[0][i : i + 1], NORMAL[1][i : i + 1]) for i in range(2)])
    np.testing.assert_array_equal(one_by_one.pair_count, counted.pair_count)
    np.testing.assert_array_equal(one_by_one.seen, counted.seen)


def test_three_scores_of_a_third_window(counted):
    # seven frames give six pairs: (1,2) (2,1) (1,1) (1,2) (2,2) (2,3); the top five drop (2,1)
    ids, data = window([1, 2, 1, 1, 2, 2, 3])
    data[2, 0] = 20  # ID 1 with a value that only ID 2 had
    data[4, 0], data[4, 3] = 77, 5  # two new bytes in one frame still count as one frame
    ids, data = ids[None], data[None]
    order = sorted([nll(5, 6), nll(4, 4), nll(1, 6), nll(5, 6), nll(0, 4), nll(0, 4)])[-5:]
    assert tables.order_scores(counted, ids)[0] == pytest.approx(sum(order) / 5)
    assert tables.value_scores(counted, ids, data)[0] == 3  # frames 2, 4 and the unseen ID 3
    alignment = tables.Alignment(1.0, 3.0, 0.0, 0.0)
    out = tables.scores(counted, alignment, ids, data)
    assert out["both"][0] == pytest.approx(max((sum(order) / 5 - 1) / 2, 3.0))


def test_unseen_pair_of_known_ids(counted):
    ids, data = stack(window([2, 2, 2, 2, 2, 2]))
    assert tables.order_scores(counted, ids)[0] == pytest.approx(nll(0, 4))
    assert tables.value_scores(counted, ids, data)[0] == 0


def test_unseen_ids(counted):
    ids, data = stack(window([3, 3, 3, 3, 3, 3]))
    assert tables.order_scores(counted, ids)[0] == pytest.approx(math.log(3))  # (0 + 1/3) / 1
    assert tables.value_scores(counted, ids, data)[0] == 6


def test_everything_seen(counted):
    ids, data = NORMAL
    first = [nll(5, 6), nll(4, 4), nll(5, 6), nll(4, 4), nll(5, 6)]
    second = [nll(1, 6), nll(5, 6), nll(4, 4), nll(5, 6), nll(4, 4)]
    np.testing.assert_allclose(tables.order_scores(counted, ids), [np.mean(first), np.mean(second)])
    np.testing.assert_array_equal(tables.value_scores(counted, ids, data), [0, 0])


def test_alignment_and_the_floor_of_the_denominator(counted):
    values = np.arange(101.0)  # median 50, q99 99
    np.testing.assert_allclose(tables.align([50, 99, 148], 50, 99), [0, 1, 2])
    assert np.quantile(values, 0.99) == 99
    np.testing.assert_allclose(tables.align([0, 3], 0, 0.2), [0, 3])  # span below 1 becomes 1
    ids, data = NORMAL
    alignment = tables.calibrate(counted, ids, data)
    order = tables.order_scores(counted, ids)
    assert alignment.order_median == pytest.approx(order.mean())  # median of two
    assert alignment.order_q99 == pytest.approx(np.quantile(order, 0.99))
    assert (alignment.value_median, alignment.value_q99) == (0, 0)


def test_save_and_load(counted, tmp_path):
    alignment = tables.Alignment(0.5, 2.0, 0.0, 1.0)
    path = tmp_path / "t.npz"
    tables.save(path, counted, alignment, {"windows": 2})
    again, loaded, meta = tables.load(path)
    np.testing.assert_array_equal(again.pair_count, counted.pair_count)
    np.testing.assert_array_equal(again.seen, counted.seen)
    assert (loaded, meta) == (alignment, {"windows": 2})
    with pytest.raises(FileExistsError):
        tables.save(path, counted, alignment, {})


def test_bad_input_is_refused():
    ids, data = stack(window([1, 2]))
    with pytest.raises(ValueError, match="IDs must be in"):
        tables.count([(ids + 4095, data)])
    with pytest.raises(ValueError, match="0..255"):
        tables.count([(ids, data.astype(np.int16) - 1)])


def from_source(module, *names):
    """Run selected top-level definitions of a module that imports torch, without torch."""
    tree = ast.parse((ROOT / "src/canfl/student" / module).read_text(encoding="utf-8"))
    keep = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in names)
    ]
    space = {"np": np, "hashlib": hashlib}
    exec(compile(ast.Module(keep, []), module, "exec"), space)
    return space


def test_halves_and_digest_match_the_training_code():
    train = from_source("fm_train.py", "CAL_SEED", "calibration_halves")
    for mine, theirs in zip(
        tables.calibration_halves(8334), train["calibration_halves"](8334), strict=True
    ):
        np.testing.assert_array_equal(mine, theirs)
    uid_digest = from_source("data.py", "uid_digest")["uid_digest"]
    assert tables.digest([3, 1, 2]) == uid_digest([3, 1, 2])


def test_counts_that_differ_stop_the_fit(script):
    script.check_counts(dict(script.EXPECTED))
    with pytest.raises(SystemExit, match="do not match"):
        script.check_counts({**script.EXPECTED, "values": 22561})


# ---------- packs ----------


def make_source(script, folder, table_hash="table-hash"):
    """Seven made-up packs with the files of the real ones (features included)."""
    rng = np.random.default_rng(0)
    for name in script.PACK_NAMES:
        pack = folder / name
        pack.mkdir(parents=True)
        uids = np.arange(100, 108)
        ids = rng.integers(1, 4, (8, 6))
        data = np.zeros((8, 6, 8), np.uint8)
        data[..., 0] = rng.integers(10, 13, (8, 6)) * ids
        np.savez(
            pack / "windows.npz",
            window_uid=uids,
            ts=np.zeros((8, 6)),
            can_id=ids,
            dlc=np.full((8, 6), 8),
            data=data,
            gap_ms=np.ones((8, 6)),
        )
        seen = np.arange(8) % 2 == 0
        np.savez(
            pack / "fm_scores.npz", window_uid=uids, score_top5=rng.random(8), teacher_seen=seen
        )
        np.savez(pack / "labels.npz", window_uid=uids, is_attack=~seen)
        np.savez(pack / "fm_feat_msg32.npz", window_uid=uids, feat=np.zeros((8, 6, 32)))
        np.savez(pack / "pca.npz", msg_mean=np.zeros(3))
        manifest = {
            "kind": "label-free",
            "held_family": None if name == "all" else name,
            "window_table_hash": table_hash,
            "window_uid_sha256": tables.digest(uids),
            "pack_size": 8,
            "fm": "made-up-fm",
            "fm_sha256": "0" * 64,
            "pca_explained_share": {},
        }
        (pack / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def table_file(counted, tmp_path):
    path = tmp_path / "two-tables.npz"
    alignment = tables.calibrate(counted, *NORMAL)
    tables.save(path, counted, alignment, {"window_table_hash": "table-hash"})
    return path


def snapshot(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_new_packs_read_like_the_training_code_reads_them(script, table_file, tmp_path):
    source, out = tmp_path / "K", tmp_path / "packs"
    make_source(script, source)
    before = snapshot(source)
    script.make_packs(source, table_file, out, "commit")
    assert snapshot(source) == before
    counted, alignment, _ = tables.load(table_file)
    for name in script.PACK_NAMES:
        pack = out / name
        assert sorted(p.name for p in pack.iterdir()) == [
            "fm_scores.npz",
            "labels.npz",
            "manifest.json",
            "windows.npz",
        ]
        for file in ("windows.npz", "labels.npz"):
            assert (pack / file).read_bytes() == (source / name / file).read_bytes()
        # the steps of fm_train.train for S1+score: manifest, uid digest, exact score fields
        manifest = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
        with np.load(pack / "windows.npz", allow_pickle=False) as z:
            assert set(z.files) == {"window_uid", "ts", "can_id", "dlc", "data", "gap_ms"}
            uids, ids, data = z["window_uid"], z["can_id"], z["data"]
        assert tables.digest(uids) == manifest["window_uid_sha256"]
        with np.load(pack / "fm_scores.npz", allow_pickle=False) as z:
            assert set(z.files) == {"window_uid", "score_top5", "teacher_seen"}
            np.testing.assert_array_equal(z["window_uid"], uids)
            raw = z["score_top5"].astype(np.float32)
        target = (raw - raw.mean()) / raw.std()
        assert raw.std() > 0 and np.isfinite(target).all()
        np.testing.assert_allclose(
            raw, tables.scores(counted, alignment, ids, data)["both"], rtol=1e-6
        )
        assert manifest["fm_sha256"] == manifest["table_sha256"] == script.sha(table_file)
        assert manifest["source_pack_sha256"]["manifest.json"] == script.sha(
            source / name / "manifest.json"
        )
        assert manifest["scores_sha256"] == script.sha(pack / "fm_scores.npz")
        assert "pca_explained_share" not in manifest
    with pytest.raises(SystemExit, match="never overwritten"):
        script.make_packs(source, table_file, out, "commit")


@pytest.mark.parametrize("problem", ["uids", "table", "constant"])
def test_a_bad_source_pack_writes_nothing(script, table_file, tmp_path, problem):
    source, out = tmp_path / "K", tmp_path / "packs"
    make_source(script, source, "other-hash" if problem == "table" else "table-hash")
    last = source / script.PACK_NAMES[-1]
    with np.load(last / "windows.npz") as z:
        windows = dict(z)
    if problem == "uids":
        windows["window_uid"] = windows["window_uid"][::-1]
    if problem == "constant":
        windows["can_id"][:] = 1
        windows["data"][:] = 0
        windows["data"][..., 0] = 10
    np.savez(last / "windows.npz", **windows)
    with pytest.raises(SystemExit):
        script.make_packs(source, table_file, out, "commit")
    assert not out.exists()


# ---------- inputs ----------


def test_pack_files_are_those_that_fm_train_reads(script):
    """Checked against the source of fm_train, which imports torch."""
    text = (ROOT / "src/canfl/student/fm_train.py").read_text(encoding="utf-8")
    groups = from_source("fm_train.py", "GROUPS")["GROUPS"]
    for group, files in script.PACK_FILES.items():
        score, feat, label, _ = groups[group]
        want = ["manifest.json", "windows.npz"] if score or feat or label else []
        want += ["fm_scores.npz"] * score + ["labels.npz"] * label + ["fm_feat_msg32.npz"] * feat
        assert sorted(files) == sorted(want)
    reads = {
        node.right.value if isinstance(node.right, ast.Constant) else ast.unparse(node.right)
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Div)
        and ast.unparse(node.left) in ("args.pack", "args.shared")
    }
    # fm_msg_nll.npz is only for main-dense, which is not trained here
    assert reads == {
        *("manifest.json", "local.npz", "dev.npz", "windows.npz", "fm_scores.npz", "labels.npz"),
        *("fm_msg_nll.npz", "f'fm_feat_{args.feat}.npz'"),
    }


@pytest.fixture
def trainable(script, table_file, tmp_path, monkeypatch):
    """Everything ``inputs`` reads, below a made-up ``student-road/runs``."""
    runs = tmp_path / "runs"
    names = ("ROOT", "PACKS", "TRAINED", "INPUTS", "SOURCE_PACKS", "OLD_LOCK")
    for owner, keys in ((script, names), (script.rr, ("SHARED", "CALIBRATION"))):
        for key in keys:
            monkeypatch.setattr(owner, key, runs / getattr(owner, key).relative_to(script.rr.RUNS))
    monkeypatch.setattr(script.rr, "RUNS", runs)
    monkeypatch.setattr(script.describe_inputs, "__defaults__", (runs, script.sha))
    make_source(script, script.SOURCE_PACKS)
    script.make_packs(script.SOURCE_PACKS, table_file, script.PACKS, "commit")
    script.rr.SHARED.mkdir(parents=True)
    for file in script.SHARED_FILES:
        (script.rr.SHARED / file).write_text(file)
    script.rr.CALIBRATION.parent.mkdir(parents=True)
    script.rr.CALIBRATION.write_text("calibration")
    script.OLD_LOCK.parent.mkdir(parents=True)
    lock = {"partial": False, "calibration_sha256": script.sha(script.rr.CALIBRATION)}
    script.OLD_LOCK.write_text(json.dumps(lock), encoding="utf-8")
    return script


def record(script, monkeypatch, name, pack=None, *extra):
    run_script(
        script, monkeypatch, "inputs", "--name", name, *(["--pack", pack] if pack else []), *extra
    )


def test_inputs_are_written_once_and_compared_afterwards(trainable, monkeypatch, tmp_path, capsys):
    script = trainable
    packs = {"main-M-s3": script.SOURCE_PACKS / "all", "C-M-s4": script.SOURCE_PACKS / "all"}
    packs |= {"S1-M-s3": None, "fuzzing-tables-S1+score-M-s0": script.PACKS / "fuzzing"}
    for name, pack in packs.items():
        record(script, monkeypatch, name, pack)
        path = script.INPUTS / f"{name}.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["pack"] == (str(pack) if pack else None)
        group = saved["group"]
        assert set(saved["files"]) == {
            "calibration",
            *(f"shared/{f}" for f in script.SHARED_FILES),
            *(f"pack/{f}" for f in script.PACK_FILES[group]),
        }
        for file in saved["files"].values():
            assert file["sha256"] == script.sha(file["path"])
        before = path.read_bytes()
        record(script, monkeypatch, name, pack)
        assert "unchanged" in capsys.readouterr().out and path.read_bytes() == before
    assert len(list(script.INPUTS.iterdir())) == 4  # no temporary files left
    record(script, monkeypatch, "S1-M-s3", None, "--to", tmp_path / "trial")
    assert (tmp_path / "trial/S1-M-s3.json").is_file()
    (script.rr.SHARED / "dev.npz").write_text("changed")
    before = (script.INPUTS / "S1-M-s3.json").read_bytes()
    with pytest.raises(SystemExit, match="inputs changed"):
        record(script, monkeypatch, "S1-M-s3")
    assert (script.INPUTS / "S1-M-s3.json").read_bytes() == before


@pytest.mark.parametrize(
    ("name", "folder", "file", "message"),
    [
        ("S1+score-M-s3", "SOURCE_PACKS", "fm_scores.npz", "fm_scores.npz differ"),
        ("C-M-s3", "SOURCE_PACKS", "labels.npz", "labels.npz differ"),
        ("tables-S1+score-M-s0", "PACKS", "fm_scores.npz", "fm_scores.npz differ"),
        ("tables-S1+score-M-s0", "PACKS", "windows.npz", "windows.npz differ"),
    ],
)
def test_inputs_stop_when_a_pack_file_changed(trainable, monkeypatch, name, folder, file, message):
    pack = getattr(trainable, folder) / "all"
    (pack / file).write_text("changed")
    with pytest.raises(SystemExit, match=message):
        record(trainable, monkeypatch, name, pack)
    assert not trainable.INPUTS.exists()


def test_inputs_stop_on_wrong_calibration_lock_name_or_pack(trainable, monkeypatch):
    script = trainable
    with pytest.raises(SystemExit, match="not one of the 43"):
        record(script, monkeypatch, "main-M-s0", script.SOURCE_PACKS / "all")
    with pytest.raises(SystemExit, match="a pack is needed"):
        record(script, monkeypatch, "main-M-s3")
    with pytest.raises(SystemExit, match="a pack is needed"):
        record(script, monkeypatch, "S1-M-s3", script.SOURCE_PACKS / "all")
    manifest = script.PACKS / "all/manifest.json"
    old = json.loads(manifest.read_text(encoding="utf-8"))
    del old["scores_sha256"]
    manifest.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(SystemExit, match="fm_scores.npz differ"):
        record(script, monkeypatch, "tables-S1+score-M-s0", script.PACKS / "all")
    lock = json.loads(script.OLD_LOCK.read_text(encoding="utf-8"))
    script.OLD_LOCK.write_text(json.dumps(lock | {"partial": True}), encoding="utf-8")
    with pytest.raises(SystemExit, match="partial lock"):
        record(script, monkeypatch, "S1-M-s3")
    script.OLD_LOCK.write_text(json.dumps(lock), encoding="utf-8")
    script.rr.CALIBRATION.write_text("changed")
    with pytest.raises(SystemExit, match="calibration file differs"):
        record(script, monkeypatch, "S1-M-s3")
    assert not script.INPUTS.exists()


# ---------- score ----------


def test_scores_have_the_layout_of_the_student_scores(script, table_file, tmp_path):
    counted, alignment, _ = tables.load(table_file)
    ids, data = stack(*[window([1, 2, 1, 2, 1, 2])] * 5, window([3, 3, 3, 3, 3, 3]))
    calibration = {"can_id": ids, "data": data, "recording_group": np.array(list("abcdef"))}
    part = {
        "uid": np.arange(6),
        "can_id": ids,
        "data": data,
        "label": np.zeros(6, int),
        "recording": np.array(list("abcdef")),
        "bench": np.ones(6, bool),
    }
    out = tmp_path / "scores-out"
    script.write_scores(
        out,
        counted,
        alignment,
        calibration,
        {"dev": part, "test": part},
        {"some_masquerade": (ids, data)},
        {"smoke": False},
    )
    with np.load(out / "scores" / "two-tables.npz") as z:
        assert set(z.files) == {
            "cal_a|head",
            "cal_b|head",
            "dev|head",
            "test|head",
            "rec|some_masquerade|head",
        }
        both = tables.scores(counted, alignment, ids, data)["both"]
        np.testing.assert_allclose(z["dev|head"], both, rtol=1e-6)
        half_a, half_b = tables.calibration_halves(6)
        np.testing.assert_allclose(z["cal_a|head"], both[half_a], rtol=1e-6)
        np.testing.assert_allclose(z["cal_b|head"], both[half_b], rtol=1e-6)
    with np.load(out / "windows.npz") as z:
        assert set(z.files) == {
            *(f"{p}_{k}" for p in ("dev", "test") for k in ("uid", "label", "recording", "bench")),
            "cal_a_recording",
            "cal_b_recording",
        }


# ---------- jobs ----------


def options(command):
    """``--flag value`` pairs of one training command."""
    words = command.split("canfl.student.fm_train ")[1].split()
    return dict(zip(words[::2], words[1::2], strict=True))


def parsed(lines):
    return dict(line.split("\t", 1) for line in lines)


def test_job_list_counts_names_and_folders(script, capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["x", "jobs"])
    script.main()
    lines = capsys.readouterr().out.strip().split("\n")
    jobs = parsed(lines)
    assert len(lines) == len(jobs) == 8 + 5 + 30 == 43
    assert len(script.more_seed_jobs()) == 8 and len(script.table_jobs(script.PACKS)) == 35
    outs = [Path(options(c)["--out"]) for c in jobs.values()]
    assert len(set(outs)) == len(outs)
    for name, out in zip(jobs, outs, strict=True):
        assert out == script.ROOT / "runs" / name
    assert script.ROOT not in (script.rr.STUDY, script.rr.RR)
    held = [options(c) for c in jobs.values() if "--held-family" in c]
    assert len(held) == 30
    names = {"main-M-s3", "S1+score-M-s4", "tables-S1+score-M-s0", "fuzzing-tables-S1+score-M-s4"}
    assert names <= set(jobs)
    for o in held:
        assert Path(o["--pack"]) == script.PACKS / o["--held-family"]
    assert all(options(c)["--select-scale"] == "percentile" for c in jobs.values())


def original(monkeypatch, capsys, *argv):
    """The job list that produced seeds 0-2 (2.3-12), by (group, seed, held family)."""
    old = importlib.import_module("student_fm_jobs")
    monkeypatch.setattr("sys.argv", ["x", *argv, "--feat", "msg32", "--schedule", "T"])
    old.main()
    out = {}
    for command in parsed(capsys.readouterr().out.strip().split("\n")).values():
        o = options(command)
        if o["--size"] == "M":
            out[o["--group"], o["--seed"], o.get("--held-family")] = o
    return out


def test_settings_equal_those_of_seeds_0_to_2(script, monkeypatch, capsys):
    seen = original(monkeypatch, capsys, "c1b")
    held = original(monkeypatch, capsys, "c2loo", "--size", "M", "--groups", "S1+score")

    def same(new, old):
        new, old = dict(new), dict(old)
        assert new.pop("--select-scale") == "percentile"
        for o in (new, old):
            o.pop("--out")
            o.pop("--seed")
        assert new == old

    for command in parsed(script.more_seed_jobs()).values():
        o = options(command)
        same(o, seen[o["--group"], "0", None])
    packs = script.SOURCE_PACKS
    for command in parsed(script.table_jobs(packs)).values():  # only the pack folder differs
        o = options(command)
        family = o.get("--held-family")
        same(o, held["S1+score", "0", family] if family else seen["S1+score", "0", None])


def printed(script, monkeypatch, capsys, *argv):
    monkeypatch.setattr("sys.argv", ["x", *argv])
    script.main()
    return capsys.readouterr().out


def test_trial_jobs_cover_every_kind_and_write_elsewhere(script, monkeypatch, capsys):
    trial = parsed(printed(script, monkeypatch, capsys, "jobs", "--smoke").strip().split("\n"))
    real = parsed(script.more_seed_jobs() + script.table_jobs(script.PACKS))
    assert list(trial) == [
        *("main-M-s3", "C-M-s3", "S1-M-s3", "S1+score-M-s3"),
        *("tables-S1+score-M-s0", "correlated_signal-tables-S1+score-M-s0"),
    ]
    for name, command in trial.items():
        assert str(script.ROOT / "runs") not in command and "demo-runs" in command
        same = command.replace(str(script.TRIAL / name), str(script.TRAINED / name))
        record, training = real[name].split(" && cd ")
        assert same == f"{record} --to {script.TRIAL / 'inputs'} && cd {training} --smoke"


def test_every_job_records_its_inputs_first(script):
    code = f"cd {script.Path(script.__file__).resolve().parents[1]} && PYTHONPATH=src "
    code += f"HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 {script.rr.PYTHON}"
    for name, command in script_jobs(script).items():
        first, second = command.split(" && cd ")
        pack = options(command).get("--pack")
        want = f"{code} scripts/student_table_teacher.py inputs --name {name}"
        assert first == want + (f" --pack {pack}" if pack else "")
        assert f"cd {second}".startswith(f"{code} -m canfl.student.fm_train ")


def test_exam_models_file(script, monkeypatch, capsys):
    text = printed(script, monkeypatch, capsys, "models")
    saved = (ROOT / "docs/steps/2.3-18-exam-models.txt").read_bytes().decode("utf-8")
    assert saved == text
    names = text.split()
    assert len(set(names)) == len(names) == 103
    trained = {f"student-retest-20261228/runs/{n}" for n in script_jobs(script)}
    old = {n for n in names if n.startswith("student-fm-guided-20261129/C2-loo/")}
    assert set(names) == trained | old and (len(trained), len(old)) == (43, 60)
    assert all("-S1+score-M-s" in n for n in names[43:73])
    assert all("-main-M-s" in n for n in names[73:])
    assert names[73] == "student-fm-guided-20261129/C2-loo/correlated_signal-main-M-s0"


def script_jobs(script):
    return parsed(script.more_seed_jobs() + script.table_jobs(script.PACKS))


def test_groups_file(script, monkeypatch, capsys):
    text = printed(script, monkeypatch, capsys, "groups")
    path = ROOT / "docs/steps/2.3-18-groups.json"
    assert path.read_bytes().decode("utf-8") == text
    cli = importlib.import_module("student_gates")
    gates = cli.load_groups(path)
    assert cli.load_roles(path, gates) == {"teacher": "S1+score", "labels": "C", "none": "S1"}
    assert list(gates) == ["main", "C", "S1", "S1+score", "tables-S1+score", "two-tables"]
    new, old = "student-retest-20261228__runs__", "student-fm-guided-20261129__C1b__"
    for name in ("main", "C", "S1", "S1+score"):
        want = {s: f"{old if s < 3 else new}{name}-M-s{s}" for s in range(5)}
        assert gates[name]["runs"] == want
    assert gates["tables-S1+score"]["runs"] == {s: f"{new}tables-S1+score-M-s{s}" for s in range(5)}
    assert gates["two-tables"]["runs"] == {None: "two-tables"}
    assert gates["two-tables"]["scores"] == ("head",)
    exam = {n.replace("/", "__") for n in script.exam_models()}
    used = {r for g in gates.values() for r in g["runs"].values() if r.startswith(new)}
    assert used <= exam and len(used) == 13


# ---------- fit and score end to end, with stand-ins for the modules that need torch ----------


def stand_in(monkeypatch, name, **values):
    package, _, leaf = name.rpartition(".")
    module = types.ModuleType(name)
    module.__dict__.update(values)
    monkeypatch.setitem(sys.modules, name, module)
    if package:
        monkeypatch.setattr(importlib.import_module(package), leaf, module, raising=False)


class Frames(types.SimpleNamespace):
    def __len__(self):
        return len(self.can_id)


@pytest.fixture
def road(script, monkeypatch, tmp_path):
    """Ten made-up windows: 0-1 public normal (the hand example), 2-5 dev, 4-9 test."""
    ids, data = stack(*[window([1, 2, 1, 2, 1, 2])] * 10)
    ids[:2], data[:2] = NORMAL
    ids[9] = 3
    table = np.zeros(10, [("seg", "i4"), ("label", "i1")])
    context = types.SimpleNamespace(
        hash="table-hash",
        public_normal=np.arange(10) < 2,
        dev=np.arange(2, 6),
        test=np.arange(4, 10),
        table=table,
        recordings=np.array(["rec"] * 10),
        segments=[types.SimpleNamespace(dyno=True, frames=Frames(can_id=ids[0], data=data[0]))],
        raw=lambda rows: {"window_uid": rows, "can_id": ids[rows], "data": data[rows]},
    )
    stand_in(
        monkeypatch,
        "canfl.student.data",
        RoadWindows=types.SimpleNamespace(load=lambda: context),
        uid_digest=tables.digest,
    )
    stand_in(monkeypatch, "canfl.teacher.run", commit=lambda: "commit")
    stand_in(monkeypatch, "canfl.teacher.capture", tile=lambda n, size: np.array([0]))
    stand_in(
        monkeypatch,
        "student_fm_test",
        masquerade_recordings=lambda c: {
            "in_test": {"seg": 0, "part": "test"},
            "in_public": {"seg": 0, "part": "public"},
        },
    )
    monkeypatch.setattr(script, "WINDOW", 6)
    monkeypatch.setattr(script, "EXPECTED", {"windows": 2, "pairs": 3, "ids": 2, "values": 17})
    calibration = tmp_path / "calibration.npz"
    uids = np.arange(20, 26)
    np.savez(
        calibration,
        window_uid=uids,
        can_id=ids[:6],
        data=data[:6],
        label=np.zeros(6, int),
        recording_group=np.array(["rec"] * 6),
    )
    manifest = {
        "window_table_hash": "table-hash",
        "calibration_uid_sha256": tables.digest(uids),
        "dev_uid_sha256": tables.digest(context.dev),
        "test_uid_sha256": tables.digest(context.test),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(script, "OLD_LOCK", tmp_path / "lock.json")
    write_lock(script, script.sha(calibration))
    return calibration


def write_lock(script, digest, partial=False):
    lock = {"partial": partial, "calibration_sha256": digest}
    script.OLD_LOCK.write_text(json.dumps(lock), encoding="utf-8")


def run_script(script, monkeypatch, *argv):
    monkeypatch.setattr("sys.argv", ["x", *map(str, argv)])
    script.main()


def test_fit_then_score(script, road, monkeypatch, tmp_path):
    table = tmp_path / "out" / "two-tables.npz"
    run_script(script, monkeypatch, "fit", "--calibration", road, "--out", table)
    counted, _, meta = tables.load(table)
    assert counted.summary() == {"pairs": 3, "ids": 2, "values": 17}
    assert meta["calibration_sha256"] == script.sha(road)
    common = ("score", "--table", table, "--calibration", road, "--out")
    for smoke, windows, names in ((True, 4, ["in_public"]), (False, 6, ["in_public", "in_test"])):
        out = tmp_path / f"scores-{smoke}"
        run_script(script, monkeypatch, *common, out, *(["--smoke"] if smoke else []))
        with np.load(out / "scores" / "two-tables.npz") as z:
            assert len(z["dev|head"]) == 4 and len(z["test|head"]) == windows
            assert sorted(k.split("|")[1] for k in z.files if k.startswith("rec|")) == names
        result = json.loads((out / "result.json").read_text(encoding="utf-8"))
        assert result["smoke"] is smoke
        saved = json.loads((out / "scores.json").read_text(encoding="utf-8"))
        assert saved == {"two-tables": script.sha(out / "scores" / "two-tables.npz")}
        gates_cli = importlib.import_module("student_gates")
        records = gates_cli.load_saved_sha([out])
        gates_cli.check_saved_sha(records, out, "two-tables", saved["two-tables"])
        with (out / "scores" / "two-tables.npz").open("ab") as stream:
            stream.write(b"x")
        changed = script.sha(out / "scores" / "two-tables.npz")
        with pytest.raises(gates_cli.GateError, match="sha256 不一樣"):
            gates_cli.check_saved_sha(records, out, "two-tables", changed)
        nobody = {"size": None, "seed": None, "held_family": None}
        assert result["runs"] == {"two-tables": {"group": "two-tables", **nobody}}
    with pytest.raises(SystemExit, match="never overwritten"):
        run_script(script, monkeypatch, *common, tmp_path / "scores-True")


def test_fit_saves_nothing_when_the_counts_differ(script, road, monkeypatch, tmp_path):
    monkeypatch.setattr(script, "EXPECTED", {**script.EXPECTED, "pairs": 4})
    table = tmp_path / "two-tables.npz"
    with pytest.raises(SystemExit, match="do not match"):
        run_script(script, monkeypatch, "fit", "--calibration", road, "--out", table)
    assert not table.exists()


@pytest.mark.parametrize(
    ("digest", "partial", "message"),
    [("0" * 64, False, "calibration file differs"), (None, True, "partial lock")],
)
def test_fit_packs_and_score_need_the_locked_calibration(
    script, road, monkeypatch, tmp_path, digest, partial, message
):
    table, source = tmp_path / "two-tables.npz", tmp_path / "K"
    make_source(script, source)
    calls = {
        "fit": ("--calibration", road, "--out", table),
        "packs": ("--source", source, "--table", table, "--out", tmp_path / "packs"),
        "score": ("--table", table, "--calibration", road, "--out", tmp_path / "exam"),
    }
    good = script.sha(road)
    for op, argv in calls.items():
        write_lock(script, digest or good, partial)
        with pytest.raises(SystemExit, match=message):
            run_script(script, monkeypatch, op, *argv)
        assert not Path(argv[-1]).exists()
        write_lock(script, good)  # the same command works with the right lock
        run_script(script, monkeypatch, op, *argv)
        assert Path(argv[-1]).exists()


# ---------- one score per message (2.3-22, section 4) ----------

# One normal window of three IDs. Pairs: (1,2) twice, (2,3), (3,1) and (2,1) once each, so
# row[1] = 2, row[2] = 2, row[3] = 1, and nid = 4.
THREE_IDS = stack(window([1, 2, 3, 1, 2, 1]))
# The scored window: pairs (1,2) (2,3) (3,3) (3,1) (1,1), so the terms are
# -log(2.25/3), -log(1.25/3), -log(0.25/2), -log(1.25/2), -log(0.25/3)
HAND_ORDER = [0.2876820724517809, 0.8754687373538999, 2.0794415416798357]
HAND_ORDER += [0.4700036292457356, 2.4849066497880004]
HAND_VALUE = [0, 0, 1, 0, 1, 0]


@pytest.fixture
def by_hand():
    ids, data = window([1, 2, 3, 3, 1, 1])
    data[2, 0] = 31  # never seen for ID 3
    data[4, 0], data[4, 5] = 20, 7  # ID 1 with a value of ID 2 and one more: still 1
    return tables.count([THREE_IDS]), ids[None], data[None]


def random_windows(n, frames=128):
    rng = np.random.default_rng(3)
    data = np.zeros((n, frames, 8), np.uint8)
    data[..., 0] = rng.integers(10, 40, (n, frames))
    return rng.integers(1, 4, (n, frames)), data


def test_message_scores_of_the_hand_example(by_hand):
    counted, ids, data = by_hand
    assert counted.nid == 4
    np.testing.assert_allclose(tables.message_order_scores(counted, ids), [HAND_ORDER], rtol=1e-12)
    np.testing.assert_array_equal(tables.message_value_scores(counted, ids, data), [HAND_VALUE])
    # order: x / 2; value: unchanged; frame 1 has the value score only
    out = tables.message_scores(counted, tables.Alignment(0.0, 2.0, 0.0, 0.0), ids, data)
    want = [0, 0.14384103622589045, 1, 1.0397207708399179, 1, 1.2424533248940002]
    np.testing.assert_allclose(out, [want], rtol=1e-6)


def test_message_calibration_with_no_unseen_value(counted):
    ids, data = NORMAL
    assert not tables.message_value_scores(counted, ids, data).any()
    alignment = tables.calibrate_messages(counted, ids, data)
    assert (alignment.value_median, alignment.value_q99) == (0, 0)
    np.testing.assert_array_equal(tables.align([0, 1], 0, 0), [0, 1])  # no division by zero
    # the first frame shows the aligned value score alone: 0 -> 0 and 1 -> 1
    new = data.copy()
    new[1, 0, 0] = 99
    out = tables.message_scores(counted, alignment, ids, new)
    assert out[:, 0].tolist() == [0, 1]


def test_message_calibration_with_constant_order_scores(counted, monkeypatch):
    ids, data = NORMAL
    level = 3.0
    monkeypatch.setattr(
        tables, "message_order_scores", lambda t, A: np.full((len(A), A.shape[1] - 1), level)
    )
    alignment = tables.calibrate_messages(counted, ids, data)
    assert (alignment.order_median, alignment.order_q99) == (3, 3)
    level = 4.0
    out = tables.message_scores(counted, alignment, ids, data)
    assert (out[:, 1:] == 1).all() and (out[:, 0] == 0).all()


def test_message_calibration_uses_every_valid_score(by_hand):
    counted, ids, data = by_hand
    alignment = tables.calibrate_messages(counted, ids, data)
    # five order scores (none for the first frame): the middle one, and 0.96 of the way from the
    # fourth to the fifth; six value scores 0 0 0 0 1 1
    assert alignment.order_median == pytest.approx(0.8754687373538999)
    assert alignment.order_q99 == pytest.approx(2.0794415416798357 + 0.96 * math.log(1.5))
    assert (alignment.value_median, alignment.value_q99) == (0, 1)


def test_first_message_is_scored_by_the_value_table_only(counted):
    ids, data = stack(window([1, 2, 1, 2, 1, 2]))
    data[0, 4, 0] = 99  # one new value, so that the scores are not all the same
    alignment = tables.calibrate_messages(counted, *NORMAL)
    before = tables.message_scores(counted, alignment, ids, data)
    ids[0, 0], data[0, 0, 0] = 2, 20  # every byte is known for ID 2, but (2, 2) was never seen
    assert counted.pair_count[2 * tables.ID_LIMIT + 2] == 0
    after = tables.message_scores(counted, alignment, ids, data)
    assert after[0, 0] == before[0, 0] == 0
    assert after[0, 1] > before[0, 1]  # the pair is charged to the second message
    np.testing.assert_array_equal(after[0, 2:], before[0, 2:])


def test_message_scores_are_float32_with_one_row_per_window(counted):
    ids, data = random_windows(5)
    alignment = tables.calibrate_messages(counted, *NORMAL)
    out = tables.message_scores(counted, alignment, ids, data)
    assert out.shape == (5, 128) and out.dtype == np.float32


def test_unusable_message_scores_are_refused(counted):
    ids, data = NORMAL
    cases = {
        "all the same": tables.Alignment(1e6, 1e6, 0.0, 0.0),  # order far below 0, no new value
        "finite": tables.Alignment(math.nan, 1.0, 0.0, 0.0),
        "must be finite": tables.Alignment(-1e300, -1e300, 0.0, 0.0),  # infinite as float32
    }
    for words, alignment in cases.items():
        with np.errstate(over="ignore"), pytest.raises(ValueError, match=words):
            tables.message_scores(counted, alignment, ids, data)
    with pytest.raises(ValueError, match="all the same"):
        tables.message_scores(counted, tables.Alignment(0.0, 1.0, 0.0, 0.0), ids[:0], data[:0])


def test_message_scores_agree_with_the_window_scores(counted, monkeypatch):
    ids, data = random_windows(7)
    monkeypatch.setattr(tables, "BATCH", 3)  # the last batch is not full
    order = tables.message_order_scores(counted, ids)
    assert order.shape == (7, 127)
    top5 = np.sort(order, axis=1)[:, -5:].mean(axis=1)
    np.testing.assert_array_equal(top5, tables.order_scores(counted, ids))
    value = tables.message_value_scores(counted, ids, data)
    np.testing.assert_array_equal(value.sum(axis=1), tables.value_scores(counted, ids, data))
