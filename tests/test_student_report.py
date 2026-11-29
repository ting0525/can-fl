import importlib.util
import json
from pathlib import Path

import pytest

from canfl.student import data


@pytest.fixture
def report():
    source = Path(__file__).parents[1] / "scripts" / "student_road_report.py"
    spec = importlib.util.spec_from_file_location("student_road_report", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_teacher_confirmation_uses_strict_boundary(report, tmp_path, monkeypatch):
    monkeypatch.setattr(report.run, "RUNS", tmp_path)
    for seed, auc in enumerate((0.9938, 0.9757, 0.98)):
        name = data.TEACHER if seed == 0 else f"scr-data-ep3-s{seed}-confirm-20261129"
        folder = tmp_path / name
        folder.mkdir()
        summary = {"seed": seed, "calibration_n": 8334, "q99": 5, "dev": {"macro_auc": auc}}
        (folder / f"{report.TEACHER_TAG}-summary.json").write_text(json.dumps(summary))
    assert not report.teacher_gate()["qualified"]


def test_freeze_covers_all_72_runs_and_checks_paired_public_windows(report, tmp_path, monkeypatch):
    commit = "a" * 40
    monkeypatch.setattr(report.run, "commit", lambda: commit)
    monkeypatch.setattr(report, "teacher_gate", lambda: {"qualified": True})
    manifest = {
        "window_table_hash": "split-fixture",
        "local_uid_sha256": data.uid_digest([1, 2]),
        "id_vocab": [100, 200],
    }
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "manifest.json").write_text(json.dumps(manifest))
    runs = tmp_path / "train"
    runs.mkdir()
    for group, seed, family in report.expected_runs(data.FAMILIES):
        folder = runs / report.run_name(group, seed, family)
        folder.mkdir()
        kind = data.GROUP_PACK_KIND[group]
        config = {
            "group": group,
            "seed": seed,
            "held_family": family,
            "smoke": False,
            "window_table_hash": manifest["window_table_hash"],
            "local_uid_sha256": manifest["local_uid_sha256"],
            "vocabulary_sha256": data.uid_digest(manifest["id_vocab"]),
            "public_uid_sha256": f"fixture-{kind}-{family}" if kind else None,
            "pack": kind,
            "teacher_sha256": data.TEACHER_SHA256 if group in ("B", "E") else None,
            "commit": commit,
        }
        (folder / "config.json").write_text(json.dumps(config))
        metrics = {
            "development": {str(step): {"macro_auc": 0.9} for step in data.STEPS},
            "selected_step": 156,
        }
        (folder / "metrics.json").write_text(json.dumps(metrics))
        (folder / "step-156.pt").write_bytes(b"test-only-weight")
    freeze = report.freeze(runs, shared, data.FAMILIES)
    assert len(freeze["runs"]) == 72
    assert {item["step"] for item in freeze["runs"]} == {156}
    path = runs / "all-B-s1" / "config.json"
    config = json.loads(path.read_text())
    config["public_uid_sha256"] = "another-public-pack"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="distinct public windows"):
        report.freeze(runs, shared, data.FAMILIES)
