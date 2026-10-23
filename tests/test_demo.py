import io
import json
import os
import subprocess
import sys

from rich.console import Console

from canfl import demo


def test_dig_returns_none_for_missing_keys():
    d = {"a": {"b": {"c": 1}}}
    assert demo.dig(d, ("a", "b", "c")) == 1
    assert demo.dig(d, ("a", "x", "c")) is None
    assert demo.dig(None, ("a",)) is None


def test_summary_compares_with_the_reported_numbers(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "DATA", tmp_path)
    (tmp_path / "outputs").mkdir()
    reported = {
        "main": {"iid-1-A": {"binary": {"f1": 0.9976}}},
        "x1": {"x1-gear": {"held_out_detection": 0.0283}},
    }
    (tmp_path / "outputs" / "s08-results.json").write_text(json.dumps(reported), encoding="utf-8")
    live = {
        "student": {
            "iid-1-A": {"binary": {"f1": 0.9970}},  # 差 0.0006：算一樣
            "x1-gear": {"held_out_detection": 0.05},  # 差 0.0217
        }
    }
    console = Console(file=io.StringIO(), width=200, record=True)
    console.print(demo.summary(live))
    text = console.export_text()
    assert "0.9970" in text and "0.9976" in text and "一樣" in text
    assert "差 +0.0217" in text
    assert "蒸餾" not in text  # 沒跑的段落不列


def test_busy_jobs_lists_other_live_jobs_only(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    logs = tmp_path / "logs"
    logs.mkdir()
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (logs / "other.pid").write_text(str(other.pid))
        (logs / "self.pid").write_text(str(os.getpid()))  # 自己（host1_job.sh 啟動時的情形）
        (logs / "broken.pid").write_text("not a pid")
        assert demo.busy_jobs() == ["other"]
    finally:
        other.kill()
        other.wait()
