#!/usr/bin/env bash
# Invoke the locked Student calibration scorer and export normal-only analysis inputs.
set -euo pipefail
umask 077
cd "$HOME/jobs/road-student-source-03ab26ef8286"
study="$HOME/data/can-fl/student-road/runs/road-student-d25-20261129"
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

out="$HOME/data/can-fl/student-road/runs/road-student-followup-20261129/exp5"
mkdir -p "$out"
mark="$HOME/jobs/road-student-followup-exp5.gpu"
status="$HOME/jobs/road-student-followup-exp5.exit"
gpu=""
finish() { rc=$?; if [[ -n $gpu ]]; then rm -f "$mark"; fi; printf '%s\n' "$rc" > "$status"; }
trap finish EXIT
exec 9>"$HOME/jobs/.teacher-gpu-select.lock"
flock 9
free -g
available=$(awk '/MemAvailable:/ {print int($2/1024/1024)}' /proc/meminfo)
(( available >= 6 ))
busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
while IFS=', ' read -r idx uuid mem util; do
  [[ $idx =~ ^[012]$ && $mem =~ ^[0-9]+$ && $util =~ ^[0-9]+$ ]] || continue
  (( mem < 1024 && util < 10 )) || continue
  if grep -Fxq "$uuid" <<< "$busy"; then continue; fi
  reserved=0
  for existing in "$HOME"/jobs/*.gpu; do
    if [[ -f $existing && $(<"$existing") == "$idx" ]]; then reserved=1; break; fi
  done
  (( reserved == 0 )) || continue
  gpu=$idx
  printf '%s\n' "$gpu" > "$mark"
  break
done < <(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
[[ -n $gpu ]]
flock -u 9
exec 9>&-
echo "Started $(date -Is), GPU $gpu, commit $(cat .commit)"
CUDA_VISIBLE_DEVICES=$gpu nice -n 10 /usr/bin/time -v "$HOME/can-fl/.venv/bin/python" - "$study" "$out/normal-inputs.npz" <<'PY'
import hashlib, json, pathlib, sys
import numpy as np
import torch
from canfl.student import data, experiment
from canfl.teacher import run, screen

source, output = map(pathlib.Path, sys.argv[1:3])
lock = json.loads((source / "stage4-lock.json").read_text())
manifest = json.loads((source / "shared/manifest.json").read_text())
commit = run.commit()
assert commit == lock["commit"] == manifest["commit"]
context = data.RoadWindows.load()
assert context.hash == lock["window_table_hash"]
names = ["Teacher", *(f"all-{g}-s{s}" for g in ("B", "C") for s in range(3))]
device = torch.device("cuda")
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
vocab = np.asarray(manifest["id_vocab"])
cal, cal_labels, cal_ids = experiment.load_eval(source / "shared/calibration.npz", vocab)
np.testing.assert_array_equal(cal_ids, context.calibration)
assert len(cal_ids) == 8334 and np.all(cal_labels == 0)
assert data.uid_digest(cal_ids) == manifest["calibration_uid_sha256"]
test_mask = context.table["label"][context.test] == 0
test_ids = context.test[test_mask]
assert len(test_ids) == 1000 and not np.intersect1d(cal_ids, test_ids).size
teacher_input = run.RUNS / data.TEACHER / "msgscores-road-student-confirmation-20261129.npz"
teacher_formal = json.loads((source / "teacher-test-reference.json").read_text())
assert teacher_formal["teacher_sha256"] == data.TEACHER_SHA256
teacher_weight = run.RUNS / data.TEACHER / "best" / "model.safetensors"
with teacher_weight.open("rb") as handle:
    assert hashlib.file_digest(handle,"sha256").hexdigest() == data.TEACHER_SHA256
with np.load(teacher_input, allow_pickle=False) as archived:
    np.testing.assert_array_equal(archived["cal_idx"], cal_ids)
    assert np.all(archived["cal_label"] == 0)
    teacher_cal = screen.window_scores(archived["cal_nll"], k=5)
with np.load(source / "teacher-test-reference.npz", allow_pickle=False) as archived:
    np.testing.assert_array_equal(archived["window_uid"][test_mask], test_ids)
    assert np.all(archived["labels"][test_mask] == 0)
    assert archived["teacher_sha256"].item() == data.TEACHER_SHA256
    teacher_test = archived["score_top5"][test_mask]
cal_scores, test_scores = [teacher_cal], [teacher_test]
q99 = [teacher_formal["q99"]]
expected_fp = [round(1000 * teacher_formal["fpr"])]
assert np.isclose(np.quantile(teacher_cal, 0.99), q99[0], rtol=0, atol=1e-6)
for name in names[1:]:
    index, frozen = next((i, row) for i, row in enumerate(lock["runs"]) if row["name"] == name)
    checkpoint_dir = source / "train" / name
    cfg_path = checkpoint_dir / "config.json"
    checkpoint = checkpoint_dir / f"step-{frozen['step']}.pt"
    for path, key in ((cfg_path, "config_sha256"), (checkpoint, "checkpoint_sha256")):
        with path.open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == frozen[key], path
    config = json.loads(cfg_path.read_text())
    assert config["commit"] == commit
    group = config["group"]
    archive_dir = source / "test" / f"shard-{index % lock['shard_count']}-of-{lock['shard_count']}"
    archived_metrics = json.loads((archive_dir / f"{name}.json").read_text())
    assert archived_metrics["step"] == frozen["step"] and archived_metrics["config"] == config
    with np.load(archive_dir / f"{name}.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["window_uid"][test_mask], test_ids)
        assert np.all(saved["labels"][test_mask] == 0)
        test_scores.append(saved["deployment"][test_mask])
    q99.append(archived_metrics["deployment"]["q99"])
    expected_fp.append(round(1000 * archived_metrics["deployment"]["fpr"]))
    model = experiment.make_model(manifest, device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    prediction = experiment.predict(model, cal, device, group, common=False)["deployment"]
    cal_scores.append(prediction)
    print(f"{name}, step={frozen['step']}: {len(prediction)} calibration scores, archived q99={q99[-1]:.9f}, recomputed={np.quantile(prediction,.99):.9f}")
assert np.isfinite(cal_scores).all() and np.isfinite(test_scores).all()
assert np.array_equal((np.asarray(test_scores) > np.asarray(q99)[:, None]).sum(axis=1), expected_fp)
with output.open("xb") as file:
    np.savez_compressed(file, model_names=np.asarray(names), commit=np.asarray(commit),
                       cal_uid=cal_ids, cal_rec=context.recordings[cal_ids], cal_scores=cal_scores,
                       test_uid=test_ids, test_rec=context.recordings[test_ids], test_scores=test_scores,
                       q99=q99, expected_fp=expected_fp)
print(f"Normal-only analysis inputs: 8334 calibration, 1000 archived test, 7 models, GPU {torch.cuda.get_device_name(device)}.")

PY
echo "Finished $(date -Is)"
