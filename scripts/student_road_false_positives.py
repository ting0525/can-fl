"""Summarize the saved normal-window scores for ROAD follow-up experiment 5."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

GROUPS = {
    "Teacher": ("Teacher",),
    "B": tuple(f"all-B-s{seed}" for seed in range(3)),
    "C": tuple(f"all-C-s{seed}" for seed in range(3)),
}
MODEL_NAMES = [name for group in GROUPS.values() for name in group]


def summarize(values):
    return {
        label: float(np.mean([values[name] for name in names])) for label, names in GROUPS.items()
    }


def percentages(counts, total):
    return {label: 100 * count / total if total else None for label, count in counts.items()}


def analyze(data):
    test_ids, cal_ids = data["test_uid"], data["cal_uid"]
    test_rec, cal_rec = data["test_rec"], data["cal_rec"]
    test_scores, cal_scores = data["test_scores"], data["cal_scores"]
    global_q99 = data["q99"]
    if data["model_names"].tolist() != MODEL_NAMES:
        raise ValueError("Expected Teacher and the six locked B/C checkpoints in order.")
    if (
        len(test_ids) != 1000
        or len(cal_ids) != 8334
        or len(np.unique(test_ids)) != len(test_ids)
        or len(np.unique(cal_ids)) != len(cal_ids)
        or np.intersect1d(test_ids, cal_ids).size
        or test_rec.shape != test_ids.shape
        or cal_rec.shape != cal_ids.shape
        or test_scores.shape != (7, 1000)
        or cal_scores.shape != (7, 8334)
        or global_q99.shape != (7,)
        or not all(np.isfinite(x).all() for x in (test_scores, cal_scores, global_q99))
    ):
        raise ValueError("Invalid normal-window inputs or a split overlap.")

    def as_models(values):
        return {name: value.item() for name, value in zip(MODEL_NAMES, values, strict=True)}

    global_flags = test_scores > global_q99[:, None]
    global_counts = global_flags.sum(axis=1)
    if not np.array_equal(global_counts, data["expected_fp"]):
        raise ValueError("Global false-positive counts do not match the formal stage.")

    rows = []
    covered = np.zeros(len(test_ids), dtype=bool)
    local_counts = np.zeros(len(MODEL_NAMES), dtype=int)
    for recording in np.union1d(test_rec, cal_rec):
        test_mask = test_rec == recording
        cal_mask = cal_rec == recording
        n_test, n_cal = int(test_mask.sum()), int(cal_mask.sum())
        row_global = as_models(global_flags[:, test_mask].sum(axis=1))
        record = {
            "recording": str(recording),
            "calibration_windows": n_cal,
            "calibration_share_pct": 100 * n_cal / len(cal_ids),
            "test_normal_windows": n_test,
            "test_normal_share_pct": 100 * n_test / len(test_ids),
            "calibration_lt_100": n_cal < 100,
            "global_false_positives": row_global,
            "global_group_false_positives": summarize(row_global),
            "global_group_fpr_pct": percentages(summarize(row_global), n_test),
            "global_group_contribution_pp": percentages(summarize(row_global), len(test_ids)),
            "recording_q99": None,
            "recording_false_positives": None,
            "recording_group_false_positives": None,
            "recording_group_fpr_pct": None,
        }
        if n_cal:
            local_q99 = np.quantile(cal_scores[:, cal_mask], 0.99, axis=1)
            count = (test_scores[:, test_mask] > local_q99[:, None]).sum(axis=1)
            record["recording_q99"] = as_models(local_q99)
            row_local = as_models(count)
            record["recording_false_positives"] = row_local
            record["recording_group_false_positives"] = summarize(row_local)
            record["recording_group_fpr_pct"] = percentages(summarize(row_local), n_test)
            local_counts += count
            covered |= test_mask
        rows.append(record)

    top = {}
    for name in ("Teacher", "all-B-s0"):
        scores = test_scores[MODEL_NAMES.index(name)]
        ranked = test_rec[np.lexsort((test_ids, -scores))[:20]].tolist()
        top[name] = {"recordings_by_rank": ranked, "recording_counts": dict(Counter(ranked))}

    global_covered = as_models(global_flags[:, covered].sum(axis=1))
    local_covered = as_models(local_counts)
    covered_total = int(covered.sum())
    return {
        "design": "exploratory_second_analysis_normal_test_only",
        "calibration_windows": len(cal_ids),
        "test_normal_windows": len(test_ids),
        "local_threshold_covered_test_windows": covered_total,
        "global_q99": as_models(global_q99),
        "recomputed_global_calibration_q99": as_models(np.quantile(cal_scores, 0.99, axis=1)),
        "global_false_positives": as_models(global_counts),
        "global_group_fpr_pct": percentages(summarize(as_models(global_counts)), len(test_ids)),
        "covered_global_group_fpr_pct": percentages(summarize(global_covered), covered_total),
        "covered_recording_group_fpr_pct": percentages(summarize(local_covered), covered_total),
        "recordings": rows,
        "top20_sources": top,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("normal_inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.normal_inputs, allow_pickle=False) as data:
        result = analyze(data)
        config = {
            "commit": data["commit"].item(),
            "commit_role": "locked model and calibration inference source",
            "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "normal_inputs_sha256": hashlib.sha256(args.normal_inputs.read_bytes()).hexdigest(),
            "calibration_windows": 8334,
            "test_normal_windows": 1000,
            "quantile": 0.99,
            "quantile_method": "linear",
            "alarm_operator": ">",
            "models": MODEL_NAMES,
            "minimum_flagged_calibration_windows": 100,
            "test_scores": "existing formal scores, normal subset only",
        }
    for filename, value in (("config.json", config), ("metrics.json", result)):
        (args.out / filename).write_text(
            json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    for label in GROUPS:
        before = result["covered_global_group_fpr_pct"][label]
        after = result["covered_recording_group_fpr_pct"][label]
        if before is None:
            print(f"{label}: no test recordings have a normal calibration window.")
        else:
            print(f"{label}: FPR on the covered normal windows {before:.3f}% -> {after:.3f}%")


if __name__ == "__main__":
    main()
