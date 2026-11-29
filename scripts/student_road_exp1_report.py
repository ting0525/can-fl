"""Validate the 126 registered experiment-1 runs and select the follow-up pack."""

import argparse
import json
import statistics
from itertools import product
from pathlib import Path

from canfl.student import data
from canfl.student.followup_packs import PACKS

STEPS = tuple(range(39, 937, 39))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(root):
    records = {}
    for pack, family, group, seed in product(PACKS, ("all", *data.FAMILIES), ("B", "C"), range(3)):
        name = f"{pack}-{family}-{group}-s{seed}"
        path = root / "train" / name
        cfg = read_json(path / "config.json")
        metrics = read_json(path / "metrics.json")
        holdout = None if family == "all" else family
        manifest = read_json(root / "packs" / pack / family / "manifest.json")
        if (
            (cfg["followup_pack"], cfg["held_family"], cfg["group"], cfg["seed"])
            != (pack, holdout, group, seed)
            or cfg["commit"] != manifest["commit"]
            or cfg["public_uid_sha256"] != manifest["window_uid_sha256"]
            or tuple(cfg["checkpoints"]) != STEPS
            or len(metrics["loss"]) != 936
        ):
            raise ValueError(f"Unexpected training provenance for {name}.")
        dev = metrics["development"]
        if set(map(int, dev)) != set(STEPS):
            raise ValueError(f"Missing checkpoints in {name}.")
        selected = max(STEPS, key=lambda k: (dev[str(k)]["macro_auc"], -k))
        if selected != metrics["selected_step"]:
            raise ValueError(f"Checkpoint selection mismatch for {name}.")
        held = metrics["held_development"]
        if holdout and any(
            not row or any(cls.removeprefix("masq_") != holdout for cls in row)
            for row in held.values()
        ):
            raise ValueError(f"Incorrect held-class results in {name}.")
        if holdout and (
            set(map(int, held)) != set(STEPS)
            or any(
                cls.removeprefix("masq_") == holdout
                for row in dev.values()
                for cls in row["per_class"]
            )
        ):
            raise ValueError(f"Held-class leakage in checkpoint selection for {name}.")
        records[pack, family, group, seed] = {
            "run": name,
            "windows": manifest["windows"],
            "seconds": metrics["seconds"],
            "step": selected,
            "selected_common": metrics["selected_common"],
            "development": {
                k: {"seen": row["macro_auc"], "held": held.get(k, {})} for k, row in dev.items()
            },
        }
    return records


def summarize(records):
    outputs = {}
    for pack in PACKS:
        vals = {"B": [], "C": []}
        families = {}
        for family in data.FAMILIES:
            families[family] = {}
            for group in ("B", "C"):
                by_seed = []
                for seed in range(3):
                    row = records[pack, family, group, seed]
                    held = row["development"][str(row["step"])]["held"]
                    by_seed.append(statistics.mean(p["auc"] for p in held.values()))
                families[family][group] = by_seed
                vals[group].extend(by_seed)
        outputs[pack] = {
            "windows": records[pack, "all", "B", 0]["windows"],
            "held_by_family": families,
            "B": statistics.mean(vals["B"]),
            "C": statistics.mean(vals["C"]),
            "paired_B_minus_C": [b - c for b, c in zip(vals["B"], vals["C"], strict=True)],
        }
    best = max(row["B"] for row in outputs.values())
    eligible = [key for key, row in outputs.items() if best - row["B"] <= 0.005 + 1e-12]
    chosen = min(eligible, key=lambda key: (outputs[key]["windows"], -outputs[key]["B"]))
    return {"packs": outputs, "selected_pack": chosen, "runs": list(records.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exp1", type=Path)
    args = parser.parse_args()
    result = summarize(collect(args.exp1))
    data.write_json(args.exp1 / "summary.json", result)
    for pack, row in result["packs"].items():
        print(f"{pack}: {row['windows']} windows, B {row['B']:.6f}, C {row['C']:.6f}")
    print(f"Selected {result['selected_pack']} from {len(result['runs'])} registered runs.")


if __name__ == "__main__":
    main()
