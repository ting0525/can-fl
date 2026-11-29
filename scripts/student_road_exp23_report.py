"""Assemble the registered development-only dense and local-fill comparisons."""

import argparse
import json
import statistics
from itertools import product
from pathlib import Path

from canfl.student import data, experiment


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dense_report(root, exp1):
    rows = []
    chosen = exp1["selected_pack"]
    dense_groups = [(f, "B") for f in ("all", *data.FAMILIES)] + [("all", "E")]
    for (family, group), seed in product(dense_groups, range(3)):
        run_name = f"{family}-{group}-s{seed}"
        path = root / "train" / run_name
        cfg, metrics = read(path / "config.json"), read(path / "metrics.json")
        if not cfg["dense"] or cfg["followup_pack"] != chosen or len(metrics["loss"]) != 936:
            raise ValueError(f"Unexpected dense training configuration in {run_name}.")
        dev = metrics["development"]
        step = max(map(int, dev), key=lambda s: (dev[str(s)]["macro_auc"], -s))
        if step != metrics["selected_step"]:
            raise ValueError(f"Invalid dense checkpoint choice in {run_name}.")
        rows.append(
            {
                "family": family,
                "group": group,
                "seed": seed,
                "step": step,
                "seen_auc": dev[str(step)]["macro_auc"],
                "held": metrics["held_development"].get(str(step)),
                "window_spearman": metrics["teacher_spearman"],
                "message_spearman": metrics["message_spearman"],
            }
        )
    held = [statistics.mean(r["auc"] for r in row["held"].values()) for row in rows if row["held"]]
    result = {
        "selected_pack": chosen,
        "dense_window_counts": {"runs": len(rows)},
        "B_dense_held_auc": statistics.mean(held),
        "E_dense_dev_macro_auc": statistics.mean(r["seen_auc"] for r in rows if r["group"] == "E"),
        "references": {**exp1["packs"][chosen], "E_original": 0.588, "Teacher": 0.9938},
        "runs": rows,
    }
    print(f"B-dense held AUROC: {result['B_dense_held_auc']:.6f}.")
    print(f"E-dense macro AUROC: {result['E_dense_dev_macro_auc']:.6f}.")
    return result


def local_report(root):
    result = {}
    for variant, (step, width, layers) in experiment.LOCAL_VARIANTS.items():
        rows = []
        for seed in range(3):
            path = root / "train" / f"{variant}-s{seed}"
            cfg, metrics = read(path / "config.json"), read(path / "metrics.json")
            if (
                (cfg["local_variant"], cfg["seed"], cfg["width"], cfg["layers"])
                != (variant, seed, width, layers)
                or metrics["selected_step"] != step
                or len(metrics["loss"]) != step
            ):
                raise ValueError(f"Incorrect local-only run for {variant} seed {seed}.")
            dev = metrics["development"][str(step)]
            rows.append(
                {
                    "seed": seed,
                    "parameters": cfg["parameters"],
                    "cpu_ms_per_window": metrics["cpu_ms_per_window"],
                    "dyno_macro_auc": dev["dyno_only_normals"]["macro_auc"],
                    "all_macro_auc": dev["macro_auc"],
                    "road_vs_dyno_normal_auc": dev["road_vs_dyno_normal_auc"],
                    "development": metrics["development"],
                }
            )
        result[variant] = {
            k: statistics.mean(row[k] for row in rows)
            for k in (
                "dyno_macro_auc",
                "all_macro_auc",
                "road_vs_dyno_normal_auc",
                "cpu_ms_per_window",
            )
        }
        result[variant]["runs"] = rows
        print(f"{variant} dyno macro AUROC: {result[variant]['dyno_macro_auc']:.6f}.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    exp1 = read(args.root / "exp1/summary.json")
    data.write_json(args.root / "exp2/summary.json", dense_report(args.root / "exp2", exp1))
    data.write_json(args.root / "exp3/summary.json", local_report(args.root / "exp3"))


if __name__ == "__main__":
    main()
