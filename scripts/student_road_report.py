"""Gate the Teacher, freeze Student checkpoints, and report paired ROAD experiments."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from canfl.student import data
from canfl.student.experiment import basic_metrics
from canfl.student.prepare import save_npz
from canfl.teacher import run, screen

TEACHER_TAG = "road-student-confirmation-20261129"
REQUIRED_TEACHER_AUC = 0.9757
CONTRASTS = {
    "public_all": ("A-prime", "A"),
    "teacher_on_mixed": ("B", "A-prime"),
    "public_attacks_ssl": ("A-prime", "A-prime-normal"),
    "public_attacks_distilled": ("B", "E"),
    "teacher_on_normal": ("E", "A-prime-normal"),
    "teacher_vs_labels": ("B", "C"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def teacher_gate():
    results = {}
    for seed in (0, 1, 2):
        name = data.TEACHER if seed == 0 else f"scr-data-ep3-s{seed}-confirm-20261129"
        result = read_json(run.RUNS / name / f"{TEACHER_TAG}-summary.json")
        if result["seed"] != seed or result["calibration_n"] != 8334:
            raise ValueError(f"Incorrect confirmation data for seed {seed}.")
        results[str(seed)] = result
        print(
            f"Teacher seed {seed}: dev macro AUROC {result['dev']['macro_auc']:.6f}, "
            f"q99 {result['q99']:.6f} from {result['calibration_n']} windows."
        )
    qualified = all(
        results[str(seed)]["dev"]["macro_auc"] > REQUIRED_TEACHER_AUC for seed in (1, 2)
    )
    return {"threshold": REQUIRED_TEACHER_AUC, "qualified": qualified, "seeds": results}


def run_name(group, seed, family=None):
    return f"{family or 'all'}-{group}-s{seed}"


def expected_runs(families):
    for seed in (0, 1, 2):
        for group in data.GROUP_PACK_KIND:
            yield group, seed, None
        for family in families:
            for group in ("A-prime", "B", "C"):
                yield group, seed, family


def development(root, seeds):
    records = []
    for path in sorted(root.glob("*/metrics.json")):
        config = read_json(path.parent / "config.json")
        if config["smoke"] or config["seed"] not in seeds:
            continue
        metrics = read_json(path)
        checkpoints = metrics["development"]
        if set(map(int, checkpoints)) != set(data.STEPS):
            raise ValueError(f"Incomplete development results for {path.parent.name}.")
        selected = max(map(int, checkpoints), key=lambda k: (checkpoints[str(k)]["macro_auc"], -k))
        if selected != metrics["selected_step"]:
            raise ValueError(f"Invalid selected checkpoint for {path.parent.name}.")
        primary = checkpoints[str(selected)]
        record = {
            "run": path.parent.name,
            "group": config["group"],
            "seed": config["seed"],
            "held_family": config["held_family"],
            "selected_step": metrics["selected_step"],
            "dev_deployment": primary,
            "dev_common": metrics["selected_common"],
            "teacher_spearman": metrics.get("teacher_spearman"),
            "checkpoints": checkpoints,
            "training_commit": config["commit"],
            "seconds": metrics["seconds"],
            "loss_terms": {
                "initial": metrics["loss"][0],
                "final": metrics["loss"][-1],
            },
        }
        records.append(record)
        print(
            f"{record['run']}: selected {record['selected_step']}, "
            f"dev macro AUROC {primary['macro_auc']:.6f}."
        )
    return {"runs": records}


def write_development_markdown(path, result):
    records = result["runs"]
    if not records:
        raise ValueError("No actual development experiments available to report.")
    steps = " | ".join(str(step) for step in data.STEPS)
    rows = [
        "# ROAD Student 開發集結果",
        "",
        "各組依部署分數的開發集 macro AUROC 選 checkpoint，同分取較早步數。"
        "留類組的選模分數排除該家族。共同打分使用同一選定 checkpoint。",
        "",
        f"| Run | {steps} | 選定步數 | 共同打分 macro AUROC | 秒 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in records:
        values = [f"{record['checkpoints'][str(s)]['macro_auc']:.6f}" for s in data.STEPS]
        common = record["dev_common"]["macro_auc"]
        selected, seconds = record["selected_step"], record["seconds"]
        rows.append(
            "| "
            + " | ".join([record["run"], *values, str(selected), f"{common:.6f}", f"{seconds:.1f}"])
            + " |"
        )
    rows.extend(["", "## 選定 checkpoint 的逐類結果", ""])
    for record in records:
        rows.extend(
            [f"### {record['run']}", "", f"程式 commit `{record['training_commit']}`。", ""]
        )
        spearman = record["teacher_spearman"]
        if spearman is not None:
            values = [f"{value:.6f}" if value is not None else "—" for value in spearman.values()]
            rows.extend(["Teacher Spearman（全體／正常／攻擊）" + "／".join(values) + "。", ""])
        for label, terms in record["loss_terms"].items():
            detail = "、".join(f"`{k}={v:.6f}`" for k, v in terms.items() if k != "step")
            rows.append(f"- {label} 更新步數 {terms['step']}，{detail}。")
        deploy = record["dev_deployment"]["per_class"]
        common = record["dev_common"]["per_class"]
        rows.extend(["", "| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |", "|---|---:|---:|---:|"])
        for name, values in deploy.items():
            rows.append(
                f"| {name} | {values['n']} | {values['auc']:.6f} | {common[name]['auc']:.6f} |"
            )
        rows.append("")
    with path.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(rows) + "\n")


def write_teacher_markdown(path, result):
    rows = [
        "# 3 epochs Teacher 種子確認",
        "",
        f"事前規則要求 seed 1、2 的開發集 10 類 macro AUROC 都嚴格高於 "
        f"**{result['threshold']:.4f}**。",
        "",
        "| Seed | 開發集 macro AUROC | 校準正常窗口 | q99 |",
        "|---:|---:|---:|---:|",
    ]
    for seed, record in result["seeds"].items():
        rows.append(
            f"| {seed} | {record['dev']['macro_auc']:.6f} | "
            f"{record['calibration_n']:,} | {record['q99']:.6f} |"
        )
    state = "通過" if result["qualified"] else "未通過，依事前規則暫停正式 Student 訓練"
    rows.extend(["", f"**門檻判定為{state}。**"])
    with path.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(rows) + "\n")


def freeze(root, shared, families):
    gate = teacher_gate()
    if not gate["qualified"]:
        raise ValueError("Teacher seed confirmation missed the registered threshold.")
    commit = run.commit()
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("Use an exported, committed revision for formal Stage 4.")
    manifest = read_json(shared / "manifest.json")
    locked = []
    public_digests = {}
    for group, seed, family in expected_runs(families):
        path = root / run_name(group, seed, family)
        config = read_json(path / "config.json")
        metrics = read_json(path / "metrics.json")
        if (config["group"], config["seed"], config["held_family"], config["smoke"]) != (
            group,
            seed,
            family,
            False,
        ):
            raise ValueError(f"Incorrect run configuration at {path}.")
        if config["window_table_hash"] != manifest["window_table_hash"]:
            raise ValueError(f"Inconsistent split at {path}.")
        if config["local_uid_sha256"] != manifest["local_uid_sha256"]:
            raise ValueError(f"Inconsistent local batch order at {path}.")
        if config["vocabulary_sha256"] != data.uid_digest(manifest["id_vocab"]):
            raise ValueError(f"Inconsistent public normal ID vocabulary at {path}.")
        package = data.GROUP_PACK_KIND[group]
        digest = config["public_uid_sha256"]
        if package:
            if not digest or public_digests.setdefault((package, family), digest) != digest:
                raise ValueError(
                    f"Paired groups were trained on distinct public windows at {path}."
                )
        elif digest or config["pack"] is not None:
            raise ValueError(f"Local-only baseline used a public bundle at {path}.")
        expected_teacher = data.TEACHER_SHA256 if group in ("B", "E") else None
        if config["teacher_sha256"] != expected_teacher:
            raise ValueError(f"Unexpected Teacher provenance at {path}.")
        if len(config["commit"]) != 40 or any(
            c not in "0123456789abcdef" for c in config["commit"]
        ):
            raise ValueError(f"Uncommitted source version at {path}.")
        dev = metrics["development"]
        if set(map(int, dev)) != set(data.STEPS):
            raise ValueError(f"Missing checkpoints in {path}.")
        step = max(map(int, dev), key=lambda k: (dev[str(k)]["macro_auc"], -k))
        if step != metrics["selected_step"]:
            raise ValueError(f"Selected checkpoint does not match preregistration in {path}.")
        locked.append(
            {
                "name": path.name,
                "run_path": str(path.resolve()),
                "step": step,
                "config_sha256": hash_file(path / "config.json"),
                "checkpoint_sha256": hash_file(path / f"step-{step}.pt"),
            }
        )
    print(f"Stage 4 locked {len(locked)} Student checkpoints at {commit}.")
    return {
        "stage": 4,
        "commit": commit,
        "window_table_hash": manifest["window_table_hash"],
        "result_root": str((root.parent / "test").resolve()),
        "shard_count": 3,
        "held_families": families,
        "runs": locked,
    }


def teacher_test_reference(out, lock):
    plan = read_json(lock)
    if plan["stage"] != 4 or plan["commit"] != run.commit() or not plan["runs"]:
        raise ValueError("An authorized Stage 4 freeze from this commit is required.")
    root = run.RUNS / data.TEACHER
    if hash_file(root / "best" / "model.safetensors") != data.TEACHER_SHA256:
        raise ValueError("Frozen Teacher fingerprint changed.")
    indices, labels, values = [], [], []
    for i in range(3):
        with np.load(root / f"msgscores-ep3-test-part{i}.npz") as shard:
            indices.append(shard["test_idx"])
            labels.append(shard["test_label"])
            values.append(screen.window_scores(shard["test_nll"], k=5))
    ids, y, scores = map(np.concatenate, (indices, labels, values))
    context = data.RoadWindows.load()
    if context.hash != plan["window_table_hash"]:
        raise ValueError("The Stage 4 window table has changed.")
    np.testing.assert_array_equal(ids, context.test)
    np.testing.assert_array_equal(y, context.table["label"][context.test])
    assert np.isfinite(scores).all()
    calibration = read_json(root / f"{TEACHER_TAG}-summary.json")
    if calibration["teacher"] != data.TEACHER or calibration["calibration_n"] != 8334:
        raise ValueError("Teacher threshold was not computed on the registered calibration set.")
    q99 = calibration["q99"]
    if not np.isfinite(q99):
        raise ValueError("Teacher threshold is nonfinite.")
    save_npz(out, window_uid=ids, labels=y, score_top5=scores, teacher_sha256=data.TEACHER_SHA256)
    return {
        **basic_metrics(scores, y),
        "teacher": data.TEACHER,
        "teacher_sha256": data.TEACHER_SHA256,
        "calibration_n": calibration["calibration_n"],
        "q99": q99,
        "fpr": float(np.mean(scores[y == 0] > q99)),
        "tpr": float(np.mean(scores[y > 0] > q99)),
    }


def mean_sd(values):
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)),
        "seeds": [float(x) for x in values],
    }


def final_summary(root, lock, teacher_result):
    plan = read_json(lock)
    records = {}
    for item in plan["runs"]:
        paths = list(root.glob(f"shard-*/{item['name']}.json"))
        if len(paths) != 1:
            raise ValueError(f"Expected exactly one formal result for {item['name']}.")
        records[item["name"]] = read_json(paths[0])
    output = {"run_count": len(records), "main": {}, "paired_contrasts": {}, "leave_one_family": {}}
    teacher = read_json(teacher_result)
    if teacher["teacher_sha256"] != data.TEACHER_SHA256:
        raise ValueError("The formal comparison requires the registered Teacher reference.")
    output["teacher_reference"] = teacher
    output["selected_steps"] = {key: item["step"] for key, item in records.items()}
    for scorer in ("common", "deployment"):
        groups = {}
        for group in data.GROUP_PACK_KIND:
            vals = [records[run_name(group, seed)][scorer] for seed in (0, 1, 2)]
            groups[group] = {
                key: mean_sd([p[key] for p in vals])
                for key in (
                    "pooled_auc",
                    "macro_auc",
                    "masquerade_macro_auc",
                    "masquerade_without_coolant_macro_auc",
                    "fpr",
                    "tpr",
                )
            }
            groups[group]["per_class"] = {
                name: mean_sd([p["per_class"][name]["auc"] for p in vals])
                for name in vals[0]["per_class"]
            }
            if "teacher_spearman" in vals[0]:
                groups[group]["teacher_spearman"] = {
                    subset: mean_sd([p["teacher_spearman"][subset] for p in vals])
                    for subset in ("all", "normal", "attack")
                    if all(p["teacher_spearman"][subset] is not None for p in vals)
                }
            print(
                f"{scorer} {group} 5-class masquerade AUROC = "
                f"{groups[group]['masquerade_macro_auc']['mean']:.6f}."
            )
        output["main"][scorer] = groups
        output["paired_contrasts"][scorer] = {
            name: {
                key: mean_sd(
                    [
                        x - y
                        for x, y in zip(
                            groups[left][key]["seeds"], groups[right][key]["seeds"], strict=True
                        )
                    ]
                )
                for key in (
                    "pooled_auc",
                    "macro_auc",
                    "masquerade_macro_auc",
                    "masquerade_without_coolant_macro_auc",
                )
            }
            for name, (left, right) in CONTRASTS.items()
        }
        for family in plan["held_families"]:
            held = output["leave_one_family"].setdefault(family, {})
            held[scorer] = {}
            for group in ("A-prime", "B", "C"):
                variants = {}
                for key in (family, f"masq_{family}"):
                    plain = [
                        records[run_name(group, seed)][scorer]["per_class"].get(key)
                        for seed in (0, 1, 2)
                    ]
                    masked = [
                        records[run_name(group, seed, family)][scorer]["per_class"].get(key)
                        for seed in (0, 1, 2)
                    ]
                    if all(row is not None for row in plain + masked):
                        variants[key] = {
                            "full": mean_sd([row["auc"] for row in plain]),
                            "held": mean_sd([row["auc"] for row in masked]),
                            "held_minus_full": mean_sd(
                                [b["auc"] - a["auc"] for a, b in zip(plain, masked, strict=True)]
                            ),
                        }
                held[scorer][group] = variants
    return output


def write_markdown(path, result):
    lines = [
        "# ROAD v2 Student 正式評估",
        "",
        "## 固定 Teacher 參考",
        "",
        "| Teacher | 偽裝五類 | 偽裝四類 | Pooled AUROC | 12 類 macro AUROC | FPR | TPR |",
        "|---|---:|---:|---:|---:|---:|---:|",
        "| "
        + " | ".join(
            [
                result["teacher_reference"]["teacher"],
                *(
                    f"{result['teacher_reference'][key]:.4f}"
                    for key in (
                        "masquerade_macro_auc",
                        "masquerade_without_coolant_macro_auc",
                        "pooled_auc",
                        "macro_auc",
                        "fpr",
                        "tpr",
                    )
                ),
            ]
        )
        + " |",
        "",
        f"依凍結清單評估 {result['run_count']} 個 Student checkpoint。"
        "表列 seed 0、1、2 的平均與樣本標準差。所有組別使用相同的 ROAD v2 保留測試窗口。",
        "",
    ]
    for scorer, groups in result["main"].items():
        lines.extend(
            [
                f"## {scorer}",
                "",
                "| 組別 | 偽裝五類 | 偽裝四類 | Pooled AUROC | 12 類 macro AUROC | FPR | TPR |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for group, row in groups.items():
            cells = [
                f"{row[key]['mean']:.4f} ± {row[key]['sd']:.4f}"
                for key in (
                    "masquerade_macro_auc",
                    "masquerade_without_coolant_macro_auc",
                    "pooled_auc",
                    "macro_auc",
                    "fpr",
                    "tpr",
                )
            ]
            lines.append("| " + " | ".join([group, *cells]) + " |")
        lines.extend(
            [
                "",
                "### 個別攻擊類別",
                "",
                "| 類別 | " + " | ".join(groups) + " |",
                "|---|" + "---:|" * len(groups),
            ]
        )
        for attack in next(iter(groups.values()))["per_class"]:
            cells = [f"{v['per_class'][attack]['mean']:.4f}" for v in groups.values()]
            lines.append("| " + " | ".join([attack, *cells]) + " |")
        lines.extend(
            ["", "### 配對差值", "", "| 比較 | 偽裝五類 AUROC 差（百分點） |", "|---|---:|"]
        )
        for name, paired in result["paired_contrasts"][scorer].items():
            cell = paired["masquerade_macro_auc"]
            lines.append(f"| {name} | {100 * cell['mean']:+.2f} ± {100 * cell['sd']:.2f} |")
        lines.extend(
            [
                "",
                "### 留一類結果",
                "",
                "| 留出家族 | 組別 | 攻擊 | 完整包 AUC | 留類包 AUC | 差（百分點） |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for family, by_scorer in result["leave_one_family"].items():
            for group, attacks in by_scorer[scorer].items():
                for attack, row in attacks.items():
                    lines.append(
                        f"| {family} | {group} | {attack} | {row['full']['mean']:.4f} | "
                        f"{row['held']['mean']:.4f} | {100 * row['held_minus_full']['mean']:+.2f} |"
                    )
        lines.append("")
    lines.extend(
        ["## Teacher 排序一致性", "", "| 組別 | 全體 | 正常 | 攻擊 |", "|---|---:|---:|---:|"]
    )
    for group, row in result["main"]["deployment"].items():
        if "teacher_spearman" in row:
            spearman = row["teacher_spearman"]
            values = [
                f"{spearman[k]['mean']:.4f}" if k in spearman else "—"
                for k in ("all", "normal", "attack")
            ]
            lines.append("| " + " | ".join([group, *values]) + " |")
    lines.extend(["", "## 選定 checkpoint", "", "| Run | optimizer 更新步數 |", "|---|---:|"])
    lines.extend(f"| {name} | {step} |" for name, step in result["selected_steps"].items())
    with path.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest="operation", required=True)
    gate = ops.add_parser("teacher-gate")
    gate.add_argument("--markdown", type=Path)
    dev = ops.add_parser("development")
    dev.add_argument("--runs", type=Path, required=True)
    dev.add_argument("--seeds", type=int, nargs="+", default=(0, 1, 2))
    dev.add_argument("--markdown", type=Path)
    lock = ops.add_parser("freeze")
    lock.add_argument("--runs", type=Path, required=True)
    lock.add_argument("--shared", type=Path, required=True)
    lock.add_argument("--families", choices=data.FAMILIES, nargs="+", default=data.FAMILIES)
    reference = ops.add_parser("teacher-test-reference")
    reference.add_argument("--scores-out", type=Path, required=True)
    reference.add_argument("--lock", type=Path, required=True)
    finish = ops.add_parser("final-summary")
    finish.add_argument("--tests", type=Path, required=True)
    finish.add_argument("--lock", type=Path, required=True)
    finish.add_argument("--teacher-result", type=Path, required=True)
    finish.add_argument("--markdown", type=Path)
    for operation in (gate, dev, lock, reference, finish):
        operation.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.operation == "teacher-gate":
        result = teacher_gate()
        if args.markdown is not None:
            write_teacher_markdown(args.markdown, result)
    elif args.operation == "development":
        result = development(args.runs, args.seeds)
        if args.markdown is not None:
            write_development_markdown(args.markdown, result)
    elif args.operation == "freeze":
        result = freeze(args.runs, args.shared, args.families)
    elif args.operation == "teacher-test-reference":
        result = teacher_test_reference(args.scores_out, args.lock)
    else:
        result = final_summary(args.tests, args.lock, args.teacher_result)
        if args.markdown is not None:
            write_markdown(args.markdown, result)
    data.write_json(args.out, result)
    if args.operation == "teacher-gate" and not result["qualified"]:
        raise SystemExit("Teacher seed confirmation missed the registered threshold.")


if __name__ == "__main__":
    main()
