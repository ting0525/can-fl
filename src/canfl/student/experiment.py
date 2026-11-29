"""Paired training runs and locked evaluation for the ROAD Student study."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

from canfl.student import data
from canfl.student.model import DenseStudent, Student, random_mask
from canfl.student.prepare import save_npz
from canfl.teacher import road, run, screen

LOCAL_VARIANTS = {
    "A-936": (936, 64, 2),
    "A-1x": (3519, 64, 2),
    "A-3x": (10557, 64, 2),
    "A-1x-L": (3519, 128, 4),
    "A-3x-L": (10557, 128, 4),
}


def save_checkpoint(path, model):
    with path.open("xb") as stream:
        torch.save({key: v.detach().cpu() for key, v in model.state_dict().items()}, stream)


def basic_metrics(scores, labels, ignore=None):
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Metrics require one finite score per window.")
    selected = labels != -1 if ignore is None else ~np.isin(labels, ignore)
    normals = scores[(labels == 0) & selected]
    results = {}
    for label, name in road.ATTACKS.items():
        attack = scores[(labels == label) & selected]
        if len(attack):
            results[name] = {"n": len(attack), "auc": screen._auc(normals, attack)}
    positives = scores[(labels > 0) & selected]
    masq = [item["auc"] for name, item in results.items() if name.startswith("masq_")]
    masq4 = [
        item["auc"]
        for name, item in results.items()
        if name.startswith("masq_") and "coolant" not in name
    ]
    return {
        "pooled_auc": screen._auc(normals, positives),
        "macro_auc": float(np.mean([item["auc"] for item in results.values()])),
        "masquerade_macro_auc": float(np.mean(masq)) if masq else None,
        "masquerade_without_coolant_macro_auc": float(np.mean(masq4)) if masq4 else None,
        "per_class": results,
    }


def concordance(scores, teacher, labels):
    return {
        name: finite_corr(spearmanr(scores[mask], teacher[mask]).statistic)
        for name, mask in (("all", labels >= 0), ("normal", labels == 0), ("attack", labels > 0))
    }


def finite_corr(value):
    return float(value) if np.isfinite(value) else None


@torch.inference_mode()
def predict(model, windows, device, group, common=True):
    model.eval()
    scalar = group in data.GROUP_TARGET
    batches = {"common": [], "deployment": []}
    size = len(windows.ids)
    for start in range(0, size, data.BATCH):
        batch = windows.take(slice(start, start + data.BATCH), device)
        filled = model.top5_nll(batch).cpu().numpy() if common or not scalar else None
        if common:
            batches["common"].append(filled)
        batches["deployment"].append(model(batch).cpu().numpy() if scalar else filled)
    scores = {key: np.concatenate(value) for key, value in batches.items() if value}
    if any(not np.isfinite(value).all() for value in scores.values()):
        raise ValueError("Nonfinite Student score.")
    return scores


def public_iterator(length, rng):
    while True:
        yield from torch.randperm(length, generator=rng).split(data.BATCH)


def load_eval(path, vocab):
    raw = data.read_npz(path, ("window_uid", *data.WINDOW_FIELDS, "label", "recording_group"))
    return data.encode(raw, vocab), raw["label"], raw["window_uid"]


def make_model(manifest, device):
    return Student(len(manifest["id_vocab"])).to(device)


def train(args, defaults, device):
    group, seed = args.group, args.seed
    vocab = np.asarray(defaults["id_vocab"])
    commit = run.commit()
    if not args.smoke and (len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit)):
        raise ValueError("Formal training requires an exported clean Git commit.")
    early = getattr(args, "followup_early", False)
    dense = getattr(args, "followup_dense", False)
    variant = getattr(args, "local_variant", None)
    holdout = getattr(args, "followup_holdout", False)
    followup = early or dense or holdout
    if variant and (group != "A" or followup or args.smoke):
        raise ValueError("Local-only variants require a formal A run without follow-up packs.")
    public_options = {}
    if followup:
        groups = ("B", "E") if dense else ("B", "C")
        if (
            sum((early, dense, holdout)) != 1
            or group not in groups
            or args.pack is None
            or args.smoke
        ):
            raise ValueError("Invalid follow-up mode, group, or pack.")
        planned = json.loads((args.pack / "manifest.json").read_text(encoding="utf-8"))
        if planned.get("pack") not in ("P0", "P1", "P2") or planned.get("commit") != commit:
            raise ValueError("Expected a registered follow-up pack from the current commit.")
        public_options["expected_count"] = planned["windows"]
        if holdout:
            if defaults["approval_digest"] != planned["approval_digest"]:
                raise ValueError(
                    "Holdout pack and local pool require the same approved window plan."
                )
            public_options["teacher_sha256"] = defaults["fold_teacher_sha256"]
    reader = {"B": "A-prime", "E": "A-prime-normal"}[group] if dense else group
    public, targets, pack = data.load_public(reader, args.pack, vocab, **public_options)
    if dense:
        target_data = data.read_npz(args.pack / "message_scores.npz", ("window_uid", "msg_nll"))
        if data.uid_digest(target_data["window_uid"]) != pack["window_uid_sha256"]:
            raise ValueError("Per-message targets do not match the window order.")
        targets = target_data["msg_nll"]
        if targets.shape != (len(public.ids), data.WINDOW) or not np.isfinite(targets).all():
            raise ValueError("Per-message targets are incomplete or nonfinite.")
    if pack is not None and pack["window_table_hash"] != defaults["window_table_hash"]:
        raise ValueError("Shared corpus and public pack use distinct window tables.")
    torch.manual_seed(seed)
    local_raw = data.read_npz(args.shared / "local.npz", ("window_uid", *data.WINDOW_FIELDS))
    local_hash = data.uid_digest(local_raw["window_uid"])
    if not args.smoke and defaults["local_uid_sha256"] != local_hash:
        raise ValueError("Local batch order differs from the registered shared manifest.")
    local = data.encode(local_raw, vocab)
    del local_raw
    out = args.out
    out.mkdir(parents=True)
    if variant:
        last, width, layers = LOCAL_VARIANTS[variant]
        if len(local.ids) != 112613:
            raise ValueError("Local-only variants require the full 112,613-window pool.")
        network = Student(len(vocab), width=width, layers=layers).to(device)
    else:
        network = DenseStudent(len(vocab)).to(device) if dense else make_model(defaults, device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.001, weight_decay=0.01)
    if group in ("B", "E"):
        mean, std = float(targets.mean()), float(targets.std())
        if std <= 1e-6:
            raise ValueError("Teacher scores have no usable variance.")
        targets = (targets - mean) / std
        target_info = {"mean": mean, "std": std}
    else:
        target_info = None
    if targets is not None:
        targets = torch.as_tensor(targets, dtype=torch.float32)
    when = (2,) if args.smoke else data.STEPS
    if followup:
        when = tuple(range(39, 937, 39))
    if variant:
        when = tuple([s for i in range(1, 13) if (s := round(i * 3519 / 4)) < last] + [last])
    dev = None if args.smoke else load_eval(args.shared / "dev.npz", vocab)
    if dev is not None and data.uid_digest(dev[2]) != defaults["dev_uid_sha256"]:
        raise ValueError("Development IDs differ from the registered shared manifest.")
    params = sum(p.numel() for p in network.parameters())
    config = {
        "group": group,
        "seed": seed,
        "smoke": args.smoke,
        "commit": commit,
        "device": str(device),
        "gpu_model": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "teacher_sha256": pack["teacher_sha256"] if group in ("B", "E") else None,
        "pack": str(args.pack) if args.pack is not None else None,
        "public_uid_sha256": pack.get("window_uid_sha256") if pack else None,
        "local_uid_sha256": local_hash,
        "window_table_hash": defaults["window_table_hash"],
        "vocabulary_size": len(vocab),
        "vocabulary_sha256": data.uid_digest(vocab),
        "parameters": params,
        "optimizer": {
            "name": "AdamW",
            "learning_rate": 0.001,
            "weight_decay": 0.01,
            "gradient_clip": 1.0,
            "batch": data.BATCH,
        },
        "local_mask_seed": seed + 10,
        "public_mask_seed": seed + 20,
        "public_order_seed": seed + 30,
        "checkpoints": when,
        "target_normalization": target_info,
        "held_family": pack["held_family"] if pack else None,
    }
    if followup:
        config["followup_pack"] = pack["pack"]
        config["dense"] = dense
    if holdout:
        config["approval_digest"] = defaults["approval_digest"]
    if variant:
        config.update({"local_variant": variant, "width": width, "layers": layers})
        dyno = np.asarray(defaults["development_dyno"], dtype=bool)
        if dyno.shape != dev[1].shape:
            raise ValueError("Development dyno flags must match the registered UID order.")
    data.write_json(out / "config.json", config)
    local_mask_rng = torch.Generator().manual_seed(seed + 10)
    public_mask_rng = torch.Generator().manual_seed(seed + 20)
    perm_rng = torch.Generator().manual_seed(seed + 30)
    public_batches = public_iterator(len(public.ids), perm_rng) if public is not None else None
    logs, history, held_history = [], {}, {}
    started = time.monotonic()
    for step in range(1, when[-1] + 1):
        network.train()
        local_step = (step - 1) % 3519 if variant else step - 1
        begin = local_step * data.BATCH
        end = len(local.ids) if variant and local_step == 3518 else begin + data.BATCH
        local_batch = local.take(slice(begin, end), device)
        local_loss = network.masked_nll(
            local_batch, random_mask(len(local_batch.ids), local_mask_rng, device)
        ).mean()
        terms = {"local_mlm": local_loss}
        if public_batches is not None:
            idx = next(public_batches)
            batch = public.take(idx, device)
            terms["public_mlm"] = network.masked_nll(
                batch, random_mask(len(idx), public_mask_rng, device)
            ).mean()
            if targets is not None:
                prediction = network.message_scores(batch) if dense else network(batch)
                target = targets[idx].to(device)
                if group in ("B", "E"):
                    terms["teacher_mse"] = F.mse_loss(prediction, target)
                else:
                    terms["label_bce"] = F.binary_cross_entropy_with_logits(prediction, target)
        loss = sum(terms.values())
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite Student loss at optimizer step {step}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        logs.append({"step": step, **{key: float(v.detach()) for key, v in terms.items()}})
        if step in when:
            save_checkpoint(out / f"step-{step}.pt", network)
            print(f"{group} seed={seed} step={step} {logs[-1]}", flush=True)
            if dev is not None:
                windows, labels, ids = dev
                scores = predict(network, windows, device, group, common=False)["deployment"]
                held = config["held_family"]
                ignore = [k for k, n in road.ATTACKS.items() if n.removeprefix("masq_") == held]
                m = basic_metrics(scores, labels, ignore)
                if variant:
                    main = dyno | (labels > 0)
                    m["dyno_only_normals"] = basic_metrics(scores[main], labels[main])
                    normal = labels == 0
                    m["road_vs_dyno_normal_auc"] = screen._auc(
                        scores[normal & dyno], scores[normal & ~dyno]
                    )
                if followup and ignore:
                    per_class = basic_metrics(scores, labels)["per_class"]
                    held_history[step] = {
                        name: row
                        for name, row in per_class.items()
                        if name.removeprefix("masq_") == held
                    }
                save_npz(
                    out / f"dev-step-{step}.npz", window_uid=ids, labels=labels, deployment=scores
                )
                history[step] = m
                print(
                    f"{group} seed={seed} step={step} dev macro AUROC={m['macro_auc']:.6f}",
                    flush=True,
                )
    summary = {"seconds": time.monotonic() - started, "loss": logs, "development": history}
    if followup:
        summary["held_development"] = held_history
    if history:
        selected = (
            when[-1]
            if variant
            else max(history, key=lambda step: (history[step]["macro_auc"], -step))
        )
        summary["selected_step"] = selected
        network.load_state_dict(
            torch.load(out / f"step-{selected}.pt", map_location=device, weights_only=True)
        )
        windows, labels, ids = dev
        selected_scores = predict(network, windows, device, group)
        save_npz(out / "development-selected.npz", window_uid=ids, labels=labels, **selected_scores)
        summary["selected_common"] = basic_metrics(selected_scores["common"], labels, ignore)
        if variant:
            torch.set_num_threads(2)
            cpu = torch.device("cpu")
            network.to(cpu)
            sample = windows.take(slice(0, 128), cpu)
            predict(network, sample, cpu, group, common=False)
            timer = time.perf_counter()
            predict(network, sample, cpu, group, common=False)
            summary["cpu_ms_per_window"] = 1000 * (time.perf_counter() - timer) / len(sample.ids)
        if group in ("B", "E") and not holdout:
            reference = run.RUNS / data.TEACHER / "msgscores-dev.npz"
            with np.load(reference) as teacher:
                np.testing.assert_array_equal(ids, teacher["dev_idx"])
                np.testing.assert_array_equal(labels, teacher["dev_label"])
                teacher_scores = screen.window_scores(teacher["dev_nll"], k=5)
                teacher_messages = teacher["dev_nll"] if dense else None
            keep = ~np.isin(labels, ignore)
            summary["teacher_spearman"] = concordance(
                selected_scores["deployment"][keep], teacher_scores[keep], labels[keep]
            )
            if dense:
                with torch.inference_mode():
                    predicted = np.concatenate(
                        [
                            network.message_scores(windows.take(slice(i, i + data.BATCH), device))
                            .cpu()
                            .numpy()
                            for i in range(0, len(ids), data.BATCH)
                        ]
                    )
                summary["message_spearman"] = concordance(
                    predicted[keep].reshape(-1),
                    teacher_messages[keep].reshape(-1),
                    np.repeat(labels[keep], data.WINDOW),
                )
        print(f"{group} seed={seed} selected step {selected} on the development set.", flush=True)
    data.write_json(out / "metrics.json", summary)


def formal_evaluate(args, defaults, device):
    plan = json.loads(args.lock.read_text(encoding="utf-8"))
    if (
        plan["stage"] != 4
        or plan["commit"] != run.commit()
        or plan["window_table_hash"] != defaults["window_table_hash"]
    ):
        raise ValueError("The Stage 4 lock does not match the committed scorer and window table.")
    if not plan["runs"]:
        raise ValueError("No frozen runs specified.")
    if str(args.out.resolve()) != plan["result_root"]:
        raise ValueError("Use the official output directory declared by the Stage 4 lock.")
    if args.shard_count != plan["shard_count"] or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("The Stage 4 shard index is outside its declared range.")
    entries = plan["runs"][args.shard_index :: args.shard_count]
    if not entries:
        raise ValueError("No frozen runs assigned to this shard.")
    out = args.out / f"shard-{args.shard_index}-of-{args.shard_count}"
    if out.exists():
        raise FileExistsError(f"Formal shard was already reserved at {out}.")
    frozen = []
    for entry in entries:
        path = Path(entry["run_path"])
        config_bytes = (path / "config.json").read_bytes()
        if hashlib.sha256(config_bytes).hexdigest() != entry["config_sha256"]:
            raise ValueError(f"Frozen configuration mismatch in {path}.")
        config = json.loads(config_bytes)
        checkpoint = path / f"step-{entry['step']}.pt"
        with checkpoint.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != entry["checkpoint_sha256"] or config["smoke"]:
            raise ValueError(f"Frozen checkpoint mismatch in {path}.")
        frozen.append((entry, config, checkpoint))
    context = data.RoadWindows.load()
    if context.hash != defaults["window_table_hash"]:
        raise ValueError("ROAD v2 window table changed after locking.")
    if data.uid_digest(context.test) != defaults["test_uid_sha256"]:
        raise ValueError("Test window order differs from the registered manifest.")
    vocab = np.asarray(defaults["id_vocab"])
    labels = context.table["label"][context.test]
    cal, cal_labels, cal_ids = load_eval(args.shared / "calibration.npz", vocab)
    if not np.all(cal_labels == 0) or not np.array_equal(cal_ids, context.calibration):
        raise ValueError("Calibration must use the registered normal windows.")
    with np.load(args.teacher_scores) as teacher:
        if teacher["teacher_sha256"].item() != data.TEACHER_SHA256:
            raise ValueError("The formal Teacher reference checkpoint does not match.")
        np.testing.assert_array_equal(context.test, teacher["window_uid"])
        np.testing.assert_array_equal(labels, teacher["labels"])
        teacher_scores = teacher["score_top5"]
    out.mkdir(parents=True)
    test = data.encode(context.raw(context.test), vocab)
    for entry, config, checkpoint in frozen:
        model = make_model(defaults, device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        group = config["group"]
        preds = predict(model, test, device, group)
        cal_preds = predict(model, cal, device, group)
        stats = {}
        for scorer, scores in preds.items():
            q99 = float(np.quantile(cal_preds[scorer], 0.99))
            row = basic_metrics(scores, labels)
            row["q99"] = q99
            row["fpr"] = float(np.mean(scores[labels == 0] > q99))
            row["tpr"] = float(np.mean(scores[labels > 0] > q99))
            if group in ("B", "E") and scorer == "deployment":
                row["teacher_spearman"] = concordance(scores, teacher_scores, labels)
            stats[scorer] = row
        save_npz(out / f"{entry['name']}.npz", window_uid=context.test, labels=labels, **preds)
        data.write_json(
            out / f"{entry['name']}.json", {"config": config, "step": entry["step"], **stats}
        )
        print(
            f"{entry['name']} deployment AUROC: {stats['deployment']['pooled_auc']:.6f}", flush=True
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="operation", required=True)
    train_cli = actions.add_parser("train")
    train_cli.add_argument("--group", choices=tuple(data.GROUP_PACK_KIND), required=True)
    train_cli.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    train_cli.add_argument("--pack", type=Path)
    train_cli.add_argument("--smoke", action="store_true")
    train_cli.add_argument("--followup-early", action="store_true")
    train_cli.add_argument("--followup-dense", action="store_true")
    train_cli.add_argument("--followup-holdout", action="store_true")
    train_cli.add_argument("--local-variant", choices=tuple(LOCAL_VARIANTS))
    test_cli = actions.add_parser("formal-evaluate")
    test_cli.add_argument("--lock", type=Path, required=True)
    test_cli.add_argument("--teacher-scores", type=Path, required=True)
    test_cli.add_argument("--shard-count", type=int, default=1)
    test_cli.add_argument("--shard-index", type=int, default=0)
    for action in (train_cli, test_cli):
        action.add_argument("--shared", type=Path, required=True)
        action.add_argument("--out", type=Path, required=True)
        action.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    defaults = json.loads((args.shared / "manifest.json").read_text(encoding="utf-8"))
    if args.operation == "train":
        train(args, defaults, device)
    else:
        formal_evaluate(args, defaults, device)


if __name__ == "__main__":
    main()
