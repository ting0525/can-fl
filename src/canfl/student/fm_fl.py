"""2.3-11 F stage: single-machine FedAvg simulation of FM-guided Students.

Cars own disjoint slices of the expanded local pool (by recording, see the car map JSON).
Every round each car starts from the global model, trains on 6 % of its own windows (about
three passes over 50 rounds) and, for the FM groups, on batches of the knowledge pack that it
cached once; the server averages parameters weighted by each car's window count (D25). The FM
never runs during federated training, and detection on a car needs only the Student.

Groups: S1 (pure FedAvg, no FM), init (FM only initializes the model, then FedAvg on local
filling), main (knowledge pack used every round) and C (true labels every round, reference).
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from canfl.student import data, fm_train
from canfl.student.model import Windows, random_mask
from canfl.student.prepare import save_npz
from canfl.teacher import run

ROUNDS = 50
SHARE = 0.06
LOW_DATA = 1000
CLOUD_STEPS = 2048
FL_GROUPS = {
    # name: (pack every round, FM init, true labels)
    "S1": (False, False, False),
    "init": (False, True, False),
    "main": (True, False, False),
    "C": (True, False, True),
}


def car_indices(context, uids, car_map):
    """Map each car to positions in the fixed local order; ``rec:A``/``rec:B`` halve by time."""
    rec = context.recordings[uids]
    rows = context.table[uids]
    cars = {}
    for car, parts in car_map.items():
        chosen = []
        for part in parts:
            name, _, half = part.partition(":")
            pos = np.flatnonzero(rec == name)
            if half:
                order = pos[np.lexsort((rows["start"][pos], rows["seg"][pos]))]
                mid = len(order) // 2
                pos = np.sort(order[:mid] if half == "A" else order[mid:])
            chosen.append(pos)
        cars[car] = np.sort(np.concatenate(chosen))
    flat = np.concatenate(list(cars.values()))
    if len(np.unique(flat)) != len(flat):
        raise ValueError("A local window belongs to more than one car.")
    return cars


def average(states, weights):
    total = float(sum(weights))
    out = {}
    for key in states[0]:
        if states[0][key].is_floating_point():
            out[key] = sum(s[key] * (w / total) for s, w in zip(states, weights, strict=True))
        else:
            out[key] = states[0][key].clone()
    return out


def train(args):
    pack_every, fm_init, labels_on = FL_GROUPS[args.group]
    commit = run.commit()
    if not args.smoke and (len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit)):
        raise ValueError("Formal training requires an exported clean Git commit.")
    device = torch.device(args.device)
    context = data.RoadWindows.load()
    shared = json.loads((args.shared / "manifest.json").read_text(encoding="utf-8"))
    vocab = np.asarray(shared["id_vocab"])
    local, raw = fm_train.load_windows(args.shared / "local.npz", vocab)
    car_map = json.loads(args.cars.read_text(encoding="utf-8"))
    cars = car_indices(context, raw["window_uid"], car_map)
    rng = np.random.default_rng(args.seed + 40)
    if args.low_data:
        cars = {
            k: np.sort(rng.choice(v, min(LOW_DATA, len(v)), replace=False)) for k, v in cars.items()
        }
    sizes = {k: len(v) for k, v in cars.items()}
    del raw
    dev, dev_raw = fm_train.load_windows(
        args.shared / "dev.npz", vocab, ("label", "recording_group")
    )
    dev_labels = dev_raw["label"]
    dyno = np.asarray(shared["development_dyno"], dtype=bool)
    cal, _ = fm_train.load_windows(args.calibration, vocab, ("label", "recording_group"))
    half_a, half_b = fm_train.calibration_halves(len(cal.ids))
    cal_a = Windows(*(t[half_a] for t in cal))
    cal_b = Windows(*(t[half_b] for t in cal))
    pack, target, feat_target = None, None, None
    if pack_every or fm_init:
        meta = json.loads((args.pack / "manifest.json").read_text(encoding="utf-8"))
        pack, pack_raw = fm_train.load_windows(args.pack / "windows.npz", vocab)
        if data.uid_digest(pack_raw["window_uid"]) != meta["window_uid_sha256"]:
            raise ValueError("Pack windows differ from their manifest.")
        if labels_on:
            lab = data.read_npz(
                args.pack / "labels.npz", ("window_uid", "is_attack", "family", "recording_group")
            )
            target = torch.as_tensor(lab["is_attack"].astype(np.float32))
        else:
            sc = data.read_npz(
                args.pack / "fm_scores.npz", ("window_uid", "score_top5", "teacher_seen")
            )
            raw_target = sc["score_top5"].astype(np.float32)
            target = torch.as_tensor((raw_target - raw_target.mean()) / raw_target.std())
            ft = data.read_npz(args.pack / f"fm_feat_{args.feat}.npz", ("window_uid", "feat"))
            feat_target = torch.as_tensor(ft["feat"].astype(np.float32))
    width, layers = fm_train.SIZES[args.size]
    feat = args.feat if (pack_every or fm_init) and not labels_on else None
    torch.manual_seed(args.seed)
    model = fm_train.FMStudent(len(vocab), width=width, layers=layers, feat=feat).to(device)
    head = pack_every or fm_init
    order_rng = torch.Generator().manual_seed(args.seed + 30)
    mask_rng = torch.Generator().manual_seed(args.seed + 10)

    def pack_terms(score_step):
        idx = torch.randint(len(pack.ids), (data.BATCH,), generator=order_rng)
        part = pack.take(idx, device)
        score, out = model.pack_outputs(part)
        terms = {}
        if feat_target is not None:
            terms["fm_feat"] = F.mse_loss(out, feat_target[idx].to(device))
        if score_step:
            goal = target[idx].to(device)
            if labels_on:
                terms["label_bce"] = F.binary_cross_entropy_with_logits(score, goal)
            else:
                terms["fm_score"] = F.mse_loss(score, goal)
        return terms

    def step(terms):
        loss = sum(terms.values())
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

    rounds = 2 if args.smoke else ROUNDS
    score_from = (
        1
        if args.schedule == "J"
        else math.floor(rounds * fm_train.LONG / (fm_train.LONG + fm_train.PHASE2)) + 1
    )
    config = {
        "group": args.group,
        "size": args.size,
        "feat": feat,
        "schedule": args.schedule,
        "seed": args.seed,
        "low_data": args.low_data,
        "smoke": args.smoke,
        "commit": commit,
        "cars": sizes,
        "car_map": car_map,
        "rounds": rounds,
        "share_per_round": SHARE,
        "score_from_round": score_from if pack_every else None,
        "cloud_init_steps": CLOUD_STEPS if fm_init else 0,
        "pack": str(args.pack) if pack is not None else None,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    args.out.mkdir(parents=True)
    data.write_json(args.out / "config.json", config)
    started = time.monotonic()
    if fm_init:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        model.train()
        for _ in range(4 if args.smoke else CLOUD_STEPS):
            step(pack_terms(True))
    cursor = {k: 0 for k in cars}
    perm = {k: rng.permutation(v) for k, v in cars.items()}
    history, comm = {}, 0
    n_params = config["parameters"]
    for r in range(1, rounds + 1):
        global_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        states, weights = [], []
        for car, pos in perm.items():
            model.load_state_dict(global_state)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
            model.train()
            steps = max(1, math.ceil(SHARE * len(pos) / data.BATCH))
            for _ in range(steps):
                take = np.take(pos, range(cursor[car], cursor[car] + data.BATCH), mode="wrap")
                cursor[car] = (cursor[car] + data.BATCH) % len(pos)
                batch = local.take(torch.as_tensor(take), device)
                mask = random_mask(len(take), mask_rng, device)
                terms = {"local_mlm": model.masked_nll(batch, mask).mean()}
                if pack_every:
                    terms.update(pack_terms(r >= score_from))
                step(terms)
            states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            weights.append(sizes[car])
        model.load_state_dict(average(states, weights))
        comm += 2 * len(cars) * n_params * 4
        dev_scores = fm_train.score_windows(model, dev, device, head)
        ref = fm_train.score_windows(model, cal_a, device, head)
        fused = fm_train.fuse(ref, dev_scores)
        row = fm_train.auc_metrics(fused, dev_labels, dyno)
        row["communication_bytes"] = comm
        history[r] = row
        torch.save(
            {k: v.detach().cpu() for k, v in model.state_dict().items()},
            args.out / f"round-{r}.pt",
        )
        save_npz(args.out / f"dev-round-{r}.npz", labels=dev_labels, fused=fused, **dev_scores)
        print(
            f"{args.group} seed={args.seed} low={args.low_data} round={r} "
            f"fused macro={row['macro_auc']:.4f} dyno={row['dyno_macro_auc']:.4f}",
            flush=True,
        )
    selected = max(history, key=lambda k: (history[k]["macro_auc"], -k))
    for r in history:
        if r not in (selected, rounds):
            (args.out / f"round-{r}.pt").unlink()
    model.load_state_dict(torch.load(args.out / f"round-{selected}.pt", weights_only=True))
    dev_scores = fm_train.score_windows(model, dev, device, head)
    ref_a = fm_train.score_windows(model, cal_a, device, head)
    ref_b = fm_train.score_windows(model, cal_b, device, head)
    fused_dev, fused_b = fm_train.fuse(ref_a, dev_scores), fm_train.fuse(ref_a, ref_b)
    threshold = float(np.quantile(fused_b, 0.99))
    final = fm_train.auc_metrics(fused_dev, dev_labels, dyno)
    alarms = fused_dev > threshold
    final.update(q99=threshold, fpr=float(alarms[dev_labels == 0].mean()))
    rec = dev_raw["recording_group"]
    per_car = {}
    for car, parts in car_map.items():
        names = {p.partition(":")[0] for p in parts}
        normal = (dev_labels == 0) & np.isin(rec, list(names))
        per_car[car] = float(alarms[normal].mean()) if normal.any() else None
    summary = {
        "seconds": time.monotonic() - started,
        "selected_round": selected,
        "history": history,
        "selected": final,
        "per_car_fpr": per_car,
        "pack_bytes_once": sum(
            json.loads((args.pack / "manifest.json").read_text())["bytes"][k]
            for k in ("windows.npz", "fm_scores.npz", f"fm_feat_{args.feat}.npz")
        )
        if pack_every and not labels_on
        else None,
    }
    data.write_json(args.out / "metrics.json", summary)
    print(f"{args.group} seed={args.seed} selected round {selected}; done.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=tuple(FL_GROUPS), required=True)
    parser.add_argument("--size", choices=tuple(fm_train.SIZES), required=True)
    parser.add_argument("--feat", choices=tuple(fm_train.FEATS), required=True)
    parser.add_argument("--schedule", choices=("J", "T"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cars", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--low-data", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
