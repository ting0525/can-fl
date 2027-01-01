"""2.3-25: federated Students taught by the Teacher's per-message scores.

Single-machine simulation with five cars (scripts/student_fm_cars.json). ROAD has one vehicle, so
the cars are five groups of its recordings. Each round every car trains on 30 % of its own windows.

    B  every car alone, with the knowledge pack        (no averaging)
    C  FedAvg, without the knowledge pack              (masked prediction only)
    D  FedAvg, with the knowledge pack                 (main method)

Rounds 1-50 train masked prediction only; rounds 51-60 add the score loss of the pack (B, D).
The optimizer restarts every round in all three groups, and a car sees the same windows, masks,
pack batches and dropout noise in B and D, so B and D differ only in the averaging. No checkpoint
is chosen: the last round is the result. C and D also keep the global model of every round
(``rounds/``): the reference for the platform with a real server. This file never reads a label
for training, and it never reads a window of the final test.

``--offline`` (4.4-3) takes a plan of ``canfl.fleet.faults.stretches``: a car that is cut off
trains one more round for nothing, then it stands still until it is back, and the average of a
round is over the cars that were there. Without it nothing changes.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from canfl.fleet import faults
from canfl.student import data, fm_fl, fm_train
from canfl.student.model import Windows, random_mask
from canfl.student.prepare import save_npz
from canfl.teacher import run

ROUNDS, WARM, SHARE = 60, 50, 0.30
SMOKE_ROUNDS, SMOKE_WARM, SMOKE_STEPS = 2, 1, 2
CURVE_ROUNDS = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 51, 52, 54, 56, 58, 60)
GROUPS = {  # name: (knowledge pack, averaging)
    "B": (True, False),
    "C": (False, True),
    "D": (True, True),
}


def split_points(context, local_uids, car_map):
    """First window of the second half of every recording that two cars share."""
    rec, rows = context.recordings[local_uids], context.table[local_uids]
    shared = {p.partition(":")[0] for parts in car_map.values() for p in parts if ":" in p}
    points = {}
    for name in sorted(shared):
        pos = np.flatnonzero(rec == name)
        order = pos[np.lexsort((rows["start"][pos], rows["seg"][pos]))]
        first = order[len(order) // 2]
        points[name] = (int(rows["seg"][first]), int(rows["start"][first]))
    return points


def car_of(context, uids, car_map, points):
    """Car name of every window (empty string: no car owns its recording)."""
    rec, rows = context.recordings[uids], context.table[uids]
    out = np.full(len(uids), "", dtype=f"<U{max(map(len, car_map))}")
    for car, parts in car_map.items():
        for part in parts:
            name, _, half = part.partition(":")
            mine = rec == name
            if half:
                seg, start = points[name]
                late = (rows["seg"] > seg) | ((rows["seg"] == seg) & (rows["start"] >= start))
                mine &= late if half == "B" else ~late
            if (out[mine] != "").any():
                raise ValueError("A window belongs to more than one car.")
            out[mine] = car
    return out


def pack_targets(folder, uids):
    """Standardised Teacher score of every message (same formula as fm_train, S1+dense)."""
    msg = data.read_npz(folder / "fm_msg_nll.npz", ("window_uid", "msg_nll"))
    np.testing.assert_array_equal(msg["window_uid"], uids)
    return standardise(msg["msg_nll"], len(uids))


def standardise(scores, windows):
    raw = scores.astype(np.float32)
    if raw.shape != (windows, data.WINDOW) or not np.isfinite(raw).all():
        raise ValueError("Per-message Teacher scores must be finite, one per message.")
    return torch.as_tensor((raw - raw.mean()) / raw.std())


def steps_per_round(n, smoke=False, share=SHARE):
    return SMOKE_STEPS if smoke else math.ceil(share * n / data.BATCH)


class Car:
    """Data order of one car. Two cars with the same seed and index see the same batches."""

    def __init__(self, name, index, positions, seed, pack_size):
        self.name, self.index, self.seed = name, index, seed
        rng = np.random.default_rng([seed, 40, index])
        self.positions = rng.permutation(positions)
        self.cursor = 0
        self.masks = torch.Generator().manual_seed(seed * 1000 + 100 + index)
        self.order = torch.Generator().manual_seed(seed * 1000 + 300 + index)
        self.pack_size, self.queue = pack_size, []

    def local_batch(self):
        at = np.arange(self.cursor, self.cursor + data.BATCH)
        self.cursor = (self.cursor + data.BATCH) % len(self.positions)
        return torch.as_tensor(np.take(self.positions, at, mode="wrap"))

    def pack_batch(self):
        if not self.queue:
            order = torch.randperm(self.pack_size, generator=self.order)
            self.queue = list(order.split(data.BATCH))
        return self.queue.pop(0)

    def noise(self, round_):
        """Dropout noise of this car in this round, the same in every group. The seeds start at
        500,100, far from the seeds of the masks and of the pack order (at most 4,304)."""
        torch.manual_seed(self.seed * 1_000_000 + 500_000 + round_ * 100 + self.index)


def one_round(model, car, local, pack, target, device, steps, scores_on, round_, go_on=None):
    """Local training of one car, starting from the weights that are in ``model`` now.

    Returns the mean losses and the number of steps. Only a car on the real platform gives
    ``go_on``: it is asked before every step but the first, and False ends the round early.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    model.train()
    car.noise(round_)
    sums, done = {}, 0
    for _ in range(steps):
        if done and go_on is not None and not go_on(done):
            break
        batch = local.take(car.local_batch(), device)
        mask = random_mask(len(batch.ids), car.masks, device)
        terms = {"local_mlm": model.masked_nll(batch, mask).mean()}
        if scores_on:
            idx = car.pack_batch()
            msg = model.pack_outputs(pack.take(idx, device), messages=True)[2]
            terms["fm_score_msg"] = F.mse_loss(msg, target[idx].to(device))
        loss = sum(terms.values())
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss: car {car.name}, round {round_}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        for k, v in terms.items():
            sums[k] = sums.get(k, 0.0) + float(v.detach())
        done += 1
    return {k: v / done for k, v in sums.items()}, done


def state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def keep(weights, path):
    path.parent.mkdir(exist_ok=True)
    torch.save({k: v.cpu() for k, v in weights.items()}, path)


def simulate(model, cars, sizes, average, train_car, rounds, after_round, offline=None):
    """The federated loop. ``train_car(model, car, round)`` trains in place and returns losses.

    ``offline``: a plan (its rounds count from 0). The update of a ``lost`` round is thrown away.
    In an ``away`` round the car does nothing, so its data order and masks stand still too. When
    no update arrives, the model stays as it is.
    """
    start = state(model)
    own = {name: start for name in cars}
    nothing = (set(), set())
    gone = dict.fromkeys(cars, nothing) if offline is None else faults.work(offline)
    logs = []
    for r in range(1, rounds + 1):
        losses, came = {}, []
        for name, car in cars.items():
            lost, away = gone[name]
            if r - 1 in away:
                continue
            model.load_state_dict(own[name])
            losses[name] = train_car(model, car, r)
            if r - 1 not in lost:
                own[name] = state(model)
                came.append(name)
        if average and came:
            merged = fm_fl.average([own[n] for n in came], [sizes[n] for n in came])
            own = {name: merged for name in cars}
        logs.append({"round": r, "losses": losses} | ({} if offline is None else {"came": came}))
        after_round(r, own)
    return own, logs


def train(args):
    pack_on, average = GROUPS[args.group]
    commit = run.commit()
    if not args.smoke and (len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit)):
        raise ValueError("Formal training requires an exported clean Git commit.")
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists; nothing is overwritten")
    device = torch.device(args.device)
    context = data.RoadWindows.load()
    shared = json.loads((args.shared / "manifest.json").read_text(encoding="utf-8"))
    vocab = np.asarray(shared["id_vocab"])
    local, raw = fm_train.load_windows(args.shared / "local.npz", vocab)
    uids = raw["window_uid"]
    if data.uid_digest(uids) != shared["local_uid_sha256"]:
        raise ValueError("Local window order differs from the registered manifest.")
    car_map = json.loads(args.cars.read_text(encoding="utf-8"))
    owned = fm_fl.car_indices(context, uids, car_map)
    points = split_points(context, uids, car_map)
    names = car_of(context, uids, car_map, points)
    for name, pos in owned.items():
        np.testing.assert_array_equal(np.flatnonzero(names == name), pos)
    if sum(len(v) for v in owned.values()) != len(uids):
        raise ValueError("Some local windows belong to no car.")
    sizes = {k: len(v) for k, v in owned.items()}

    pack, target, meta = None, None, None
    if pack_on:
        meta = json.loads((args.pack / "manifest.json").read_text(encoding="utf-8"))
        pack, pack_raw = fm_train.load_windows(args.pack / "windows.npz", vocab)
        if data.uid_digest(pack_raw["window_uid"]) != meta["window_uid_sha256"]:
            raise ValueError("Pack windows differ from their manifest.")
        if np.intersect1d(pack_raw["window_uid"], uids).size:
            raise ValueError("The pack and the local windows overlap.")
        target = pack_targets(args.pack, pack_raw["window_uid"])

    extra = ("label", "recording_group")
    dev, dev_raw = fm_train.load_windows(args.shared / "dev.npz", vocab, extra)
    dev_labels = dev_raw["label"]
    cal, _ = fm_train.load_windows(args.calibration, vocab, extra)
    half_a, _ = fm_train.calibration_halves(len(cal.ids))
    cal_a = Windows(*(t[half_a] for t in cal))

    width, layers = fm_train.SIZES["M"]
    torch.manual_seed(args.seed)
    model = fm_train.FMStudent(len(vocab), width=width, layers=layers, dense=True).to(device)
    cars = {
        n: Car(n, i, owned[n], args.seed, len(pack.ids) if pack_on else 0)
        for i, n in enumerate(owned)
    }
    rounds, warm = (SMOKE_ROUNDS, SMOKE_WARM) if args.smoke else (ROUNDS, WARM)
    steps, share = {n: steps_per_round(sizes[n], args.smoke) for n in cars}, SHARE
    if args.short:  # compared with the platform on a CPU, never scored
        rounds, warm, share = int(args.short[0]), int(args.short[1]), float(args.short[2])
        steps = {n: steps_per_round(sizes[n], share=share) for n in cars}
    offline = None
    if args.offline is not None:
        offline = faults.by_upload(json.loads(args.offline.read_text(encoding="utf-8")))
        if not average or list(offline["offline"]) != list(cars) or offline["rounds"] != rounds:
            raise ValueError("The plan is for other cars or rounds, or nothing is averaged.")
    params = sum(p.numel() for p in model.parameters())
    config = {
        "group": args.group,
        "seed": args.seed,
        "smoke": args.smoke,
        "short": args.short,
        "commit": commit,
        "cars": sizes,
        "car_map": car_map,
        "split_points": points,
        "rounds": rounds,
        "score_from_round": warm + 1 if pack_on else None,
        "share_per_round": share,
        "steps_per_round": steps,
        "average": average,
        "offline": offline,
        "pack": str(args.pack) if pack_on else None,
        "pack_uid_sha256": meta["window_uid_sha256"] if pack_on else None,
        "local_uid_sha256": data.uid_digest(uids),
        "parameters": params,
        "bytes_per_car_and_round": 2 * params * 4 if average else 0,
        "optimizer": {"name": "AdamW", "lr": 1e-3, "weight_decay": 0.01, "clip": 1.0},
    }
    args.out.mkdir(parents=True)
    data.write_json(args.out / "config.json", config)
    started, curve = time.monotonic(), {}
    # from this round on the global model has learned the Teacher's scores
    learned = 1 + (warm if offline is None else faults.learned_in(offline, warm))

    def train_car(net, car, r):
        on = pack_on and r > warm
        return one_round(net, car, local, pack, target, device, steps[car.name], on, r)[0]

    def after_round(r, own):
        if not average:
            return
        merged = own[next(iter(cars))]
        keep(merged, args.out / "rounds" / f"{r:02d}.pt")
        # The curve is only for the figure; it chooses nothing. B would need five models.
        if args.short or (r not in CURVE_ROUNDS and r != rounds):
            return
        model.load_state_dict(merged)
        head = pack_on and r >= learned
        scores = fm_train.score_windows(model, dev, device, head)
        ref = fm_train.score_windows(model, cal_a, device, head)
        curve[r] = fm_train.auc_metrics(fm_train.fuse(ref, scores), dev_labels)["macro_auc"]
        print(f"{args.group} seed={args.seed} round={r} macro={curve[r]:.4f}", flush=True)

    own, logs = simulate(model, cars, sizes, average, train_car, rounds, after_round, offline)
    for name, weights in ({"global": own[next(iter(cars))]} if average else own).items():
        keep(weights, args.out / f"{name}.pt")
    save_npz(args.out / "car-uids.npz", uid=uids, car=names)
    data.write_json(
        args.out / "metrics.json",
        {"seconds": time.monotonic() - started, "curve": curve, "loss": logs},
    )
    print(f"{args.group} seed={args.seed} done.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=tuple(GROUPS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cars", type=Path, default=Path("scripts/student_fm_cars.json"))
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--short", nargs=3, metavar=("ROUNDS", "WARM", "SHARE"))
    parser.add_argument("--offline", type=Path, help="plan of canfl.fleet.faults.stretches")
    args = parser.parse_args(argv)
    if args.short and not args.smoke:
        parser.error("--short needs --smoke: a shortened run is never a formal one")
    train(args)


if __name__ == "__main__":
    main()
