"""2.3-11 check: event-level alarms on whole recordings, in time order.

Window false-positive rates do not say how often a driver would be warned. Here whole
recordings are scored window by window in time order with each run's selected checkpoint and
its own global q99 (calibration half B), and three alarm rules are applied: one window over
the threshold, two consecutive windows, three consecutive windows.

- Normal streams: the 17,112 unused normal windows of the four held-out recordings, scored
  with the recording-holdout runs (models that never saw these recordings). Reported as alarm
  events per hour.
- Attack streams: every window of the development attack recordings, scored with the main
  comparison runs (attack types seen in the pack) and with the leave-one-family runs on their
  own held-out family (unseen). Reported as detected or not, seconds from the first attack
  window to the first alarm inside the attack, and false alarms before the attack.

    python scripts/student_fm_events.py --study <study> --plan <exp4 window-plan.json>
        --calibration <calibration.npz> --out report-events.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from canfl.student import data, fm_holdout, fm_train
from canfl.student.model import Windows
from canfl.teacher import road

RULES = (1, 2, 3)
NAME_TO_LABEL = {v: k for k, v in road.ATTACKS.items()}


def family_of(label):
    return road.ATTACKS[int(label)].removeprefix("masq_")


class Scorer:
    def __init__(self, context, vocab, device):
        self.context, self.vocab, self.device = context, vocab, device

    def windows(self, uids):
        return data.encode(self.context.raw(np.asarray(uids)), self.vocab)

    def times(self, uids):
        rows = self.context.table[np.asarray(uids)]
        start = np.array(
            [float(self.context.segments[int(r["seg"])].frames.ts[int(r["start"])]) for r in rows]
        )
        end = np.array(
            [
                float(
                    self.context.segments[int(r["seg"])].frames.ts[
                        int(r["start"]) + data.WINDOW - 1
                    ]
                )
                for r in rows
            ]
        )
        return start, end

    def ordered(self, uids):
        rows = self.context.table[np.asarray(uids)]
        order = np.lexsort((rows["start"], rows["seg"]))
        return np.asarray(uids)[order]

    def contiguous(self, uids):
        """True where a window directly follows the previous one in the same segment."""
        rows = self.context.table[np.asarray(uids)]
        same = rows["seg"][1:] == rows["seg"][:-1]
        step = rows["start"][1:] - rows["start"][:-1]
        return np.concatenate([[False], same & (step == data.WINDOW)])


def fire(over, linked, k):
    """Rule k: alarm at a window when it and the k-1 windows right before it are all over."""
    run, out = 0, np.zeros(len(over), bool)
    for i, o in enumerate(over):
        run = (run + 1 if linked[i] else 1) if o else 0
        out[i] = run >= k
    return out


def events(alarm, linked):
    """Number of separate alarm runs (a new event starts where an alarm follows a non-alarm)."""
    prev = np.concatenate([[False], alarm[:-1] & linked[1:]])
    return int(np.sum(alarm & ~prev))


def model_scores(run_dir, scorer, cal, half_a, half_b):
    model, _, head = fm_holdout.load_model(run_dir, scorer.vocab, scorer.device)
    a = fm_train.score_windows(model, Windows(*(t[half_a] for t in cal)), scorer.device, head)
    b = fm_train.score_windows(model, Windows(*(t[half_b] for t in cal)), scorer.device, head)
    q = float(np.quantile(fm_train.fuse(a, b), 0.99))
    return model, head, a, q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    context = data.RoadWindows.load()
    shared = json.loads(
        (args.study.parent / "road-student-followup-20261129/exp3/shared/manifest.json").read_text()
    )
    vocab = np.asarray(shared["id_vocab"])
    scorer = Scorer(context, vocab, device)
    out = {"rules": list(RULES), "normal": {}, "attack_seen": {}, "attack_unseen": {}}

    # Development attack recordings: every window, in time order.
    dev_attack = context.dev[context.table["label"][context.dev] > 0]
    recs = sorted(set(context.recordings[dev_attack].tolist()))
    streams = {}
    for rec in recs:
        uids = scorer.ordered(np.flatnonzero(context.recordings == rec))
        labels = context.table["label"][uids]
        start, end = scorer.times(uids)
        streams[rec] = (uids, labels, start, end, scorer.contiguous(uids), scorer.windows(uids))

    def attack_stream(model, head, ref, q, rec):
        uids, labels, start, end, linked, win = streams[rec]
        fused = fm_train.fuse(ref, fm_train.score_windows(model, win, device, head))
        over = fused > q
        attack = labels > 0
        first = int(np.argmax(attack))
        res = {
            "windows": int(len(uids)),
            "attack_windows": int(attack.sum()),
            "family": family_of(labels[attack][0]),
            "recording": rec,
        }
        for k in RULES:
            alarm = fire(over, linked, k)
            hit = np.flatnonzero(alarm & attack)
            res[f"rule{k}"] = {
                "detected": bool(len(hit)),
                "delay_s": float(end[hit[0]] - start[first]) if len(hit) else None,
                "flagged_attack_share": float(alarm[attack].mean()),
                "alarms_before_attack": events(alarm[:first], linked[:first]),
            }
        return res

    # Seen attacks: main comparison runs (large model, main method and fill only).
    cal_main = fm_train.load_windows(args.calibration, vocab, ("label", "recording_group"))[0]
    ha, hb = fm_train.calibration_halves(len(cal_main.ids))
    for arm in ("main-M", "S1-M"):
        for s in (0, 1, 2):
            run = args.study / "C1b" / f"{arm}-s{s}"
            model, head, ref, q = model_scores(run, scorer, cal_main, ha, hb)
            out["attack_seen"][f"{arm}-s{s}"] = {
                rec: attack_stream(model, head, ref, q, rec) for rec in recs
            }
            print(f"seen {arm} s{s} done", flush=True)
    # Unseen attacks: each leave-one-family run on its own held-out family's recordings.
    for family in (
        "correlated_signal",
        "max_speedometer",
        "reverse_light_off",
        "reverse_light_on",
        "fuzzing",
        "accelerator",
    ):
        fam_recs = [r for r in recs if family_of(streams[r][1][streams[r][1] > 0][0]) == family]
        for s in (0, 1, 2):
            run = args.study / "C2-loo" / f"{family}-main-M-s{s}"
            model, head, ref, q = model_scores(run, scorer, cal_main, ha, hb)
            out["attack_unseen"][f"{family}-main-M-s{s}"] = {
                rec: attack_stream(model, head, ref, q, rec) for rec in fam_recs
            }
        print(f"unseen {family} done", flush=True)

    # Normal streams: held-out recordings with the recording-holdout runs.
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    hold = args.study / "shared-holdout"
    cal_hold = fm_train.load_windows(hold / "calibration.npz", vocab, ("label", "recording_group"))[
        0
    ]
    hha, hhb = fm_train.calibration_halves(len(cal_hold.ids))
    normal_streams = {}
    for rec, v in plan["recordings"].items():
        uids = scorer.ordered(np.asarray(v["evaluation_uids"]))
        start, end = scorer.times(uids)
        normal_streams[rec] = (uids, start, end, scorer.contiguous(uids), scorer.windows(uids))
    for arm in ("main-M", "S1-M"):
        for s in (0, 1, 2):
            run = args.study / "C2-rec" / f"holdout-{arm}-s{s}"
            model, head, ref, q = model_scores(run, scorer, cal_hold, hha, hhb)
            per = {}
            for rec, (uids, start, end, linked, win) in normal_streams.items():
                fused = fm_train.fuse(ref, fm_train.score_windows(model, win, device, head))
                over = fused > q
                hours = float(np.sum(end - start)) / 3600
                per[rec] = {
                    "windows": int(len(uids)),
                    "hours": hours,
                    "window_fpr": float(over.mean()),
                    "contiguous_share": float(linked.mean()),
                }
                for k in RULES:
                    alarm = fire(over, linked, k)
                    per[rec][f"rule{k}_events"] = events(alarm, linked)
                    per[rec][f"rule{k}_per_hour"] = events(alarm, linked) / hours
            out["normal"][f"{arm}-s{s}"] = per
            print(f"normal {arm} s{s} done", flush=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("events finished", flush=True)


if __name__ == "__main__":
    main()
