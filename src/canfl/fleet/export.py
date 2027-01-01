"""Write the files of a fleet: one folder per car, the knowledge pack, the first models.

    python -m canfl.fleet.export --shared <exp3/shared> --calibration <calibration.npz> \\
        --pack <K/all> --pack-id K-all --out <fleet>

    fleet.json                  cars, number of windows, where the data came from, sha256 of files
    cars/<car>/                 car.json, local.npz, calibration.npz: only this car's windows
    packs/<id>.npz              windows of the knowledge pack with the Teacher's message scores
    init/seed<s>.npz            version 0 of the Student, as in the simulation
    init/round<r>.npz           with --later: the global model of a simulation after round r

A car gets its own folder and nothing else. ROAD is for academic use only: these files stay on the
lab's machines and never go into Git.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from canfl.student import data, fm_fed, fm_fl, fm_train
from canfl.student.prepare import save_npz
from canfl.types import sha256, to_npz

WINDOW_KEYS = ("window_uid", *data.WINDOW_FIELDS)


def hashes(folder, *names):
    return {name: sha256((folder / name).read_bytes()) for name in names}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def export(args):
    args.out.mkdir(parents=True)  # never over an old fleet
    context = data.RoadWindows.load()
    shared = json.loads((args.shared / "manifest.json").read_text(encoding="utf-8"))
    if context.hash != shared["window_table_hash"]:
        raise ValueError("The windows of this machine are not those of the shared files.")
    vocab, size = np.asarray(shared["id_vocab"]), fm_train.SIZES["M"]
    local = data.read_npz(args.shared / "local.npz", WINDOW_KEYS)
    if data.uid_digest(local["window_uid"]) != shared["local_uid_sha256"]:
        raise ValueError("Local window order differs from the registered manifest.")
    cal = data.read_npz(args.calibration, (*WINDOW_KEYS, "label", "recording_group"))
    if cal["label"].any():
        raise ValueError("Calibration windows must be normal.")
    halves = fm_train.calibration_halves(len(cal["window_uid"]))
    cal["half"] = np.where(np.isin(np.arange(len(cal["window_uid"])), halves[0]), "A", "B")

    car_map = json.loads(args.cars.read_text(encoding="utf-8"))
    owned = fm_fl.car_indices(context, local["window_uid"], car_map)
    points = fm_fed.split_points(context, local["window_uid"], car_map)
    cal_car = fm_fed.car_of(context, cal["window_uid"], car_map, points)
    if sum(len(v) for v in owned.values()) != len(local["window_uid"]) or (cal_car == "").any():
        raise ValueError("Some windows belong to no car.")
    sizes = {}
    for index, (car, rows) in enumerate(owned.items()):
        folder = args.out / "cars" / car
        folder.mkdir(parents=True)
        mine = {k: v[rows] for k, v in local.items()}
        save_npz(folder / "local.npz", **mine)
        keys = (*WINDOW_KEYS, "half")
        save_npz(folder / "calibration.npz", **{k: cal[k][cal_car == car] for k in keys})
        sizes[car] = {
            "index": index,
            "local": len(rows),
            "calibration": int((cal_car == car).sum()),
        }
        info = {
            "car": car,
            "index": index,
            "id_vocab": vocab.tolist(),
            "size": list(size),
            "files": hashes(folder, "local.npz", "calibration.npz"),
        }
        write_json(folder / "car.json", info)

    pack = data.read_npz(args.pack / "windows.npz", WINDOW_KEYS)
    scores = data.read_npz(args.pack / "fm_msg_nll.npz", ("window_uid", "msg_nll"))
    np.testing.assert_array_equal(scores["window_uid"], pack["window_uid"])
    manifest = json.loads((args.pack / "manifest.json").read_text(encoding="utf-8"))
    if data.uid_digest(pack["window_uid"]) != manifest["window_uid_sha256"]:
        raise ValueError("Pack windows differ from their manifest.")
    if manifest["window_table_hash"] != context.hash:
        raise ValueError("The pack was made from other windows.")
    if np.intersect1d(pack["window_uid"], local["window_uid"]).size:
        raise ValueError("The pack would give windows of one car to all the others.")
    content = to_npz(pack | {"msg_nll": scores["msg_nll"]}, {"pack_id": args.pack_id})
    (args.out / "packs").mkdir()
    (args.out / f"packs/{args.pack_id}.npz").write_bytes(content)

    (args.out / "init").mkdir()
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = fm_train.FMStudent(len(vocab), width=size[0], layers=size[1], dense=True)
        weights = {k: v.numpy() for k, v in model.state_dict().items()}
        (args.out / f"init/seed{seed}.npz").write_bytes(to_npz(weights, {"seed": seed}))
    names = [f"packs/{args.pack_id}.npz", *(f"init/seed{seed}.npz" for seed in args.seeds)]
    if args.later:
        weights, done = torch.load(args.later, weights_only=True), int(args.later.stem)
        weights = {k: v.numpy() for k, v in weights.items()}
        names.append(f"init/round{done}.npz")
        (args.out / names[-1]).write_bytes(to_npz(weights, {"version": done}))
    fleet = {
        "cars": sizes,
        "car_map": car_map,
        "window_table_hash": shared["window_table_hash"],
        "local_uid_sha256": shared["local_uid_sha256"],
        "pack": {"id": args.pack_id, "windows": len(pack["window_uid"])},
        "pack_uid_sha256": manifest["window_uid_sha256"],
        "seeds": args.seeds,
        "files": hashes(args.out, *names),
    }
    write_json(args.out / "fleet.json", fleet)
    print(json.dumps(sizes), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cars", type=Path, default=Path("scripts/student_fm_cars.json"))
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--pack-id", default="K-all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--later", type=Path, help="rounds/50.pt of a simulation: to go on from")
    parser.add_argument("--out", type=Path, required=True)
    export(parser.parse_args(argv))


if __name__ == "__main__":
    main()
