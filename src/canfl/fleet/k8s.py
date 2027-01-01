"""One experiment on Kubernetes: a server and one Pod per car (module 5.2).

    python -m canfl.fleet.k8s --config run.yaml --image can-fl:<commit> --fleet <exported fleet> \\
        --out <new folder>

Run it where both folders have the same path as in the cluster's node. It makes the folders and
writes ``<out>/k8s.yaml``; ``scripts/k8s_run.py`` starts that and watches it. ``run.yaml`` is the
file of ``canfl.fl`` (docs/interfaces.md, section 6) without ``fleet``.

- A car's Pod mounts the car's own folder and nothing else. The server's Pod mounts the knowledge
  packs and the first models, and no window of a car.
- Every program is a Job that is never restarted: a program that fails stays visible, and a car
  that starts again in the middle would draw its windows in another order than the simulation.
- ``--cpu`` is the request and the limit of a car; every program uses one thread.
"""

import argparse
import json
import re
from pathlib import Path

import yaml

PORT = 8000
SERVER_FILES = ("fleet.json", "init", "packs")  # what the server reads of the fleet


def dns_name(text: str) -> str:
    """A name that Kubernetes accepts: car1_road_A -> car1-road-a"""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def check_names(run, cars):
    """Before anything is written: every object gets a name of its own that Kubernetes takes."""
    names = [f"{run}-{x}" for x in ("server", "config", *map(dns_name, cars))]
    if len(set(names)) != len(names) or "run" in cars:
        raise ValueError("Two objects would have the same name in Kubernetes.")
    wrong = [n for n in names if not re.fullmatch(r"[a-z]([-a-z0-9]{0,61}[a-z0-9])?", n)]
    wrong += [car for car in cars if not re.fullmatch(r"[a-zA-Z0-9][-._a-zA-Z0-9]{0,62}", car)]
    if wrong:
        raise ValueError(f"Kubernetes does not accept these names: {wrong}")


def mount(volume, path, sub, read_only=True):
    return {"name": volume, "mountPath": path, "subPath": sub, "readOnly": read_only}


def job(run, name, image, command, mounts, volumes, cpu, memory, user):
    labels = {"app": "can-fl", "run": run, "program": name}
    size = {"cpu": cpu, "memory": memory}
    container = {
        "name": name,
        "image": image,
        "imagePullPolicy": "IfNotPresent",
        "command": command,
        "resources": {"requests": size, "limits": size},
        "volumeMounts": mounts,
    }
    pod = {
        "restartPolicy": "Never",
        "automountServiceAccountToken": False,
        "securityContext": {"runAsUser": user[0], "runAsGroup": user[1]},
        "containers": [container],
        "volumes": volumes,
    }
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": f"{run}-{name}", "labels": labels},
        "spec": {"backoffLimit": 0, "template": {"metadata": {"labels": labels}, "spec": pod}},
    }


def host_path(name, path):
    return {"name": name, "hostPath": {"path": str(path), "type": "Directory"}}


def manifests(settings, cars, *, image, fleet, out, cpu="1", memory="3Gi", user=(1000, 1000)):
    """The Kubernetes objects. ``fleet`` and ``out``: two folders of the node."""
    run, seed = settings["run"], settings.get("seed", 0)
    name = dns_name(run)
    check_names(name, cars)
    server = settings | {"cars": list(cars), "fleet": "/fleet"}
    files = {"run.yaml": yaml.safe_dump(server, sort_keys=False)}
    for car in cars:
        config = {"run": run, "car": car, "server": f"http://{name}-server:{PORT}", "seed": seed}
        config |= {"data": "/car", "log": f"/logs/{car}.jsonl", "threads": 1}
        files[f"{car}.yaml"] = yaml.safe_dump(config, sort_keys=False)
    labels = {"app": "can-fl", "run": name}
    config_map = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": f"{name}-config", "labels": labels},
        "data": files,
    }
    service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": f"{name}-server", "labels": labels},
        "spec": {
            "selector": labels | {"program": "server"},
            "ports": [{"port": PORT, "targetPort": PORT}],
        },
    }
    volumes = [host_path("fleet", fleet), host_path("out", out)]
    volumes.append({"name": "config", "configMap": {"name": f"{name}-config"}})
    command = ["python", "-m", "canfl.fl", "--config", "/config/run.yaml", "--out", "/runs/server"]
    command += ["--host", "0.0.0.0", "--port", str(PORT)]
    mounts = [mount("fleet", f"/fleet/{f}", f) for f in SERVER_FILES]
    mounts += [mount("config", "/config/run.yaml", "run.yaml")]
    mounts += [mount("out", "/runs", "runs", read_only=False)]
    jobs = [job(name, "server", image, command, mounts, volumes, "1", "1Gi", user)]
    for car in cars:
        command = ["python", "-m", "canfl.car", "--config", "/config/car.yaml"]
        mounts = [
            mount("fleet", "/car", f"cars/{car}"),
            mount("config", "/config/car.yaml", f"{car}.yaml"),
            mount("out", "/logs", f"logs/{car}", read_only=False),
        ]
        jobs.append(job(name, dns_name(car), image, command, mounts, volumes, cpu, memory, user))
    return [config_map, service, *jobs]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--fleet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", default="1")
    parser.add_argument("--memory", default="3Gi")
    args = parser.parse_args(argv)
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cars = settings.pop("cars", None)
    cars = cars or list(json.loads((args.fleet / "fleet.json").read_text(encoding="utf-8"))["cars"])
    check_names(dns_name(settings["run"]), cars)
    args.out.mkdir(parents=True)  # a new folder for every run
    for name in ("runs", *(f"logs/{car}" for car in cars)):
        (args.out / name).mkdir(parents=True)
    owner = args.out.stat()
    objects = manifests(
        settings,
        cars,
        image=args.image,
        fleet=args.fleet.resolve(),
        out=args.out.resolve(),
        cpu=args.cpu,
        memory=args.memory,
        user=(owner.st_uid, owner.st_gid),
    )
    path = args.out / "k8s.yaml"
    path.write_text(yaml.safe_dump_all(objects, sort_keys=False, allow_unicode=True), "utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
