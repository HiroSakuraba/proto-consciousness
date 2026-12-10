"""Run small BETSE experiments through its Python API and export cell Vmem.

Usage (inside a venv with BETSE 1.5 installed):
    betse --headless config $BETSE_RUNS/base/sim_config.yaml   # once, absolute path
    python betse_driver.py RUN_NAME JSON_OVERRIDES [PHASES]

JSON_OVERRIDES is a list of [dotted.key.path, value] pairs (or @file.json)
applied to the default config. PHASES defaults to "seed,init". Results go to
$BETSE_RUNS/RUN_NAME/result.json (BETSE_RUNS defaults to ./betse_runs).
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

from ruamel.yaml import YAML

import os

RUNS = Path(os.environ.get("BETSE_RUNS", "betse_runs")).resolve()
BASE = RUNS / "base"


def set_path(conf, path, value):
    keys = path.split(".")
    node = conf
    for k in keys[:-1]:
        node = node[int(k)] if isinstance(node, list) else node[k]
    last = keys[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def main() -> None:
    name = sys.argv[1]
    raw = sys.argv[2] if len(sys.argv) > 2 else "[]"
    overrides = json.loads(Path(raw[1:]).read_text()) if raw.startswith("@") else json.loads(raw)
    phases = sys.argv[3].split(",") if len(sys.argv) > 3 else ["seed", "init"]
    run = RUNS / name
    run.mkdir(parents=True, exist_ok=True)
    for sub in ("geo", "extra_configs"):
        if not (run / sub).exists():
            shutil.copytree(BASE / sub, run / sub)
    yaml = YAML()
    conf = yaml.load((BASE / "sim_config.yaml").read_text())
    # Lean defaults: no network, no in-run animation, no exports.
    conf["general network"]["implement network"] = False
    conf["gene regulatory network settings"]["gene regulatory network simulated"] = False
    conf["results options"]["while solving"]["animations"]["show"] = False
    conf["results options"]["while solving"]["animations"]["save"] = False
    conf["results options"]["after solving"]["csvs"]["save"] = False
    for path, value in overrides:
        set_path(conf, path, value)
    cfg = run / "sim_config.yaml"
    with cfg.open("w") as fh:
        yaml.dump(conf, fh)

    from betse.science.parameters import Parameters
    from betse.science.simrunner import SimRunner

    p = Parameters.make(str(cfg))
    runner = SimRunner(p)
    out = {"name": name, "overrides": overrides, "timing": {}}
    phase = None
    for ph in phases:
        t0 = time.time()
        phase = getattr(runner, ph)()
        out["timing"][ph] = time.time() - t0
    sim, cells = phase.sim, phase.cells
    out["n_cells"] = int(len(cells.cell_i))
    out["centres"] = cells.cell_centres.tolist()
    out["time"] = [float(t) for t in sim.time]
    out["vm_ave_time_mV"] = [[float(v) * 1e3 for v in frame] for frame in sim.vm_ave_time]
    out["vm_final_mV"] = [float(v) * 1e3 for v in sim.vm_ave]
    names = getattr(sim, "ionlabel", None)
    if hasattr(sim, "cc_cells"):
        labels = {int(k): v for k, v in (names or {}).items()} if isinstance(names, dict) else {}
        out["cc_cells_final"] = {labels.get(i, str(i)): [float(x) for x in row] for i, row in enumerate(sim.cc_cells)}
    (run / "result.json").write_text(json.dumps(out))
    vm = out["vm_final_mV"]
    print(json.dumps({"name": name, "n_cells": out["n_cells"], "timing": out["timing"],
                      "vm_mean": sum(vm) / len(vm), "vm_min": min(vm), "vm_max": max(vm)}))


if __name__ == "__main__":
    main()
