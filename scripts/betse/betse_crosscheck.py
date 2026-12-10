"""BETSE cross-checks for the reduced bioelectric model.

Runs a handful of small BETSE 1.5 simulations through betse_driver.py and writes a
compact summary (docs/experiments/bioelectric-betse-crosscheck.json by default):

1. Kir2.1 tissue rest levels across Kir and Na permeabilities, with a 15 s Na pulse.
2. Bistability probes: does a depolarizing Na pulse or a hyperpolarizing K pulse
   leave the tissue in a different state afterwards?
3. Pump block: the Vmem time course when the Na/K-ATPase is blocked for 240 s.
4. A depolarized patch, coupled or insular: how far its voltage reaches.

Usage (inside the BETSE venv, after creating $BETSE_RUNS/base with `betse config`):
    python -I scripts/betse/betse_crosscheck.py [OUT_JSON]

Each simulation takes about 1.5 minutes on one core.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = Path(os.environ.get("BETSE_RUNS", "betse_runs")).resolve()
BASE = json.loads((HERE / "base_overrides.json").read_text())


def setv(overrides, key, value):
    out = [o for o in overrides if o[0] != key]
    out.append([key, value])
    return out


def profile(name, na, targets, dmk=0.5e-18, insular=False):
    return {"name": name, "insular": insular,
            "diffusion constants": {"Dm_Na": na, "Dm_K": dmk, "Dm_Cl": 1.0e-18, "Dm_Ca": 1.0e-18,
                                    "Dm_M": 1.0e-18, "Dm_P": 0.0},
            "cell targets": targets}


ALL = {"type": "all", "color": "ff0000", "image": "geo/circle/spot_3.png", "indices": [0], "percent": 50}
SPOT = {"type": "image", "color": "ff0000", "image": "geo/circle/spot_3.png", "indices": [0], "percent": 50}


def tissue(kir, na, extra_profiles=()):
    o = setv(BASE, "general network.channels", [{"name": "Kir", "channel class": "K", "channel type": "Kir2p1",
                                                  "max Dm": kir, "apply to": "all", "init active": True}])
    o = setv(o, "tissue profile definition.tissue.profiles", [profile("All", na, ALL), *extra_profiles])
    return setv(o, "tissue profile definition.tissue.default.diffusion constants.Dm_Na", na)


def run(name, overrides, phases="seed,init,sim"):
    RUNS.mkdir(parents=True, exist_ok=True)
    spec = RUNS / f"{name}.overrides.json"
    spec.write_text(json.dumps(overrides))
    env = dict(os.environ, MPLBACKEND="Agg", BETSE_RUNS=str(RUNS))
    proc = subprocess.run([sys.executable, "-I", str(HERE / "betse_driver.py"), name, "@" + str(spec), phases],
                          capture_output=True, text=True, env=env)
    try:
        return json.loads((RUNS / name / "result.json").read_text())
    except (OSError, ValueError):
        return {"error": proc.stderr[-800:]}


def mean_series(res):
    return [(t, sum(f) / len(f)) for t, f in zip(res["time"], res["vm_ave_time_mV"])]


def at(series, t):
    return min(series, key=lambda z: abs(z[0] - t))[1]


def pulse_probe(name, overrides):
    res = run(name, overrides)
    if "error" in res:
        return res
    s = mean_series(res)
    return {"pre_mV": at(s, 9), "during_mV": at(s, 20), "post_mV": at(s, 55)}


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "docs/experiments/bioelectric-betse-crosscheck.json"
    summary = {"betse_version": "1.5.1", "kir_scan": {}, "depolarizing_pulse": {}, "hyperpolarizing_pulse": {}}

    # 1-2. Rest levels and depolarizing Na pulse (x20 for 10-25 s, in the base overrides).
    for kir, na in itertools.product([1e-17, 2e-17, 5e-17, 1e-16], [1e-18, 3e-18, 1e-17]):
        summary["kir_scan"][f"kir={kir:.0e} na={na:.0e}"] = pulse_probe(f"kir_{kir:.0e}_na_{na:.0e}", tissue(kir, na))
    for kir, na in itertools.product([5e-17, 1e-16], [1.5e-18, 2e-18, 2.5e-18]):
        summary["depolarizing_pulse"][f"kir={kir:.0e} na={na:.1e}"] = pulse_probe(
            f"bist_{kir:.0e}_{na:.1e}", tissue(kir, na))

    # 2b. Hyperpolarizing K pulse (x20 for 10-25 s) from depolarized rest levels.
    for kir, na in [(5e-17, 2.5e-18), (1e-16, 2.5e-18)]:
        o = setv(tissue(kir, na), "change Na mem.event happens", False)
        for key, value in [("event happens", True), ("change start", 10.0), ("change finish", 25.0),
                           ("change rate", 1.0), ("multiplier", 20.0), ("apply to", ["All"])]:
            o = setv(o, f"change K mem.{key}", value)
        summary["hyperpolarizing_pulse"][f"kir={kir:.0e} na={na:.1e}"] = pulse_probe(f"hyp_{kir:.0e}_{na:.1e}", o)

    # 3. Pump block 10-250 s in a polarized Kir tissue.
    o = setv(tissue(5e-17, 1e-18), "change Na mem.event happens", False)
    for key, value in [("event happens", True), ("change start", 10.0), ("change finish", 250.0), ("change rate", 1.0)]:
        o = setv(o, f"block NaKATP pump.{key}", value)
    o = setv(setv(o, "sim time settings.total time", 300.0), "sim time settings.sampling rate", 5.0)
    res = run("pumpblock", o)
    summary["pump_block"] = {"series_mV": mean_series(res)} if "error" not in res else res

    # 4. Depolarized patch (Na permeability x20), coupled versus insular.
    summary["patch"] = {}
    for insular in (False, True):
        spot = profile("Spot", 2.0e-17, SPOT, insular=insular)
        o = setv(tissue(5e-17, 1e-18, [spot]), "change Na mem.event happens", False)
        o = setv(o, "world options.world size", 150e-6)
        key = "insular" if insular else "coupled"
        res = run(f"patch_{key}", o, "seed,init")
        summary["patch"][key] = radial_profile(res) if "error" not in res else res

    out_path.write_text(json.dumps(summary, indent=1))
    print(f"wrote {out_path}")


def radial_profile(res):
    vm, centres = res["vm_final_mV"], res["centres"]
    hot = [i for i, v in enumerate(vm) if v > 0.0]
    cx = sum(centres[i][0] for i in hot) / len(hot)
    cy = sum(centres[i][1] for i in hot) / len(hot)
    rings = {}
    for lo, hi in [(10, 15), (15, 20), (20, 30), (30, 45), (45, 80)]:
        vals = [v for i, v in enumerate(vm) if i not in hot and
                lo <= ((centres[i][0] - cx) ** 2 + (centres[i][1] - cy) ** 2) ** 0.5 * 1e6 < hi]
        if vals:
            rings[f"{lo}-{hi} um"] = {"cells": len(vals), "mean_mV": sum(vals) / len(vals)}
    return {"cells": len(vm), "patch_cells": len(hot), "patch_mean_mV": sum(vm[i] for i in hot) / len(hot),
            "rings": rings}


if __name__ == "__main__":
    main()
