"""Fit the free bioenergetic parameters to published targets.

Needs SciPy (not a runtime dependency). Prints the fitted values and the
residuals; paste the values into Params in bioenergetics.py.
"""

from __future__ import annotations

import json
import sys

import numpy as np
from scipy.optimize import least_squares

from proto_consciousness import bioenergetics as be

# ve trades against psi_stall and vs against k_glucose, so one of each pair is pinned.
# k_glucose is small so a fuel shortage is a delivery limit that extra mitochondria cannot offset;
# glucose_normal is set ~2.5x resting use (brain extracts a minority of delivered glucose).
# ve = 100 keeps the chain reserve small enough that ~60% chain loss cuts maximal respiration
# (complex-inhibition thresholds are ~60-70%, Rossignol 2003).
FIXED = {"ve": 100.0, "k_glucose": 4.0, "glucose_normal": 10.0}
NAMES = ("vs", "psi_stall", "k_etc", "leak0", "k_leak", "vsyn", "k_syn", "basal_demand")
LOWER = (20, 60, 3, 1, 8, 50, 15, 20)
UPPER = (3000, 260, 30, 400, 40, 2000, 80, 800)

TARGETS = {
    "basal_psi": (139.0, 3.0),
    "basal_leak_fraction": (0.20, 0.02),  # in situ leak share of basal mitochondrial OCR
    "max_over_basal": (2.0, 0.15),  # spare capacity ratio
    "state3_ocr": (42.3, 2.0),
    "state4_ocr": (6.9, 0.7),
    "state4_psi": (180.0, 4.0),
    "max_demand_psi": (115.0, 4.0),
}


STARTS = {"vs": 120.0, "psi_stall": 133.0, "k_etc": 20.0, "leak0": 80.0, "k_leak": 35.0, "vsyn": 200.0,
          "k_syn": 22.0, "basal_demand": 100.0}


def evaluate(p: be.Params) -> dict:
    be.ROS_REFERENCE = 1.0
    cell = be.MitoCell.make(p=p)
    basal = cell.energetics(p.glucose_normal, p.basal_demand)
    test = be.stress_test(cell)
    sat = 1e7
    s3 = be.solve_network(cell.net, sat, 1e9, p=p)
    s4 = be.solve_network(cell.net, sat, 0.0, drugs=be.Drugs(oligomycin=True), p=p)  # state 4o
    peak = cell.energetics(p.glucose_normal, 1e5)
    capacity = peak.atp_oxphos + peak.atp_substrate
    return {
        "basal_psi": basal.psi,
        "basal_leak_fraction": basal.leak_fraction,
        "oligo_over_basal": test["oligomycin"] / test["basal"],
        "max_over_basal": test["maximal"] / test["basal"],
        "state3_ocr": float(s3.ocr.sum()),
        "state4_ocr": float(s4.ocr.sum()),
        "state4_psi": float(s4.psi.mean()),
        "state3_psi": float(s3.psi.mean()),
        "max_demand_psi": peak.psi,
        "capacity_over_basal": capacity / p.basal_demand,
        "glucose_oxidized_share": basal.glucose_oxidized / p.glucose_normal,
        "basal_ocr": basal.ocr,
        "basal_glycolytic_atp": basal.atp_glycolysis,
    }


def residuals(x: np.ndarray) -> np.ndarray:
    p = be.with_params(**FIXED, **dict(zip(NAMES, x)))
    out = evaluate(p)
    return np.array([(out[k] - v) / s for k, (v, s) in TARGETS.items()])


def main() -> None:
    start = np.array([STARTS.get(n, getattr(be.PARAMS, n)) for n in NAMES], dtype=float)
    fit = least_squares(residuals, np.clip(start, LOWER, UPPER), bounds=(LOWER, UPPER), x_scale="jac",
                        diff_step=1e-3, max_nfev=4000)
    values = {n: round(float(v), 4) for n, v in zip(NAMES, fit.x)}
    values.update(FIXED)
    p = be.with_params(**values)
    json.dump({"params": values, "fit": evaluate(p), "cost": fit.cost}, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
