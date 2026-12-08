"""Compare gift targets, forecast preparation, directional waves, and the fourth GRN state."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from statistics import mean

from .emergent_waves import MIN_FORWARD_PHASE
from .grn_memory import run_grn_memory_assay
from .light_cone import ARMS, DEFAULT_HORIZONS, DEFAULT_SEPARATIONS, ArmConfig, _evaluate_bin


def _sweep(size: int, seeds: int, config: ArmConfig) -> list[dict]:
    rows = []
    for separation in DEFAULT_SEPARATIONS:
        for horizon in DEFAULT_HORIZONS:
            runs = [_evaluate_bin(size, separation, horizon, config, seed) for seed in range(seeds)]
            rows.append({
                "separation": separation,
                "horizon": horizon,
                "mean_viability": mean(run["viability"] for run in runs),
                "mean_work_unserved": mean(run["work_unserved"] for run in runs),
                "mean_valence_preparations": mean(run["valence_preparations"] for run in runs),
                "mean_wave_hops": mean(run["wave_hops"] for run in runs),
                "mean_wave_preparations": mean(run["wave_preparations"] for run in runs),
                "warning_opened_rate": mean(run["warning_arrival_tick"] is not None for run in runs),
                "max_energy_error": max(run["energy_error"] for run in runs),
                "runs": runs,
            })
    return rows


def run_comparison(size: int = 512, seeds: int = 4) -> dict:
    if size not in (512, 1024) or seeds < 1:
        raise ValueError("Use 512 or 1024 cells and at least one seed")
    valence = ARMS["stress_sharing"]
    wave = ARMS["emergent_waves"]
    legacy = replace(valence, forecast_preparation=False, guard_gift_transfers=False)
    return {
        "size": size, "seeds": seeds, "min_forward_phase": MIN_FORWARD_PHASE,
        "valence": {
            "original": _sweep(size, seeds, legacy),
            "base_gift_targets": _sweep(size, seeds, replace(legacy, raise_gift_targets=False)),
            "forecast_only": _sweep(size, seeds, replace(legacy, forecast_preparation=True)),
            "gift_guard_only": _sweep(size, seeds, replace(legacy, guard_gift_transfers=True)),
            "gift_guard_and_forecast": _sweep(size, seeds, valence),
        },
        "waves": {
            label: {
                gate: _sweep(size, seeds, replace(wave, anesthesia_strength=drive, min_forward_phase=minimum))
                for gate, minimum in (("crest", None), ("forward", 0.0), ("minimum_forward", MIN_FORWARD_PHASE))
            }
            for label, drive in (("ordinary", 0.0), ("slow_drive", 0.85))
        },
        "grn": {
            "original": run_grn_memory_assay(size, seeds),
            "reinforcement_trace": run_grn_memory_assay(size, seeds, reinforcement_trace=True),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(512, 1024), default=512)
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run_comparison(args.size, args.seeds), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
