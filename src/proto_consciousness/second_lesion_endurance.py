"""Extend the archived second-lesion trials without changing their resource budgets."""

from __future__ import annotations

import argparse
from gzip import open as gzip_open
import json
from pathlib import Path
from statistics import mean

from .second_lesion_study import DEMAND, DETOURS, SUSTAINED, WINDOW, outcome, paired_gain, run_trial

HORIZONS = (WINDOW, 80, 160)
FALLBACK = "bridge_then_detour"
TARGET = 0.90 * DEMAND
EMPTY = 1e-9


def score(rows: list[dict]) -> dict:
    result = outcome(rows)
    result["ticks_at_target"] = sum(row["service"] >= TARGET for row in rows)
    return result


def describe_trial(trial: dict) -> dict:
    second = trial["second_tick"]
    rows = trial["ticks"][second:]
    stocks = trial["stocks"][second:]
    commissioned = []
    retired = []
    was_built = trial["ticks"][second - 1]["bridge_built"]
    for tick, row in enumerate(rows, start=1):
        is_built = row["bridge_built"]
        if is_built != was_built:
            (commissioned if is_built else retired).append(tick)
        was_built = is_built

    detour_service = [sum(row["service_by_route"].get(route, 0.0) for route in DETOURS) for row in rows]
    rerouted = next((tick for tick in range(retired[0], len(rows) - SUSTAINED + 2)
                     if min(detour_service[tick - 1:tick - 1 + SUSTAINED]) >= TARGET), None) if retired else None
    windows = {str(end): score(rows[:end]) for end in HORIZONS}
    periods = {f"{start + 1}-{end}": score(rows[start:end])
               for start, end in zip((0, *HORIZONS[:-1]), HORIZONS, strict=True)}
    depleted = {key: next((tick for tick, state in enumerate(stocks, start=1) if state[key] <= EMPTY), None)
                for key in ("supply", "optional", "convertible")}
    supply_empty = depleted["supply"]
    last_service_tick = max((tick for tick, row in enumerate(rows, start=1) if row["service"] > EMPTY), default=0)
    return {"seed": trial["seed"], "width": trial["width"], "world": trial["world"], "policy": trial["policy"],
            "windows": windows, "periods": periods, "bridge_commissioned": commissioned,
            "bridge_retired": retired, "depleted": depleted, "sustained_detour_after_retirement": rerouted,
            "bridge_commissioned_after_depot_empty": [tick for tick in commissioned
                                                       if supply_empty is not None and tick > supply_empty],
            "last_service_tick": last_service_tick,
            "stock_at_retirement": stocks[retired[0] - 1] if retired else None, "final_stock": stocks[-1],
            "energy_error": trial["energy_error"]}


def replay(reference: dict) -> dict:
    if reference["study"] != "second_lesion" or reference["window"] != WINDOW or not reference["oracle_gate"]["passed"]:
        raise ValueError("expected a completed 40-tick second-lesion reference archive")
    cases = []
    examples = []
    for baseline in reference["cases"]:
        policy = baseline["policy"]
        action = reference["oracle_choices"][baseline["world"]] if policy == "oracle" else policy
        actions = (action, FALLBACK) if policy == "bridge" else (action,)
        for action in actions:
            trial = run_trial(baseline["seed"], baseline["width"], baseline["world"], action,
                              prior=reference["calibrated_wait"], window=HORIZONS[-1], trace_stocks=True)
            end = trial["second_tick"] + WINDOW
            if trial["ticks"][:end] != baseline["ticks"] or trial["second_tick"] != baseline["second_tick"]:
                raise ValueError(f"40-tick replay mismatch for {baseline['seed']}, {baseline['width']}, "
                                 f"{baseline['world']}, {action}")
            trial["policy"] = FALLBACK if action == FALLBACK else policy
            cases.append(describe_trial(trial))
            # Publish representative traces for both short-corridor lengths in every cell of the design.
            if trial["seed"] in (reference["start_seed"], reference["start_seed"] + 1):
                examples.append(trial)

    groups = {}
    for case in cases:
        groups.setdefault(case["policy"], []).append(case)
    summary = {policy: summarize(group) for policy, group in groups.items()}
    by_world = {world: {policy: summarize([case for case in group if case["world"] == world])
                        for policy, group in groups.items()} for world in reference["oracle_choices"]}
    comparisons = {}
    baseline = reference["strongest_fixed"]
    for horizon in map(str, HORIZONS):
        matching = [{"seed": row["seed"], "width": row["width"], "world": row["world"], "policy": row["policy"],
                     "second": row["windows"][horizon]} for row in cases]
        comparisons[horizon] = {policy: paired_gain(matching, policy, baseline) for policy in groups
                                if policy != baseline}
        comparisons[horizon]["adaptive_vs_fallback"] = paired_gain(matching, "adaptive", FALLBACK)
    return {"study": "second_lesion_endurance", "horizons": HORIZONS, "start_seed": reference["start_seed"],
            "seeds": reference["seeds"], "widths": reference["widths"], "verified_reference_trials": len(reference["cases"]),
            "fixed_baseline": baseline, "calibrated_wait": reference["calibrated_wait"],
            "max_energy_error": max(row["energy_error"] for row in cases), "summary": summary, "by_world": by_world,
            "paired_net_comparisons": comparisons, "cases": cases, "example_traces": examples}


def summarize(cases: list[dict]) -> dict:
    window_scores = {}
    period_scores = {}
    for key, destination in (("windows", window_scores), ("periods", period_scores)):
        for period in cases[0][key]:
            rows = [row[key][period] for row in cases]
            destination[period] = {"mean_service": mean(row["service"] for row in rows),
                                   "mean_net": mean(row["net"] for row in rows),
                                   "mean_ticks_at_target": mean(row["ticks_at_target"] for row in rows)}
    retirement = [row["bridge_retired"][0] for row in cases if row["bridge_retired"]]
    rerouted = [row["sustained_detour_after_retirement"] for row in cases
                if row["sustained_detour_after_retirement"] is not None]
    fuel_empty = [row["depleted"]["supply"] for row in cases if row["depleted"]["supply"] is not None]
    return {"trials": len(cases), "windows": window_scores, "periods": period_scores,
            "bridge_retired": len(retirement), "mean_retirement_tick": mean(retirement) if retirement else None,
            "rerouted_after_retirement": len(rerouted), "mean_reroute_tick": mean(rerouted) if rerouted else None,
            "depot_empty": len(fuel_empty), "mean_depot_empty_tick": mean(fuel_empty) if fuel_empty else None,
            "latest_service_tick": max(row["last_service_tick"] for row in cases),
            "bridge_commissioned_after_depot_empty": sum(len(row["bridge_commissioned_after_depot_empty"])
                                                         for row in cases)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="compressed 40-tick second-lesion results")
    args = parser.parse_args()
    with gzip_open(args.reference, "rt", encoding="utf-8") as stream:
        reference = json.load(stream)
    print(json.dumps(replay(reference), allow_nan=False))


if __name__ == "__main__":
    main()
