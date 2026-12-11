"""Test the value of keeping an installed repair across an idle interval."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import product
import json
from random import Random
from statistics import mean

from .paired_repair_study import (
    CAUSES, CUT_TICKS, HELD_LAYOUTS, ROUTES, SEED_LAYOUTS, WINDOW, Body, Calibrated,
    evaluate_phase, fit, make_body,
)
from .split_evidence_study import cluster_interval

GAPS = (3, 8, 16, 32, 64)
GRACE = 12
REPAIR_CAPITAL = 1.25
STARTUP = 1
POLICIES = ("retire", "grace", "retain", "retain_blind")
LOCATIONS = ("return", "move")


def repaired_body(seed: int, model: Calibrated, *, held: bool) -> tuple[Body, int]:
    """Create a successful first repair, then fork its actual body state."""
    body = make_body(seed, held=held)
    # Prefund both repair wallets equally from the same shared substrate.
    # The original small wallet could prevent rebuilding regardless of utility.
    caps = list(body.cap)
    for zone in body.zones:
        wallet = zone.repair_reserve
        caps[wallet] = REPAIR_CAPITAL
    body.cap = tuple(caps)
    for zone in body.zones:
        wallet = zone.repair_reserve
        body.fund(wallet, REPAIR_CAPITAL - body.reserves[wallet])
    layouts = HELD_LAYOUTS if held else SEED_LAYOUTS
    original_zone = (seed // len(layouts)) % 2
    body.advance_to(CUT_TICKS[0])
    prefix = evaluate_phase(body, model, original_zone, "shortage", "fixed",
                            STARTUP, route_override="bridge")
    if original_zone not in body.bridges or prefix["recovery_tick"] is None:
        raise RuntimeError("first repair did not establish a working bridge")
    body.restore_primary()
    return body, original_zone


@dataclass(frozen=True)
class IdleLedger:
    service: float
    forward: float
    upkeep: float

    @property
    def utility(self) -> float:
        return self.service - self.forward - self.upkeep


def hold_gap(body: Body, original: int, gap: int, policy: str) -> IdleLedger:
    """Apply a local retirement clock without observing the future lesion."""
    start = body.tick
    before = dict(body.debits)
    if policy == "retire":
        body.retire_bridge(original)
    if policy == "grace" and gap >= GRACE:
        body.advance_to(start + GRACE)
        body.retire_bridge(original)
    body.advance_to(start + gap)
    return IdleLedger(*(body.debits[key] - before.get(key, 0.0) for key in ("service", "forward", "upkeep")))


def fit_payoffs(development: int) -> Calibrated:
    """Estimate warm and cold repair payoffs on separate development seeds."""
    base = fit(development)
    payoffs = {False: defaultdict(list), True: defaultdict(list)}
    for seed in range(development):
        parent, original = repaired_body(seed, base, held=False)
        for gap, location, keep in product(GAPS, LOCATIONS, ("retire", "retain")):
            body = deepcopy(parent)
            hold_gap(body, original, gap, keep)
            zone = original if location == "return" else 1 - original
            warm = zone in body.bridges
            hops = len(body.zones[zone].detour) - 1
            for cause, route in product(CAUSES, ROUTES):
                result = evaluate_phase(deepcopy(body), base, zone, cause, "fixed",
                                        STARTUP, route_override=route)
                if result["delivered_by_route"][route] <= 0:
                    raise RuntimeError("development repair failed to carry fuel")
                payoffs[warm][hops, STARTUP, cause, route].append(result["utility"])
    cold = {key: mean(values) for key, values in payoffs[False].items()}
    warm = {key: mean(values) for key, values in payoffs[True].items()}
    if set(cold) != set(warm):
        raise RuntimeError("warm and cold calibration require matching route support")
    return Calibrated(cold, base.probability_low, warm)


def run_case(parent: Body, original: int, model: Calibrated, gap: int, location: str,
             cause: str, policy: str) -> dict:
    body = deepcopy(parent)
    idle = hold_gap(body, original, gap, policy)
    zone = original if location == "return" else 1 - original
    local_bridge = zone in body.bridges
    forecast = replace(model, warm_values=None) if policy == "retain_blind" else model
    result = evaluate_phase(body, forecast, zone, cause, "active", STARTUP)
    reused = local_bridge and result["route"] == "bridge" and result["delivered_by_route"]["bridge"] > 0
    return {
        "seed": parent.seed, "hop_count": len(body.zones[zone].detour) - 1, "policy": policy,
        "gap": gap, "location": location, "cause": cause, "original_zone": original,
        "zone": zone, "bridge_available": local_bridge, "reused_bridge": reused,
        "gap_upkeep": idle.upkeep, "gap_service": idle.service, "gap_forward": idle.forward,
        "second": result, "net_utility": result["utility"] + idle.utility,
    }


def summaries(rows: list[dict]) -> dict:
    cases = defaultdict(list)
    for row in rows:
        cases[row["gap"], row["location"], row["policy"]].append(row)
    return {
        str(gap): {
            location: {
                policy: {
                    "mean_net": mean(row["net_utility"] for row in cases[gap, location, policy]),
                    "mean_gap_upkeep": mean(row["gap_upkeep"] for row in cases[gap, location, policy]),
                    "mean_second_service": mean(row["second"]["service"] for row in cases[gap, location, policy]),
                    "mean_second_build": mean(row["second"]["costs"]["build"] for row in cases[gap, location, policy]),
                    "mean_ticks_to_recovery_capped": mean(
                        row["second"]["recovery_tick"] or WINDOW + 1 for row in cases[gap, location, policy]
                    ),
                    "timely_reads": sum(row["second"]["timely_read"] for row in cases[gap, location, policy]),
                    "reused": sum(row["reused_bridge"] for row in cases[gap, location, policy]),
                    "recoveries": sum(row["second"]["recovery_tick"] is not None
                                      for row in cases[gap, location, policy]),
                    "trials": len(cases[gap, location, policy]),
                } for policy in POLICIES
            } for location in LOCATIONS
        } for gap in GAPS
    }


def return_break_even(gains: list[float], losses: list[float]) -> dict | None:
    gain, loss = mean(gains), mean(losses)
    if not gain > 0 > loss:
        return None
    rng = Random(16729)
    samples = []
    for _ in range(2000):
        selected = rng.choices(range(len(gains)), k=len(gains))
        returned = mean(gains[i] for i in selected)
        moved = mean(losses[i] for i in selected)
        # A sign change means the resampled evidence does not locate an
        # interior break-even point. Count these separately.
        if returned > 0 > moved:
            samples.append(-moved / (returned - moved))
    samples.sort()
    interval = (samples[int(len(samples) * 0.025)], samples[int(len(samples) * 0.975)]) if samples else None
    return {"estimate": -loss / (gain - loss), "conditional_seed_interval": interval,
            "resamples_without_interior_point": 2000 - len(samples)}


def paired_effects(rows: list[dict]) -> dict:
    known = {(r["seed"], r["gap"], r["location"], r["cause"], r["policy"]): r["net_utility"] for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    comparisons = (("retain", "retire"), ("grace", "retire"), ("retain", "retain_blind"))
    effects = {}
    for gap in GAPS:
        effects[str(gap)] = {}
        for treatment, control in comparisons:
            by_location, blocks = {}, {}
            for location in LOCATIONS:
                differences = [
                    mean(known[seed, gap, location, cause, treatment] -
                         known[seed, gap, location, cause, control] for cause in CAUSES)
                    for seed in seeds
                ]
                blocks[location] = differences
                by_location[location] = {"difference": mean(differences),
                                         "seed_interval": cluster_interval(differences)}
            # The mixture is an accounting projection over the two tested
            # locations, not an estimate of real-world recurrence probability.
            if (treatment, control) == ("retain", "retire"):
                by_location["break_even_return_probability"] = return_break_even(blocks["return"], blocks["move"])
            effects[str(gap)][f"{treatment}_vs_{control}"] = by_location
    return effects


def run_study(development: int, seeds: int, start: int) -> dict:
    if development < len(SEED_LAYOUTS) or seeds < 1 or start < development:
        raise ValueError("all development layouts and a disjoint holdout are required")
    model = fit_payoffs(development)
    rows = []
    for seed in range(start, start + seeds):
        parent, original = repaired_body(seed, model, held=True)
        for gap, location, cause, policy in product(GAPS, LOCATIONS, CAUSES, POLICIES):
            rows.append(run_case(parent, original, model, gap, location, cause, policy))
    return {"development_seeds": development, "held_out_seeds": seeds, "start_seed": start,
            "grace_ticks": GRACE, "repair_capital": REPAIR_CAPITAL,
            "summary": summaries(rows), "paired_effects": paired_effects(rows), "trials": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=int, default=24)
    parser.add_argument("--seeds", type=int, default=48)
    parser.add_argument("--start", type=int, default=700)
    args = parser.parse_args()
    print(json.dumps(run_study(args.development, args.seeds, args.start), separators=(",", ":")))


if __name__ == "__main__":
    main()
