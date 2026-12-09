"""Test reserve-target revision as inlet risk rises and recedes."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import json
from random import Random
from statistics import mean

from .reserve_goal_study import (
    CAPACITY, DEMAND, EPSILON, FIXED_GRID, FLOOR, LEARNING_RATE, OPTIONAL_VALUE,
    ReserveTissue, history_schedules, paired, quiet_schedule, run,
)

QUIET_TICKS = 14
QUIET_RETENTION = 0.96
RISE_RATE = 0.60
FALL_RATE = 0.12
PREVIOUS_FIXED = 2.95
LOOKBACKS = (8, 16, 24, 40, 64)
PROFILES = ("regular", "clustered")
PHASES = ("steady_before", "interrupted", "steady_after")
POLICIES = ("original", "mean_revising", "risk_revising", "reactive", "fixed_295", "fixed_development")
TAIL_TICKS = 24


@dataclass
class RevisingTissue(ReserveTissue):
    """Preserve paid carrier renewal and revise the retained shortage estimate."""

    risk_sensitive: bool = True
    quiet_ticks: int = 0

    def update_traces(self, powered: bool, completed_shortage: float) -> None:
        self.quiet_ticks = 0 if self.open_shortage > EPSILON or completed_shortage else self.quiet_ticks + 1
        # Keep physical decay and regeneration of the three carriers identical.
        super().update_traces(powered, 0.0)
        if not powered:
            return
        if completed_shortage:
            rates = (RISE_RATE, FALL_RATE) if self.risk_sensitive else (LEARNING_RATE, LEARNING_RATE)
            self.traces = tuple(value + rates[0 if completed_shortage > value else 1] * (completed_shortage - value)
                                for value in self.traces)
        elif self.quiet_ticks > QUIET_TICKS:
            self.traces = tuple(QUIET_RETENTION * value for value in self.traces)


@dataclass
class ReactiveTissue(ReserveTissue):
    """Use recent receipts directly, without paying for renewable carriers."""

    lookback: int = 16
    recent_shortages: deque[float] = field(default_factory=deque)

    def advance(self, inlet: float) -> dict:
        self.recent_shortages.append(max(0.0, DEMAND - inlet))
        if len(self.recent_shortages) > self.lookback:
            self.recent_shortages.popleft()
        self.fixed_target = min(CAPACITY, FLOOR + sum(self.recent_shortages))
        return super().advance(inlet)


def schedules(seed: int, profile: str) -> dict[str, list[float]]:
    if profile == "regular":
        middle = history_schedules(seed, holdout=True)["interrupted"]
    else:
        rng = Random(seed + 85931)
        middle = []
        for _ in range(8):
            # Short relief within a cluster, with a longer replenishment window afterward.
            gap_a = rng.randint(3, 5)
            gap_b = rng.randint(4, 7)
            partial = rng.uniform(0.02, 0.10)
            budget = 24 * (DEMAND + rng.uniform(0.065, 0.095))
            relief = (budget - partial * gap_b) / (24 - gap_a - gap_b)
            middle.extend([relief] * 2 + [0.0] * gap_a + [relief] * 3 + [partial] * gap_b
                          + [relief] * (19 - gap_a - gap_b))
    return {"steady_before": quiet_schedule(seed, 48), "interrupted": middle,
            "steady_after": quiet_schedule(seed + 128, 88)}


def make_tissue(policy: str, fixed: float, lookback: int) -> ReserveTissue:
    if policy in ("mean_revising", "risk_revising"):
        return RevisingTissue(FLOOR, risk_sensitive=policy == "risk_revising")
    if policy == "reactive":
        return ReactiveTissue(FLOOR, lookback=lookback)
    if policy in ("fixed_295", "fixed_development"):
        return ReserveTissue(FLOOR, fixed_target=PREVIOUS_FIXED if policy == "fixed_295" else fixed)
    return ReserveTissue(FLOOR)


def episode(seed: int, profile: str, policy: str, fixed: float, lookback: int, *, keep_trace: bool = False) -> dict:
    tissue = make_tissue(policy, fixed, lookback)
    phases = {}
    traces = {}
    for name, inlet in schedules(seed, profile).items():
        result = run(tissue, inlet)
        rows = result.pop("rows")
        tail = rows[-TAIL_TICKS:]
        phases[name] = {**result, "tail_target": mean(row["target"] for row in tail),
                        "tail_reserve": mean(row["reserve"] for row in tail),
                        "released": sum(row["release"] for row in rows)}
        if keep_trace:
            traces[name] = rows
    before, risk, after = (phases[name] for name in PHASES)
    total_net = sum(row["net"] for row in phases.values())
    return {"seed": seed, "profile": profile, "policy": policy, "phases": phases,
            "target_rise": risk["tail_target"] - before["tail_target"],
            "reserve_rise": risk["tail_reserve"] - before["tail_reserve"],
            "target_fall": risk["tail_target"] - after["tail_target"],
            "reserve_fall": risk["tail_reserve"] - after["tail_reserve"],
            "adapted_both_ways": (risk["tail_reserve"] - before["tail_reserve"] >= 0.25
                                  and risk["tail_reserve"] - after["tail_reserve"] >= 0.25
                                  and after["released"] >= 0.25),
            "net": total_net, "settled_net": total_net + OPTIONAL_VALUE * (after["final_reserve"] - FLOOR),
            "shortfall": sum(row["shortfall"] for row in phases.values()),
            "optional": sum(row["optional"] for row in phases.values()),
            "maintenance": sum(row["maintenance"] for row in phases.values()),
            "energy_error": max(row["energy_error"] for row in phases.values()), "traces": traces}


def study(seeds: int, start: int, development: int) -> dict:
    dev = [(seed, profile) for seed in range(development) for profile in PROFILES]
    fixed_scores = {target: mean(episode(s, p, "fixed_development", target, 0)["settled_net"] for s, p in dev)
                    for target in FIXED_GRID}
    reactive_scores = {window: mean(episode(s, p, "reactive", PREVIOUS_FIXED, window)["settled_net"] for s, p in dev)
                       for window in LOOKBACKS}
    fixed = max(fixed_scores, key=fixed_scores.get)
    lookback = max(reactive_scores, key=reactive_scores.get)
    held_out = range(start, start + seeds)
    cases = [episode(seed, profile, policy, fixed, lookback, keep_trace=seed == start)
             for seed in held_out for profile in PROFILES for policy in POLICIES]
    index = {(row["seed"], row["profile"], row["policy"]): row for row in cases}
    summary = {}
    for policy in POLICIES:
        group = [row for row in cases if row["policy"] == policy]
        summary[policy] = {key: mean(row[key] for row in group)
                           for key in ("net", "settled_net", "shortfall", "optional", "maintenance",
                                       "target_rise", "target_fall", "reserve_rise", "reserve_fall")}
        summary[policy]["adapted_both_ways"] = sum(row["adapted_both_ways"] for row in group)
        summary[policy]["mean_late_release"] = mean(row["phases"]["steady_after"]["released"] for row in group)
        summary[policy]["targets"] = [mean(row["phases"][phase]["tail_target"] for row in group) for phase in PHASES]
    comparisons = {}
    for baseline in POLICIES:
        if baseline == "risk_revising":
            continue
        comparisons[baseline] = {metric: paired([
            mean(index[s, p, "risk_revising"][metric] - index[s, p, baseline][metric] for p in PROFILES)
            for s in held_out]) for metric in ("settled_net", "shortfall")}
    return {"study": "reserve_risk_revision", "start_seed": start, "seeds": seeds,
            "development_seeds": development, "profiles": PROFILES, "fixed": fixed, "reactive_lookback": lookback,
            "fixed_scores": fixed_scores, "reactive_scores": reactive_scores, "summary": summary,
            "risk_comparisons": comparisons, "max_energy_error": max(row["energy_error"] for row in cases),
            "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=48)
    parser.add_argument("--start", type=int, default=2300)
    parser.add_argument("--development", type=int, default=16)
    args = parser.parse_args()
    if min(args.seeds, args.development) < 1 or args.start < args.development:
        parser.error("use positive seed counts and disjoint development and holdout ranges")
    print(json.dumps(study(args.seeds, args.start, args.development), allow_nan=False))


if __name__ == "__main__":
    main()
