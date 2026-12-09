"""Test how two regional reserve goals compete for a finite depot."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
import json
from random import Random
from statistics import mean

from .reserve_goal_study import DEMAND, FLOW_COST, FLOOR, OPTIONAL_VALUE, ReserveTissue, acquire, paired

TICKS = 40
DEPOT = 6.5
PORT = 0.26
SIGNAL_COST = 0.008
SIGNAL_RESERVE = 0.20
UPKEEP = 0.072
BRIDGE_TARGET = 6 * UPKEEP
BRIDGE_WORK = 0.28
EARLY = 6
PROFILES = ("reserve_first", "bridge_first", "overlap")
ARMS = ("priority", "protected", "equal", "bridge_priority", "reserve_priority")
HISTORIES = ("steady", "interrupted")


@dataclass(frozen=True)
class Request:
    sent: int
    quantity: float
    shortfall: float
    minimum: float = 0.0


def fixture(seed: int, profile: str) -> tuple[list[float], float]:
    rng = Random(seed + 33101)
    inlet = [DEMAND + rng.uniform(0.015, 0.06) for _ in range(TICKS)]
    first = 7 if profile != "bridge_first" else 13
    for start, duration in ((first, rng.randint(5, 7)), (24, rng.randint(4, 6))):
        inlet[start:start + duration] = [0.0] * duration
    bridge_reserve = rng.uniform(0.35, 0.40) if profile == "reserve_first" else rng.uniform(0.18, 0.27)
    return inlet, bridge_reserve


def grants(available: float, requests: tuple[Request | None, Request | None], arm: str) -> tuple[float, float]:
    if arm == "protected":
        floors = tuple(None if r is None else Request(r.sent, r.minimum, 0.0) for r in requests)
        reserved = grants(available, floors, "equal")
        residual = tuple(None if r is None else Request(r.sent, r.quantity - paid, r.shortfall)
                         for r, paid in zip(requests, reserved, strict=True))
        rest = grants(max(0.0, available - sum(reserved)), residual, "priority")
        return reserved[0] + rest[0], reserved[1] + rest[1]
    caps = [request.quantity if request is not None else 0.0 for request in requests]
    if arm == "equal":
        first = min(caps[0], available / 2)
        second = min(caps[1], available - first)
        return min(caps[0], available - second), second
    if arm == "priority":
        priorities = [request.shortfall if request is not None else 0.0 for request in requests]
        if priorities[0] == priorities[1]:
            return grants(available, requests, "equal")
        order = sorted(range(2), key=priorities.__getitem__, reverse=True)
    else:
        order = (1, 0) if arm == "bridge_priority" else (0, 1)
    first, second = order
    granted = [0.0, 0.0]
    granted[first] = min(available, caps[first])
    granted[second] = min(available - granted[first], caps[second])
    return granted[0], granted[1]


def episode(seed: int, profile: str, trace: tuple[float, float, float], arm: str,
            *, keep: bool = False) -> dict:
    inlet, bridge_reserve = fixture(seed, profile)
    region = ReserveTissue(FLOOR, trace)
    depot = DEPOT
    alive = True
    signal = [SIGNAL_RESERVE, SIGNAL_RESERVE]
    messages: tuple[Request | None, Request | None] = (None, None)
    pipeline = (0.0, 0.0)
    initial = region.reserve + bridge_reserve + depot + sum(signal)
    rows = []
    for tick, natural in enumerate(inlet):
        a, b = pipeline
        fuel = region.advance(natural + a)
        bridge_reserve += b
        alive = alive and bridge_reserve >= UPKEEP
        maintenance = UPKEEP if alive else 0.0
        bridge_reserve -= maintenance

        # Regions can read only their own receipts and state. Scores are local
        # projected endurance deficits, expressed in fuel units.
        deficit_a = max(0.0, region.target - region.reserve) + max(0.0, DEMAND - natural)
        deficit_b = max(0.0, BRIDGE_TARGET - bridge_reserve) if alive else 0.0
        sent = [None, None]
        signal_cost = 0.0
        if tick % 2 == 0:
            for i, deficit in enumerate((deficit_a, deficit_b)):
                if deficit > 0.01 and signal[i] >= SIGNAL_COST:
                    signal[i] -= SIGNAL_COST
                    signal_cost += SIGNAL_COST
                    quantity = min(PORT, deficit / (1 - FLOW_COST))
                    minimum = max(0.0, 4 * UPKEEP - bridge_reserve) / (1 - FLOW_COST) if i == 1 else 0.0
                    sent[i] = Request(tick, quantity, deficit, min(quantity, minimum))
        allocated = grants(min(PORT, depot), messages, arm)
        # Messages and fuel each take a tick. Every arm pays the same unit
        # prices and faces the same capacity and delivery lag.
        messages = tuple(sent)
        depot -= sum(allocated)
        pipeline = tuple(value * (1 - FLOW_COST) for value in allocated)
        rows.append({"tick": tick, "inlet": natural, "essential": fuel["essential"],
                     "optional": fuel["optional"], "reserve": region.reserve,
                     "target": region.target, "bridge_reserve": bridge_reserve,
                     "bridge_service": BRIDGE_WORK if alive else 0.0, "upkeep": maintenance,
                     "trace_maintenance": fuel["maintenance"], "signal_cost": signal_cost,
                     "transfer_loss": fuel["transfer_loss"] + sum(allocated) * FLOW_COST,
                     "allocated": allocated, "received": (a, b),
                     "requests": [None if request is None else (request.sent, request.quantity,
                                                                 request.shortfall, request.minimum)
                                  for request in sent]})
    totals = {key: sum(row[key] for row in rows) for key in
              ("essential", "optional", "bridge_service", "upkeep", "trace_maintenance", "signal_cost", "transfer_loss")}
    final = depot + region.reserve + bridge_reserve + sum(signal) + sum(pipeline)
    spent = sum(totals[key] for key in ("essential", "optional", "upkeep", "trace_maintenance", "signal_cost", "transfer_loss"))
    # Bridge service measures supported operation, while upkeep is its fuel draw.
    # Bridge service is a utility output and does not add fuel to the ledger.
    net = (totals["essential"] + totals["bridge_service"] + OPTIONAL_VALUE * totals["optional"]
           - sum(totals[k] for k in ("upkeep", "trace_maintenance", "signal_cost", "transfer_loss"))
           + OPTIONAL_VALUE * (final - initial))
    return {**totals, "net": net, "bridge_survived": alive, "depot_remaining": depot,
            "early_a": sum(row["allocated"][0] for row in rows[:EARLY]),
            "early_b": sum(row["allocated"][1] for row in rows[:EARLY]),
            "allocation_a": sum(row["allocated"][0] for row in rows),
            "allocation_b": sum(row["allocated"][1] for row in rows),
            "energy_error": abs(initial + sum(inlet) - spent - final), "rows": rows if keep else []}


def study(seeds: int, start: int) -> dict:
    learned = {s: acquire(s) for s in range(start, start + seeds)}
    cases = []
    for seed, profile, arm, history in product(learned, PROFILES, ARMS, HISTORIES):
        trace = learned[seed][history]["trace"]
        outcomes = episode(seed, profile, trace, arm, keep=seed == start)
        cases.append({"seed": seed, "profile": profile, "arm": arm, "history": history, **outcomes})
    index = {(r["seed"], r["profile"], r["arm"], r["history"]): r for r in cases}
    fields = ("early_a", "early_b", "allocation_a", "allocation_b", "essential", "bridge_service", "net")
    summary = {}
    for arm in ARMS:
        cuts = [r for r in cases if r["arm"] == arm]
        summary[arm] = {key: mean(r[key] for r in cuts) for key in fields}
        summary[arm]["bridge_survivors"] = sum(r["bridge_survived"] for r in cuts)
        summary[arm]["trials"] = len(cuts)
        summary[arm]["swap_interrupted_minus_steady"] = {key: paired([
            mean(index[s, p, arm, "interrupted"][key] - index[s, p, arm, "steady"][key] for p in PROFILES)
            for s in learned]) for key in fields}
    comparisons = {arm: {key: paired([mean(
        index[s, p, "protected", h][key] - index[s, p, arm, h][key]
        for p, h in product(PROFILES, HISTORIES)) for s in learned])
        for key in ("net", "essential", "bridge_service")} for arm in ARMS if arm != "protected"}
    return {"study": "shared_goals", "start": start, "seeds": seeds, "profiles": PROFILES,
            "max_energy_error": max(r["energy_error"] for r in cases), "summary": summary,
            "protected_comparisons": comparisons, "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=48)
    parser.add_argument("--start", type=int, default=2600)
    args = parser.parse_args()
    if args.seeds < 1 or args.start < 0:
        parser.error("use a positive seed count and a nonnegative starting seed")
    print(json.dumps(study(args.seeds, args.start), allow_nan=False))


if __name__ == "__main__":
    main()
