"""Learn, transplant and perturb a reserve goal in a fuel-conserving tissue."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
import json
from random import Random
from statistics import mean, median

from .second_lesion_study import DEMAND, FLOW_COST, OPTIONAL_VALUE
from .split_evidence_study import cluster_interval

CARRIERS = 3
FLOOR = 0.50
CAPACITY = 3.20
DEADBAND = 0.025
INTAKE_LIMIT = 0.30
RELEASE_LIMIT = 0.24
TRACE_RETENTION = 0.96
RENEWAL_COST = 0.0012 * CARRIERS
LEARNING_RATE = 0.32
HISTORIES = ("steady", "interrupted")
STARTS = {"below": 0.20, "above": 2.80}
ARMS = ("retained", "swapped", "erased", "one_carrier_erased", "renewal_blocked")
GOAL_TICKS = 56
TAIL_TICKS = 12
FIXED_GRID = (0.50, 0.85, 1.20, 1.55, 1.90, 2.25, 2.60, 2.95, CAPACITY)
EPSILON = 1e-12


@dataclass
class ReserveTissue:
    """Three leaky carriers share a reserve that powers their renewal."""

    reserve: float
    traces: tuple[float, float, float] = (0.0, 0.0, 0.0)
    open_shortage: float = 0.0
    renew: bool = True
    fixed_target: float | None = None

    @property
    def target(self) -> float:
        if self.fixed_target is not None:
            return self.fixed_target
        return min(CAPACITY, FLOOR + median(self.traces))

    def update_traces(self, powered: bool, completed_shortage: float) -> None:
        if powered and self.renew:
            reference = median(self.traces)
            self.traces = (reference, reference, reference)
        else:
            self.traces = tuple(TRACE_RETENTION * value for value in self.traces)
        if powered and completed_shortage:
            self.traces = tuple(value + LEARNING_RATE * (completed_shortage - value)
                                for value in self.traces)

    def renewal_cost(self, completed_shortage: float) -> float:
        return RENEWAL_COST

    def advance(self, inlet: float) -> dict:
        essential_direct = min(DEMAND, inlet)
        shortfall = DEMAND - essential_direct
        reserve_draw = min(self.reserve, shortfall)
        essential = essential_direct + reserve_draw
        self.reserve -= reserve_draw
        surplus = inlet - essential_direct

        # The passive shortage sensor accumulates the deficit in delivered fuel.
        completed_shortage = self.open_shortage if shortfall <= EPSILON else 0.0
        self.open_shortage = self.open_shortage + shortfall if shortfall > EPSILON else 0.0
        # A recovering inlet can power the carriers directly before the reserve
        # has refilled. This lets an exhausted tissue learn from that recovery.
        renewal_cost = self.renewal_cost(completed_shortage)
        powered = self.reserve + surplus >= renewal_cost and self.fixed_target is None
        maintenance = renewal_cost if powered else 0.0
        inlet_power = min(surplus, maintenance)
        surplus -= inlet_power
        self.reserve -= maintenance - inlet_power
        self.update_traces(powered, completed_shortage)

        target = self.target
        intake = release = 0.0
        if self.reserve < target - DEADBAND:
            intake = min(surplus, INTAKE_LIMIT, (target - self.reserve) / (1 - FLOW_COST))
            self.reserve += intake * (1 - FLOW_COST)
        elif self.reserve > target + DEADBAND:
            release = min(self.reserve - target, RELEASE_LIMIT)
            self.reserve -= release
        optional = surplus - intake + release
        return {"inlet": inlet, "essential": essential, "optional": optional, "reserve": self.reserve,
                "target": target, "intake": intake, "release": release, "maintenance": maintenance,
                "transfer_loss": FLOW_COST * intake, "trace": self.traces}


def history_schedules(seed: int, *, holdout: bool = False) -> dict[str, list[float]]:
    """Match input energy within each cycle and vary the timing of its arrival."""
    rng = Random(seed + (48271 if holdout else 13007))
    schedules = {name: [] for name in HISTORIES}
    cycles = 12 if holdout else 18
    for index in range(cycles):
        size = rng.randint(12, 16)
        gap = rng.randint(3, 7) if holdout else rng.randint(2, 5)
        start = rng.randint(1, size - gap - 2)
        level = DEMAND + rng.uniform(0.060, 0.115)
        steady = [level] * size
        # Holdouts introduce partial shortages and longer complete interruptions.
        reduced = rng.uniform(0.02, 0.10) if holdout and index % 2 else 0.0
        recovered = (size * level - gap * reduced) / (size - gap)
        burst = [reduced if start <= tick < start + gap else recovered for tick in range(size)]
        schedules["steady"].extend(steady)
        schedules["interrupted"].extend(burst)
    return schedules


def quiet_schedule(seed: int, ticks: int) -> list[float]:
    rng = Random(seed + 7183)
    return [DEMAND + rng.uniform(0.09, 0.17) for _ in range(ticks)]


def run(tissue: ReserveTissue, inlet: list[float]) -> dict:
    initial = tissue.reserve
    rows = [tissue.advance(fuel) for fuel in inlet]
    essential = sum(row["essential"] for row in rows)
    optional = sum(row["optional"] for row in rows)
    maintenance = sum(row["maintenance"] for row in rows)
    loss = sum(row["transfer_loss"] for row in rows)
    net = essential + OPTIONAL_VALUE * optional - maintenance - loss
    return {"initial_reserve": initial, "final_reserve": tissue.reserve,
            "essential": essential, "shortfall": len(rows) * DEMAND - essential,
            "ticks_below_service": sum(row["essential"] < 0.90 * DEMAND for row in rows),
            "optional": optional, "maintenance": maintenance, "transfer_loss": loss, "net": net,
            "energy_error": abs(initial + sum(inlet) - essential - optional - maintenance - loss - tissue.reserve),
            "rows": rows}


def acquire(seed: int) -> dict:
    histories = history_schedules(seed)
    trained = {}
    for name, schedule in histories.items():
        tissue = ReserveTissue(FLOOR)
        result = run(tissue, schedule + quiet_schedule(seed, 28))
        trained[name] = {"trace": tissue.traces, "target": tissue.target, "inlet_total": sum(schedule),
                         "energy_error": result["energy_error"]}
    return trained


def challenge(seed: int, trained: dict, history: str, arm: str, start: str, inlet: list[float]) -> dict:
    donor = HISTORIES[1 - HISTORIES.index(history)] if arm == "swapped" else history
    trace = trained[donor]["trace"]
    if arm == "erased":
        trace = (0.0, 0.0, 0.0)
    elif arm == "one_carrier_erased":
        trace = (0.0, *trace[1:])
    tissue = ReserveTissue(STARTS[start], trace, renew=arm != "renewal_blocked")
    result = run(tissue, inlet)
    tail = result["rows"][-TAIL_TICKS:]
    return {"seed": seed, "history": history, "arm": arm, "start": start,
            "tail_reserve": mean(row["reserve"] for row in tail),
            "tail_target": mean(row["target"] for row in tail),
            "tail_intake": mean(row["intake"] for row in tail),
            "tail_release": mean(row["release"] for row in tail),
            "settled": all(abs(row["reserve"] - row["target"]) <= DEADBAND + EPSILON
                           and row["intake"] <= EPSILON and row["release"] <= EPSILON for row in tail),
            "initial_trace": trace, "final_trace": tissue.traces, **result}


def fitness_episode(seed: int, trained: dict, history: str, target: float | None) -> dict:
    supply = history_schedules(seed, holdout=True)[history]
    trace = trained[history]["trace"]
    # Both policies start with equal fuel and encounter the same incoming supply.
    tissue = ReserveTissue(FLOOR, trace, fixed_target=target)
    outcome = run(tissue, quiet_schedule(seed, 20) + supply)
    return {key: value for key, value in outcome.items() if key != "rows"}


def paired(values: list[float]) -> dict:
    return {"mean": mean(values), "interval_95": cluster_interval(values)}


def study(seeds: int, start: int, development: int) -> dict:
    dev = {seed: acquire(seed) for seed in range(development)}
    fixed_scores = {target: mean(fitness_episode(seed, learned, history, target)["net"]
                                 for seed, learned in dev.items() for history in HISTORIES)
                    for target in FIXED_GRID}
    fixed = max(fixed_scores, key=fixed_scores.get)
    cases = []
    traces = []
    fitness = []
    learned = {}
    for seed in range(start, start + seeds):
        learned[seed] = acquire(seed)
        inlet = quiet_schedule(seed, GOAL_TICKS)
        for history, arm, side in product(HISTORIES, ARMS, STARTS):
            case = challenge(seed, learned[seed], history, arm, side, inlet)
            rows = case.pop("rows")
            cases.append(case)
            if seed in (start, start + 1):
                traces.append({**case, "rows": rows})
        for history in HISTORIES:
            fitness.append({"seed": seed, "history": history,
                            "retained": fitness_episode(seed, learned[seed], history, None),
                            "fixed": fitness_episode(seed, learned[seed], history, fixed)})
    index = {(r["seed"], r["history"], r["arm"], r["start"]): r for r in cases}
    comparisons = {}
    for arm in ARMS:
        differences = [mean(index[s, "interrupted", arm, side]["tail_reserve"]
                            - index[s, "steady", arm, side]["tail_reserve"] for side in STARTS) for s in learned]
        rows = [r for r in cases if r["arm"] == arm]
        comparisons[arm] = {"history_gap": paired(differences),
                            "settled": sum(r["settled"] for r in rows), "trials": len(rows),
                            "mean_terminal_error": mean(abs(r["tail_reserve"] - r["tail_target"]) for r in rows),
                            "mean_correction_from_below": mean(r["tail_reserve"] - r["initial_reserve"]
                                                               for r in rows if r["start"] == "below"),
                            "mean_correction_from_above": mean(r["initial_reserve"] - r["tail_reserve"]
                                                               for r in rows if r["start"] == "above")}
    fitness_summary = {}
    for history in HISTORIES:
        rows = [r for r in fitness if r["history"] == history]
        fitness_summary[history] = {metric: paired([r["retained"][metric] - r["fixed"][metric] for r in rows])
                                    for metric in ("net", "shortfall", "ticks_below_service", "optional")}
        fitness_summary[history]["means"] = {policy: {metric: mean(r[policy][metric] for r in rows)
                                                       for metric in ("net", "shortfall", "ticks_below_service")}
                                             for policy in ("retained", "fixed")}
    max_error = max([r["energy_error"] for r in cases]
                    + [r["energy_error"] for cohort in learned.values() for r in cohort.values()]
                    + [r[arm]["energy_error"] for r in fitness for arm in ("retained", "fixed")])
    return {"study": "learned_reserve_goals", "seeds": seeds, "start_seed": start, "development_seeds": development,
            "test_ticks": GOAL_TICKS, "fixed_target": fixed, "fixed_development_scores": fixed_scores,
            "max_energy_error": max_error, "comparisons": comparisons, "fitness_summary": fitness_summary,
            "acquisition": learned, "cases": cases, "fitness": fitness, "example_traces": traces}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=48)
    parser.add_argument("--start", type=int, default=1900)
    parser.add_argument("--development", type=int, default=16)
    args = parser.parse_args()
    if min(args.seeds, args.development) < 1 or args.start < args.development:
        parser.error("use positive seed counts and disjoint development and holdout ranges")
    print(json.dumps(study(args.seeds, args.start, args.development), allow_nan=False))


if __name__ == "__main__":
    main()
