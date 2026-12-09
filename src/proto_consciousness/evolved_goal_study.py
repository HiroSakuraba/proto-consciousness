"""Select fuel-funded carrier rules, then challenge their acquired targets."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from itertools import product
import json
from random import Random
from statistics import mean, median

from .reserve_goal_study import (
    DEMAND, EPSILON, FLOOR, GOAL_TICKS, HISTORIES, OPTIONAL_VALUE, STARTS, TRACE_RETENTION,
    ReserveTissue, history_schedules, paired, quiet_schedule, run,
)
from .reserve_risk_study import PROFILES, ReactiveTissue, RevisingTissue, schedules

GENES = {
    "write_threshold": (0.03, 0.90),
    "learning_rate": (0.18, 0.95),
    "margin": (1.0, 1.95),
    "renewal": (0.15, 1.0),
    "quiet_delay": (8, 68),
    "quiet_retention": (0.91, 1.0),
}
OFFSPRING = 5
DEV_SEEDS = tuple(range(4))
CHALLENGES = ("intact", "swapped", "single_erasure", "total_erasure", "renewal_blocked")
CHALLENGE_METRICS = ("early_target", "early_reserve", "late_reserve")
CONTROLS = ("hand_designed", "reactive", "fixed")


@dataclass(frozen=True)
class Genome:
    write_threshold: float
    learning_rate: float
    margin: float
    renewal: float
    quiet_delay: float
    quiet_retention: float

    @classmethod
    def random(cls, rng: Random) -> Genome:
        return cls(*(rng.uniform(low, high) for low, high in GENES.values()))

    def mutated(self, rng: Random) -> Genome:
        return Genome(*(min(high, max(low, getattr(self, gene) + rng.gauss(0.0, 0.16 * (high - low))))
                        for gene, (low, high) in GENES.items()))


@dataclass
class EvolvedTissue(ReserveTissue):
    genome: Genome = field(kw_only=True)
    quiet: int = 0

    def renewal_cost(self, completed_shortage: float) -> float:
        genome = self.genome
        write = 0.0015 * genome.learning_rate if completed_shortage >= genome.write_threshold else 0.0
        return 0.00035 + 0.0045 * genome.renewal ** 2 + write

    def update_traces(self, powered: bool, completed_shortage: float) -> None:
        if self.open_shortage > EPSILON or completed_shortage:
            self.quiet = 0
        else:
            self.quiet += 1
        genome = self.genome
        gain = genome.renewal if powered and self.renew else 0.0
        shared = median(self.traces)
        self.traces = tuple((1.0 - gain) * TRACE_RETENTION * value + gain * shared
                            for value in self.traces)
        if not powered:
            return
        if completed_shortage >= genome.write_threshold:
            observation = completed_shortage * genome.margin
            self.traces = tuple(value + genome.learning_rate * (observation - value) for value in self.traces)
        elif self.quiet > genome.quiet_delay:
            self.traces = tuple(genome.quiet_retention * value for value in self.traces)


def environment(seed: int, profile: str) -> list[float]:
    early, middle, late = schedules(seed, profile).values()
    return early + middle + late


def scores(tissue: ReserveTissue, inlet: list[float]) -> dict:
    result = run(tissue, inlet)
    return {"net": result["net"] + OPTIONAL_VALUE * (result["final_reserve"] - FLOOR),
            "shortfall": result["shortfall"], "optional": result["optional"],
            "maintenance": result["maintenance"], "energy_error": result["energy_error"]}


def select(lineage: int, generations: int, training: list[list[float]]) -> dict:
    def fitness(genome: Genome) -> float:
        return mean(scores(EvolvedTissue(FLOOR, genome=genome), inlet)["net"] for inlet in training)

    founder = Genome.random(Random(lineage + 95017))
    evolved = unselected = founder
    evolved_score = unselected_score = fitness(founder)
    history = [{"selected": evolved_score, "unselected": unselected_score}]
    for generation in range(generations):
        # Pair the Gaussian mutation stream and evaluation budget across arms.
        seed = lineage * 104729 + generation + 73099
        evolved_rng = Random(seed)
        unselected_rng = Random(seed)
        candidates = [evolved] + [evolved.mutated(evolved_rng) for _ in range(OFFSPRING)]
        alternatives = [unselected] + [unselected.mutated(unselected_rng) for _ in range(OFFSPRING)]
        selected_rows = [(evolved_score, evolved)] + [(fitness(g), g) for g in candidates[1:]]
        unselected_rows = [(unselected_score, unselected)] + [(fitness(g), g) for g in alternatives[1:]]
        evolved_score, evolved = max(selected_rows, key=lambda row: row[0])
        unselected_score, unselected = unselected_rows[Random(seed + 2017).randrange(OFFSPRING + 1)]
        history.append({"selected": evolved_score, "unselected": unselected_score})
    return {"founder": founder, "evolved": evolved, "drift": unselected, "history": history}


def transplant(seed: int, genome: Genome) -> dict:
    learned = {}
    for history, inlet in history_schedules(seed).items():
        tissue = EvolvedTissue(FLOOR, genome=genome)
        run(tissue, inlet + quiet_schedule(seed, 28))
        learned[history] = tissue.traces
    cases = {}
    for arm, history, side in product(CHALLENGES, HISTORIES, STARTS):
        donor = HISTORIES[1 - HISTORIES.index(history)] if arm == "swapped" else history
        state = learned[donor]
        if arm == "single_erasure":
            state = (0.0, *state[1:])
        elif arm == "total_erasure":
            state = (0.0, 0.0, 0.0)
        tissue = EvolvedTissue(STARTS[side], state, renew=arm != "renewal_blocked", genome=genome, quiet=28)
        result = run(tissue, quiet_schedule(seed, GOAL_TICKS))
        rows = result["rows"]
        early_trace = rows[11]["trace"]
        cases[arm, history, side] = {"early_target": mean(row["target"] for row in rows[:12]),
                                    "early_reserve": mean(row["reserve"] for row in rows[:12]),
                                    "late_reserve": mean(row["reserve"] for row in rows[-12:]),
                                    "carrier_gap": abs(early_trace[0] - median(early_trace)),
                                    "energy_error": result["energy_error"]}
    original_erasure = median(learned["interrupted"])
    residual = mean(cases["single_erasure", "interrupted", side]["carrier_gap"] for side in STARTS)
    return {"gaps": {arm: {key: mean(cases[arm, "interrupted", side][key] - cases[arm, "steady", side][key]
                                    for side in STARTS) for key in CHALLENGE_METRICS} for arm in CHALLENGES},
            "residual_erasure_fraction": residual / original_erasure if original_erasure > EPSILON else None,
            "energy_error": max(row["energy_error"] for row in cases.values())}


def study(lineages: int, generations: int, seeds: int, start: int) -> dict:
    training = [environment(s, p) for s, p in product(DEV_SEEDS, PROFILES)]
    selected = [select(lineage, generations, training) for lineage in range(lineages)]
    fitness = []
    challenge = []
    for seed in range(start, start + seeds):
        for profile in PROFILES:
            inlet = environment(seed, profile)
            controls = (RevisingTissue(FLOOR), ReactiveTissue(FLOOR, lookback=64),
                        ReserveTissue(FLOOR, fixed_target=3.20))
            fitness.extend({"seed": seed, "profile": profile, "policy": policy, **scores(tissue, inlet)}
                           for policy, tissue in zip(CONTROLS, controls, strict=True))
            for lineage, result in enumerate(selected):
                for policy in ("founder", "drift", "evolved"):
                    fitness.append({"seed": seed, "profile": profile, "lineage": lineage, "policy": policy,
                                    **scores(EvolvedTissue(FLOOR, genome=result[policy]), inlet)})
        for lineage, result in enumerate(selected):
            challenge.append({"seed": seed, "lineage": lineage, **transplant(seed, result["evolved"])})
    policies = (*CONTROLS, "founder", "drift", "evolved")
    groups = {p: [row for row in fitness if row["policy"] == p] for p in policies}
    summary = {p: {key: mean(row[key] for row in group) for key in ("net", "shortfall", "optional", "maintenance")}
               for p, group in groups.items()}
    comparisons = {}
    for baseline in policies[:-1]:
        comparisons[baseline] = paired([
            mean(r["net"] for r in groups["evolved"] if r["seed"] == s)
            - mean(r["net"] for r in groups[baseline] if r["seed"] == s)
            for s in range(start, start + seeds)])
    challenge_summary = {arm: {key: paired([
        mean(row["gaps"][arm][key] for row in challenge if row["seed"] == s)
        for s in range(start, start + seeds)]) for key in CHALLENGE_METRICS} for arm in CHALLENGES}
    return {"study": "evolved_carrier_rules", "lineages": lineages, "generations": generations,
            "offspring": OFFSPRING, "development_seeds": DEV_SEEDS, "start": start, "seeds": seeds,
            "selection": [{**{p: asdict(result[p]) for p in ("founder", "drift", "evolved")},
                           "history": result["history"]} for result in selected],
            "max_energy_error": max(row["energy_error"] for row in fitness + challenge),
            "fitness_summary": summary, "evolved_net_comparisons": comparisons,
            "challenge_summary": challenge_summary, "fitness": fitness, "challenges": challenge}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lineages", type=int, default=6)
    parser.add_argument("--generations", type=int, default=18)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--start", type=int, default=2900)
    args = parser.parse_args()
    if min(args.lineages, args.generations, args.seeds) < 1 or args.start <= max(DEV_SEEDS):
        parser.error("use positive counts and disjoint development and holdout seeds")
    print(json.dumps(study(args.lineages, args.generations, args.seeds, args.start), allow_nan=False))


if __name__ == "__main__":
    main()
