"""Test whether two ambiguous sensor readings can meet across a paid 2,056-cell body.

The sensor generator is a counterbalanced fixture. It cannot establish that
living tissue discovers a real disturbance or takes useful action on it.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from random import Random
from statistics import mean

from .long_range_study import DISTANCES, SIZE, Arm, Case, make_tissue

DEADLINES = (12, 24)
ATTEMPTS = (0, 4, 8, 12)
SENSOR_ACCURACY = 0.90
SIGNAL = "sensor_direction"


@dataclass(frozen=True)
class EvidenceTrial:
    separation: int
    seed: int
    external: bool
    direction: int


def sensor_fixture(trial: EvidenceTrial) -> tuple[int, int]:
    """Return balanced local and remote readings with independent sensor noise."""
    rng = Random(trial.seed + 4401)
    local = trial.direction
    remote = trial.direction if trial.external else -trial.direction
    if rng.random() > SENSOR_ACCURACY:
        local = -local
    if rng.random() > SENSOR_ACCURACY:
        remote = -remote
    return local, remote


def external_probability(local: int | None, remote: int | None) -> float:
    """Analytic observer for symmetric noise and a balanced prior."""
    if local is None or remote is None:
        return 0.5
    agreement = SENSOR_ACCURACY**2 + (1 - SENSOR_ACCURACY)**2
    return agreement if local == remote else 1 - agreement


def run_trial(trial: EvidenceTrial) -> dict:
    local, remote = sensor_fixture(trial)
    body, _ = make_tissue(Case(trial.separation, DEADLINES[-1], trial.seed), Arm(packet_ttl=24))
    first_arrival = None
    first_reading = None
    readouts = []
    for _ in range(DEADLINES[-1]):
        if body.tick in ATTEMPTS:
            body.channel.release(
                body, body.witness, body.site, (SIGNAL, str(remote)), 0.0
            )
        body.advance()
        for offer, _ in body.channel.received.values():
            if first_arrival is None and offer.signal is not None and offer.signal[0] == SIGNAL:
                first_arrival = body.tick
                first_reading = int(offer.signal[1])
        body.channel.received.clear()
        if body.tick in DEADLINES:
            readouts.append({
                "deadline": body.tick,
                "first_arrival": first_arrival,
                "paired_probability": external_probability(local, first_reading),
                # Same paid traffic. Neither masked readout can use both cues.
                "local_probability": external_probability(local, None),
                "remote_probability": external_probability(None, first_reading),
                "communication_energy": body.channel.release_energy + body.channel.unpack_energy,
                "packets_sent": body.channel.sent,
                "packets_accepted": body.channel.accepted,
                "energy_error": body.energy_error,
            })
    return {
        "separation": trial.separation, "seed": trial.seed, "external": trial.external,
        "direction": trial.direction, "readouts": readouts,
    }


def cluster_interval(seed_deltas: list[float], *, samples: int = 2000) -> tuple[float, float] | None:
    """Bootstrap whole paired seeds, never individual counterbalanced worlds."""
    if len(seed_deltas) < 2:
        return None
    rng = Random(64249)
    estimates = sorted(mean(rng.choices(seed_deltas, k=len(seed_deltas))) for _ in range(samples))
    return estimates[int(0.025 * samples)], estimates[int(0.975 * samples)]


def summarize(rows: list[dict], separations: tuple[int, ...]) -> list[dict]:
    summary = []
    for separation in separations:
        for deadline in DEADLINES:
            trials = [
                (case["seed"], case["external"], row)
                for case in rows if case["separation"] == separation
                for row in case["readouts"] if row["deadline"] == deadline
            ]
            arms = {}
            for arm in ("paired", "local", "remote"):
                probabilities = [(actual, row[f"{arm}_probability"]) for _, actual, row in trials]
                correct = sum(
                    p != 0.5 and (p > 0.5) == actual for actual, p in probabilities
                )
                wrong = sum(
                    p != 0.5 and (p > 0.5) != actual for actual, p in probabilities
                )
                arms[arm] = {
                    "correct": correct,
                    "wrong": wrong,
                    "abstained": len(trials) - correct - wrong,
                    "brier": mean((p - actual)**2 for actual, p in probabilities),
                }
            per_seed: dict[int, list[float]] = {}
            for seed, actual, row in trials:
                difference = (row["paired_probability"] - actual)**2 - (row["local_probability"] - actual)**2
                per_seed.setdefault(seed, []).append(difference)
            seed_deltas = [mean(differences) for differences in per_seed.values()]
            summary.append({
                "separation": separation, "deadline": deadline, "trials": len(trials),
                "independent_seeds": len(seed_deltas),
                "paired_brier_delta_vs_local": mean(seed_deltas),
                "paired_brier_delta_95pct_seed_bootstrap": cluster_interval(seed_deltas),
                "arms": arms,
                "mean_communication_energy": mean(row["communication_energy"] for _, _, row in trials),
                "max_energy_error": max(row["energy_error"] for _, _, row in trials),
            })
    return summary


def run_study(seeds: int, start_seed: int, jobs: int, separations: tuple[int, ...]) -> dict:
    if seeds < 1 or start_seed < 0 or jobs < 1:
        raise ValueError("Use positive seed and job counts and a nonnegative starting seed")
    cases = [
        EvidenceTrial(separation, seed, external, direction)
        for separation in separations for seed in range(start_seed, start_seed + seeds)
        for external in (False, True) for direction in (-1, 1)
    ]
    if jobs == 1:
        rows = [run_trial(case) for case in cases]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(run_trial, cases))
    return {
        "study": "split_evidence_fixture", "size": SIZE, "seeds": seeds,
        "start_seed": start_seed, "attempt_ticks": ATTEMPTS, "sensor_accuracy": SENSOR_ACCURACY,
        "summary": summarize(rows, separations), "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--separation", type=int, choices=DISTANCES, nargs="+", default=(4, 28))
    args = parser.parse_args()
    if min(args.seeds, args.jobs) < 1 or args.start_seed < 0:
        parser.error("use positive seed and job counts and a nonnegative starting seed")
    separations = tuple(dict.fromkeys(args.separation))
    print(json.dumps(run_study(args.seeds, args.start_seed, args.jobs, separations), indent=2))


if __name__ == "__main__":
    main()
