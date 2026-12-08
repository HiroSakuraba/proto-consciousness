"""Grow a diagnostic relay network and score held-out communication tradeoffs."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import json
from random import Random
from statistics import median

import numpy as np

from .adaptive_relay import (
    WIRE_ALLOWANCE,
    Adaptation,
    Delivery,
    Edge,
    Network,
    distance,
    edge,
    route_incident,
    seed_ring,
)
from .regional_relay import REGIONS, regional_links, ring_links
from .stage_d import CAUSES, LikelihoodTable, commit_label, learn_scripted
from .two_organisms import CORRECT, WRONG, Observation, Organism, sample_incidents, score

SIZES = (32, 128, 256, 512)
UPKEEP_RATES = (0.20, 0.50, 1.00)
EVAL_DEADLINE = 12
EVAL_HOPS = 56
EVAL_COST = 1_200
TRAIN_DEADLINE = 18
TRAIN_HOPS = 100
TRAIN_COST = 2_400


@dataclass(frozen=True)
class Incident:
    cause: str
    destination: int
    observations: tuple[Observation, ...]

    @property
    def endpoints(self) -> set[int]:
        return {self.destination, *(obs.origin for obs in self.observations)}


def workload(size: int, per_cause: int, seed: int, *, shifted: bool) -> list[Incident]:
    causes, probes = sample_incidents(per_cause, np.random.default_rng(seed))
    places = np.random.default_rng(np.random.SeedSequence([seed, 17]))
    bins = (
        tuple(range(1, 9)),
        tuple(range(9, min(24, size // 2) + 1)),
        tuple(range(size // 4, size // 2 + 1)),
    )
    incidents = []
    for index, (cause, pair) in enumerate(zip(causes, probes, strict=True)):
        # Training places all decision sites in the first half. Held-out
        # incidents move the decision sites and concentrate more demand far away.
        start = size // 2 if shifted else 0
        destination = int(places.integers(start, start + size // 2))
        weights = (0, 0, 1, 2, 2) if shifted else (0, 0, 0, 1, 2)
        separation = bins[weights[index % len(weights)]]
        left = (destination - int(places.choice(separation))) % size
        right = (destination + int(places.choice(separation))) % size
        packet = [
            replace(obs, origin=origin)
            for origin, readings in zip((left, right), pair, strict=True)
            for obs in readings
        ]
        places.shuffle(packet)
        incidents.append(Incident(cause, destination, tuple(packet)))
    return incidents


def fixed_relays(size: int) -> set[Edge]:
    """PR #3's two-relay design at 128, with the same regional pattern at other sizes."""
    region_size = size // REGIONS
    half = region_size // 2
    internal = ring_links(region_size) - {(0, 1), (half, half + 1)}
    links = {
        (region * region_size + a, region * region_size + b)
        for region in range(REGIONS)
        for a, b in internal
    }
    external = regional_links()
    neighbors = [
        sorted(b if a == region else a for a, b in external if region in (a, b))
        for region in range(REGIONS)
    ]
    ports = (0, half, 0, half)
    for a, b in external:
        links.add((
            a * region_size + ports[neighbors[a].index(b)],
            b * region_size + ports[neighbors[b].index(a)],
        ))
    return links


def randomized_links(size: int, learned: set[Edge], seed: int) -> set[Edge]:
    """Keep the surviving seed links, length multiset, and endpoint allowance."""
    rng = np.random.default_rng(seed)
    retained = learned & seed_ring(size)
    counts = Counter(distance(size, a, b) for a, b in learned - retained)
    eligible = {
        length: sorted({edge(a, (a + length) % size) for a in range(size)} - retained)
        for length in counts
    }
    original_wire = Network(size, retained)
    initial_allowance = [WIRE_ALLOWANCE - original_wire.wire_at(a) for a in range(size)]
    for _ in range(32):
        shuffled = set(retained)
        remaining = initial_allowance.copy()
        for length, count in sorted(counts.items(), reverse=True):
            for index in rng.permutation(len(eligible[length])):
                a, b = eligible[length][int(index)]
                if min(remaining[a], remaining[b]) < length:
                    continue
                shuffled.add((a, b))
                remaining[a] -= length
                remaining[b] -= length
                count -= 1
                if count == 0:
                    break
            if count:
                break
        if len(shuffled) == len(learned):
            return shuffled
    raise RuntimeError("No cost-matched random layout found within 32 attempts")


def train(
    network_size: int,
    seed: int,
    upkeep: float,
    *,
    allow_seed_expiry: bool,
    epochs: int,
    explore: bool = False,
    guard_retirement: bool = False,
) -> Adaptation:
    network = Network(network_size, seed_ring(network_size))
    adaptation = Adaptation(
        network, upkeep, allow_seed_expiry, explore=explore,
        guard_retirement=guard_retirement, exploration_rng=Random(seed + 7079),
    )
    per_cause = max(32, network_size // len(CAUSES))
    for epoch in range(epochs):
        incidents = workload(network_size, per_cause, seed + epoch, shifted=False)
        deliveries = [
            route_incident(
                network,
                incident.destination,
                incident.observations,
                deadline=TRAIN_DEADLINE,
                hop_budget=TRAIN_HOPS,
                cost_budget=TRAIN_COST,
            )
            for incident in incidents
        ]
        adaptation.update(deliveries, epoch)
    return adaptation


@dataclass(frozen=True)
class TrialSummary:
    incidents: int
    correct: int
    wrong: int
    complete: int
    hops: int
    cost: int
    failed_attempts: int
    backtracks: int
    acknowledgment_hops: int
    interrupted: int
    repairs: tuple[int, ...]

    @property
    def accuracy(self) -> float:
        return self.correct / self.incidents

    @property
    def wrong_rate(self) -> float:
        return self.wrong / self.incidents


def diagnose(incident: Incident, delivery: Delivery, table: LikelihoodTable) -> int:
    receiver = Organism(incident.observations[0].incident, table)
    for obs in delivery.observations:
        receiver.observe(obs)
    return score(commit_label(receiver.posterior, CAUSES), incident.cause)


def evaluate(
    size: int,
    links: set[Edge],
    incidents: list[Incident],
    *,
    failure: int | None,
    route_memory: bool = False,
) -> tuple[TrialSummary, Counter[int]]:
    network = Network(size, links, failed=failure, use_route_memory=route_memory)
    table = learn_scripted()
    forwarded: Counter[int] = Counter()
    outcomes: Counter[int] = Counter()
    hops = cost = failed_attempts = backtracks = acknowledgment_hops = complete = interrupted = 0
    repairs = []
    for incident in incidents:
        delivery = route_incident(
            network,
            incident.destination,
            incident.observations,
            deadline=EVAL_DEADLINE,
            hop_budget=EVAL_HOPS,
            cost_budget=EVAL_COST,
        )
        outcomes[diagnose(incident, delivery, table)] += 1
        complete += len(delivery.observations) == len(incident.observations)
        hops += delivery.traffic.hops
        cost += delivery.traffic.cost
        failed_attempts += delivery.traffic.failures
        backtracks += delivery.traffic.backtracks
        acknowledgment_hops += delivery.traffic.acknowledgments
        interrupted += delivery.interrupted
        repairs.extend(delivery.repair_ticks)
        for path in delivery.acknowledged:
            forwarded.update(path[1:-1])
    return TrialSummary(
        len(incidents), outcomes[CORRECT], outcomes[WRONG], complete, hops, cost,
        failed_attempts, backtracks, acknowledgment_hops, interrupted, tuple(repairs),
    ), forwarded


@dataclass
class Result:
    layout: str
    links: int
    wire: int
    max_degree: int
    isolates: int
    busiest: int
    normal: TrialSummary
    shifted: TrialSummary
    random_failure: TrialSummary
    relay_failure: TrialSummary
    adaptation: dict[str, int | float] | None

    def objectives(self) -> tuple[float, ...]:
        fault_runs = self.random_failure, self.relay_failure
        return (
            -self.shifted.accuracy,
            -min(run.accuracy for run in fault_runs),
            max(run.wrong_rate for run in (self.shifted, *fault_runs)),
            self.wire,
            self.shifted.cost / self.shifted.incidents,
        )


def pareto(results: list[Result]) -> list[str]:
    """Lower objective values are better. Different objectives stay separate."""
    nondominated = []
    for result in results:
        point = result.objectives()
        if not any(
            all(f <= g for f, g in zip(other.objectives(), point, strict=True))
            and other.objectives() != point
            for other in results
        ):
            nondominated.append(result.layout)
    return nondominated


@dataclass(frozen=True)
class Layout:
    links: set[Edge]
    adaptation: Adaptation | None = None
    memory_reference: str | None = None


def build_layouts(size: int, seed: int, epochs: int, *, mutation_options: bool) -> dict[str, Layout]:
    layouts = {
        "initial ring": Layout(seed_ring(size)),
        "fixed two relays": Layout(fixed_relays(size)),
    }
    settings = (
        ((0.20, False, False), (0.20, True, False), (0.20, False, True), (0.20, True, True))
        if mutation_options else tuple((rate, False, False) for rate in UPKEEP_RATES)
    )
    for rate, explore, guard in settings:
        for expire_seed in (False, True):
            label = f"{rate:.2f} upkeep / {'expire seed' if expire_seed else 'keep seed'}"
            if explore:
                label += " / scout"
            if guard:
                label += " / guard"
            trained = train(
                size, seed, rate, allow_seed_expiry=expire_seed, epochs=epochs,
                explore=explore, guard_retirement=guard,
            )
            learned = trained.network.links
            layouts[label] = Layout(learned, trained)
            layouts[f"{label} / random wiring"] = Layout(randomized_links(size, learned, seed + 7919))
            if mutation_options and not expire_seed and explore == guard:
                layouts[f"{label} / memory"] = Layout(learned, trained, memory_reference=label)
    return layouts


def experiment(
    size: int, seed: int, epochs: int, holdout_per_cause: int, *, mutation_options: bool = False
) -> list[Result]:
    layouts = build_layouts(size, seed, epochs, mutation_options=mutation_options)
    normal = workload(size, holdout_per_cause, seed + 10_000, shifted=False)
    shifted = workload(size, holdout_per_cause, seed + 20_000, shifted=True)
    calibration = workload(size, 16, seed + 30_000, shifted=True)
    busiest = {}
    for label, layout in layouts.items():
        if layout.memory_reference is not None:
            busiest[label] = busiest[layout.memory_reference]
            continue
        _, load = evaluate(size, layout.links, calibration, failure=None)
        degrees = [len(adjacent) for adjacent in Network(size, layout.links).neighbors]
        busiest[label] = max(range(size), key=lambda node: (load[node], degrees[node], -node))

    random_candidates = sorted(set(range(size)) - set(busiest.values()))
    random_node = int(np.random.default_rng(seed + 40_000).choice(random_candidates))
    excluded = {random_node, *busiest.values()}
    # Keep endpoint survival from leaking advantages into the routing comparison.
    matched = [incident for incident in shifted if incident.endpoints.isdisjoint(excluded)]
    if not matched:
        raise ValueError("No common fault trials. Increase the holdout size.")
    results = []
    for label, layout in layouts.items():
        links = layout.links
        trained = layout.adaptation
        memory = layout.memory_reference is not None
        network = Network(size, links)
        # Compare the paired healthy and failed outcomes on the same surviving
        # endpoints; normal (pre-shift) results use their separate holdout.
        normal_score, _ = evaluate(size, links, normal, failure=None, route_memory=memory)
        shifted_score, _ = evaluate(size, links, matched, failure=None, route_memory=memory)
        random_score, _ = evaluate(size, links, matched, failure=random_node, route_memory=memory)
        relay_score, _ = evaluate(size, links, matched, failure=busiest[label], route_memory=memory)
        accounting = None if trained is None else {
            "training_hops": trained.training_traffic,
            "training_forward_cost": trained.training_cost,
            "handshake_hops": trained.handshake_hops,
            "handshake_cost": trained.handshake_cost,
            "maintenance_cost": trained.maintenance_cost,
            "built_wire": trained.built_wire,
            "seed_links_retired": trained.seed_links_retired,
            "shortcuts_built": trained.shortcuts_built,
            "shortcuts_retired": trained.shortcuts_retired,
            "beacon_hops": trained.beacon_hops,
            "beacon_cost": trained.beacon_cost,
            "scout_trials": trained.scout_trials,
            "audit_hops": trained.audit_hops,
            "audit_cost": trained.audit_cost,
            "retirements_deferred": trained.retirements_deferred,
        }
        results.append(Result(
            label, len(links), network.wire,
            max(map(len, network.neighbors)), network.neighbors.count(set()),
            busiest[label], normal_score, shifted_score, random_score, relay_score, accounting,
        ))
    return results


def print_results(results: list[Result]) -> None:
    print(
        f"{'Layout':<41} {'Links':>5} {'Wire':>6} {'Normal':>7} {'Shift':>7} "
        f"{'Random':>7} {'Relay':>7} {'Wrong*':>7} {'Cost':>7} {'Repair**':>12}"
    )
    for r in results:
        disrupted = r.relay_failure
        recovery = f"{len(disrupted.repairs)}/{disrupted.interrupted}"
        if disrupted.repairs:
            recovery += f" @ {median(disrupted.repairs):g}"
        print(
            f"{r.layout:<41} {r.links:5d} {r.wire:6d} {r.normal.accuracy:7.1%} "
            f"{r.shifted.accuracy:7.1%} {r.random_failure.accuracy:7.1%} "
            f"{disrupted.accuracy:7.1%} {r.objectives()[2]:7.1%} "
            f"{r.shifted.cost / r.shifted.incidents:7.1f} {recovery:>12}"
        )
    print("* Highest wrong-diagnosis rate across shifted and both fault conditions.")
    print("** Recovered / directly interrupted reports after relay failure, at median ticks.")
    print("Nondominated layouts:", "; ".join(pareto(results)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=SIZES, default=32)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--holdout-per-cause", type=int, default=128)
    parser.add_argument(
        "--mutation-options", action="store_true",
        help="Compare scouting, guarded retirement, and fixed-topology route memory at 0.20 upkeep.",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.holdout_per_cause) < 1:
        parser.error("epochs and holdout size must be positive")
    results = experiment(
        args.size, args.seed, args.epochs, args.holdout_per_cause,
        mutation_options=args.mutation_options,
    )
    if args.json:
        print(json.dumps({
            "size": args.size,
            "seed": args.seed,
            "mutation_options": args.mutation_options,
            "results": [asdict(r) for r in results],
            "pareto": pareto(results),
        }))
    else:
        print(f"{args.size} diagnostic nodes, seed {args.seed}, {args.epochs} training epochs")
        print_results(results)


if __name__ == "__main__":
    main()
