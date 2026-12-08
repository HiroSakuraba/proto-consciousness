"""Compare matched directed diagnostic traffic on 128-node networks."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, replace
from statistics import mean

import numpy as np

from .stage_d import CAUSES, commit_label, learn_scripted
from .two_organisms import CORRECT, WRONG, Observation, Organism, score, sample_incidents


REGIONS = 8
REGION_SIZE = 16
SIZE = REGIONS * REGION_SIZE
PORTS = (0, 1, 8, 9)
LOCAL = "Four links, local"
REGULAR = "Four links, shortcuts"
SINGLE_RELAY = "One relay per region"
SPLIT_RELAY = "Two relays per region"
DEFAULT_DEADLINE = 8
DEFAULT_BUDGET = 24

Edge = tuple[int, int]


def ring_links(size: int) -> set[Edge]:
    return {
        tuple(sorted((node, (node + offset) % size)))
        for node in range(size)
        for offset in (1, 2)
    }


def regional_links() -> set[Edge]:
    return {
        tuple(sorted((region, (region + offset) % REGIONS)))
        for region in range(REGIONS)
        for offset in (1, 3)
    }


def networks() -> dict[str, set[Edge]]:
    """Keep the internal and inter-region link counts matched for shortcut layouts."""
    internal = ring_links(REGION_SIZE) - {(0, 1), (8, 9)}
    within_regions = {
        (region * REGION_SIZE + left, region * REGION_SIZE + right)
        for region in range(REGIONS)
        for left, right in internal
    }
    regions = regional_links()
    neighbors = [
        sorted(b if a == region else a for a, b in regions if region in (a, b))
        for region in range(REGIONS)
    ]
    layouts = {LOCAL: ring_links(SIZE)}
    for label, ports in (
        (REGULAR, PORTS),
        (SINGLE_RELAY, (0, 0, 0, 0)),
        (SPLIT_RELAY, (0, 8, 0, 8)),
    ):
        shortcuts = {
            (
                left * REGION_SIZE + ports[neighbors[left].index(right)],
                right * REGION_SIZE + ports[neighbors[right].index(left)],
            )
            for left, right in regions
        }
        layouts[label] = within_regions | shortcuts
    return layouts


def next_hops(links: set[Edge], *, failed_node: int | None = None) -> list[list[int | None]]:
    """Build fixed shortest-path forwarding tables, omitting a failed node."""
    neighbors: list[list[int]] = [[] for _ in range(SIZE)]
    for left, right in sorted(links):
        if failed_node not in (left, right):
            neighbors[left].append(right)
            neighbors[right].append(left)

    tables = []
    for destination in range(SIZE):
        row: list[int | None] = [None] * SIZE
        if destination != failed_node:
            row[destination] = destination
            queue = deque([destination])
            while queue:
                toward = queue.popleft()
                for node in neighbors[toward]:
                    if row[node] is None:
                        row[node] = toward
                        queue.append(node)
        tables.append(row)
    return tables


@dataclass(frozen=True)
class Delivery:
    observations: tuple[Observation, ...]
    report_hops: int


def deliver(
    observations: tuple[Observation, ...],
    destination: int,
    route: list[int | None],
    deadline: int,
    budget: int,
) -> Delivery:
    """Use at most one report per directed link per tick and charge every hop."""
    delivered = [obs for obs in observations if obs.origin == destination]
    waiting = [(obs, obs.origin) for obs in observations if obs.origin != destination]
    report_hops = 0
    for _ in range(deadline):
        if not waiting or report_hops == budget:
            break
        used: set[Edge] = set()
        pending = []
        for obs, current in waiting:
            onward = route[current]
            if onward is None:
                continue
            link = current, onward
            if report_hops == budget or link in used:
                pending.append((obs, current))
                continue
            used.add(link)
            report_hops += 1
            if onward == destination:
                delivered.append(obs)
            else:
                pending.append((obs, onward))
        waiting = pending
    return Delivery(tuple(delivered), report_hops)


@dataclass(frozen=True)
class Incident:
    cause: str
    destination: int
    observations: tuple[Observation, ...]

    def touches_region(self, region: int) -> bool:
        return self.destination // REGION_SIZE == region or any(
            obs.origin // REGION_SIZE == region for obs in self.observations
        )


def sample_workload(cases_per_cause: int, seed: int) -> list[Incident]:
    causes, readings = sample_incidents(cases_per_cause, np.random.default_rng(seed))
    placement = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    sites = [offset for offset in range(REGION_SIZE) if offset not in PORTS]
    incidents = []
    for cause, pair in zip(causes, readings, strict=True):
        region = int(placement.integers(REGIONS))
        destination = region * REGION_SIZE + int(placement.choice(sites))
        far_regions = tuple((region + offset) % REGIONS for offset in (3, 4, 5))
        source_regions = placement.choice(far_regions, size=2, replace=False)
        packet = [
            replace(obs, origin=int(source_region) * REGION_SIZE + int(site))
            for source_region, site, probe_readings in zip(
                source_regions, placement.choice(sites, size=2), pair, strict=True
            )
            for obs in probe_readings
        ]
        placement.shuffle(packet)
        incidents.append(Incident(cause, destination, tuple(packet)))
    return incidents


@dataclass(frozen=True)
class Outcome:
    diagnosis: int
    complete: bool
    report_hops: int


def compare(
    incidents: list[Incident],
    deadline: int,
    budget: int,
    failed_node: int | None = None,
) -> dict[str, list[Outcome]]:
    table = learn_scripted()
    results = {}
    for name, links in networks().items():
        routes = next_hops(links, failed_node=failed_node)
        rows = []
        for incident in incidents:
            transit = deliver(
                incident.observations,
                incident.destination,
                routes[incident.destination],
                deadline,
                budget,
            )
            receiver = Organism(incident.observations[0].incident, table)
            for obs in transit.observations:
                receiver.observe(obs)
            label = commit_label(receiver.posterior, CAUSES)
            rows.append(
                Outcome(
                    score(label, incident.cause),
                    len(transit.observations) == len(incident.observations),
                    transit.report_hops,
                )
            )
        results[name] = rows
    return results


def summarize(rows: list[Outcome]) -> tuple[float, float, float, float]:
    return (
        mean(row.diagnosis == CORRECT for row in rows),
        mean(row.diagnosis == WRONG for row in rows),
        mean(row.complete for row in rows),
        mean(row.report_hops for row in rows),
    )


def print_results(results: dict[str, list[Outcome]]) -> None:
    print(f"{'Layout':<26} {'Correct':>8} {'Wrong':>8} {'All four':>9} {'Report-hops':>12}")
    for name, rows in results.items():
        correct, wrong, complete, traffic = summarize(rows)
        print(f"{name:<26} {correct:8.2%} {wrong:8.2%} {complete:9.2%} {traffic:12.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-per-cause", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--deadline", type=int, default=DEFAULT_DEADLINE)
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--failed-region", type=int, choices=range(REGIONS), default=0)
    args = parser.parse_args()
    if min(args.cases_per_cause, args.deadline, args.budget) < 1:
        parser.error("cases per cause, deadline, and budget must be positive")

    incidents = sample_workload(args.cases_per_cause, args.seed)
    failed_node = args.failed_region * REGION_SIZE
    healthy = compare(incidents, args.deadline, args.budget)
    failed = compare(incidents, args.deadline, args.budget, failed_node=failed_node)
    print(
        f"{SIZE} nodes, {2 * SIZE} healthy links, {len(incidents):,} paired incidents, seed {args.seed}, "
        f"deadline {args.deadline}, cap {args.budget} report-hops"
    )
    print("\nHealthy networks")
    print_results(healthy)
    print(f"\nSame site removed from each layout (node {failed_node})")
    print_results(failed)
    touched = [i for i, trial in enumerate(incidents) if trial.touches_region(args.failed_region)]
    if touched:
        print(f"\n{len(touched):,} incidents with an endpoint in the affected region")
        print_results({name: [rows[i] for i in touched] for name, rows in failed.items()})


if __name__ == "__main__":
    main()
