"""A spreading shortage in two adjacent, physically disconnected tissue sheets."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import lru_cache
import json
from random import Random
from statistics import mean
import sys

from .adaptive_relay import Network
from .embodied_study import region
from .tissue import NODE_ALARM, PREPARE_COST, Metabolism, Physiology
from .vesicles import DemandNotice, IntakeRule, VesicleChannel, VesicleTissue

WIDTH = 32
RADII = (2, 5, 9)
SPANS = (4, 8, 12)
LEADS = (6, 9)
STRESS_TICKS = 7
EXERCISE_LOAD = 0.20
INFLOW_FRACTION = 0.15
# The alert estimates the extra work and the expected loss of food intake.
ANNOUNCED_LOAD = STRESS_TICKS * (EXERCISE_LOAD + (1.0 - INFLOW_FRACTION) * 2.3 / 16)
ARMS = {
    "local_no_production": (False, False, None),
    "local_production": (True, False, None),
    "parcel_forecast": (True, True, IntakeRule()),
    "parcel_affordable": (True, True, None),
}


def sheet_distance(a: int, b: int) -> int:
    ay, ax = divmod(a, WIDTH)
    by, bx = divmod(b, WIDTH)
    return abs(ay - by) + abs(ax - bx)


@lru_cache
def sheet_links(size: int) -> frozenset[tuple[int, int]]:
    return frozenset(
        (node, target)
        for node in range(size)
        for target in (node + 1, node + WIDTH)
        if target < size and (target != node + 1 or target % WIDTH != 0)
        and region(node, size) == region(target, size)
    )


class SheetNetwork(Network):
    def distance(self, a: int, b: int) -> int:
        return sheet_distance(a, b)


@dataclass
class SheetTissue(VesicleTissue):
    stressed: set[int] = field(default_factory=set, init=False)

    def _redistribute_starting_energy(self) -> None:
        """Keep the center and warning source at the same reserve as their neighbors."""

    def structural_links(self) -> frozenset[tuple[int, int]]:
        return sheet_links(self.network.size)

    def gift_goal(self, node: int) -> float:
        return NODE_ALARM + ANNOUNCED_LOAD if node in self.prepared else 1.25

    def ambient_inflow(self, node: int, patch: int) -> float:
        available = super().ambient_inflow(node, patch)
        return available * INFLOW_FRACTION if node in self.stressed else available


@dataclass(frozen=True)
class Front:
    center: int
    source: int
    radius: int
    span: int
    lead: int
    seed: int
    occurs: bool


def affected_sites(size: int, front: Front) -> dict[int, int]:
    half = size // 2
    return {
        node: front.lead + sheet_distance(node, front.center)
        for node in range(half, size)
        if sheet_distance(node, front.center) <= front.radius
    }


def fronts(size: int, seed: int, repeats: int) -> list[Front]:
    rng = Random(seed * 123877 + 41)
    cases = []
    center_row = (size // 2) // WIDTH + 1
    for radius in RADII:
        for span in SPANS:
            for lead in LEADS:
                for index in range(repeats):
                    center = center_row * WIDTH + rng.randrange(radius + 1, WIDTH - radius - 1)
                    choices = [
                        node for node in range(size // 2)
                        if sheet_distance(node, center) == span
                    ]
                    source = rng.choice(choices)
                    # The medium uses matched packet draws for each intervention.
                    packet_seed = seed * 100000000 + radius * 1000000 + span * 10000 + lead * 1000 + index
                    cases.append(Front(center, source, radius, span, lead, packet_seed, index % 4 != 0))
    return cases


def run_front(size: int, front: Front, arm: str) -> dict:
    production, packets, intake = ARMS[arm]
    body = SheetTissue(
        SheetNetwork(size, sheet_links(size)), 1, False,
        physiology=Physiology(metabolism=Metabolism() if production else None),
        site=front.center, witness=front.source, channel=VesicleChannel(front.seed), intake=intake,
    )
    sites = affected_sites(size, front)
    end = max(sites.values()) + STRESS_TICKS
    token = None
    if packets:
        token = body.channel.release(
            body, front.source, front.center, ("warning", "inlet_and_work"), 0.0,
            notice=DemandNotice(ANNOUNCED_LOAD, front.lead),
        )
    opened = False
    proactive = False
    preparedness_ticks = 0
    distressed = set()
    unserved = 0.0
    total_load = 0.0
    for tick in range(1, end + 1):
        body.stressed = {
            node for node, onset in sites.items()
            if front.occurs and onset <= tick < onset + STRESS_TICKS
        }
        for node in tuple(body.prepared):
            if tick >= sites[node] + STRESS_TICKS:
                body.prepared.remove(node)
        for node in sorted(body.stressed):
            total_load += EXERCISE_LOAD
            unserved += body.apply_load(node, EXERCISE_LOAD)
            if node not in body.prepared and body.node_reserves[node] <= NODE_ALARM + 0.4:
                if body.pay_at(node, PREPARE_COST):
                    body.prepared.add(node)
        body.advance()
        if token is not None and body.channel.received.pop(token, None) is not None:
            opened = True
            if tick < front.lead:
                proactive = body.prepare(front.center, ANNOUNCED_LOAD, front.lead - tick)
        preparedness_ticks += int(front.center in body.prepared)
        if front.occurs:
            distressed.update(node for node in body.stressed if body.node_reserves[node] < NODE_ALARM)
    return {
        "exposed": len(sites) if front.occurs else 0, "distressed": len(distressed),
        "center_distressed": front.center in distressed,
        "unserved": unserved, "demand": total_load, "opened": opened, "prepared_before_front": proactive,
        "center_prepared_ticks": preparedness_ticks, "sent": token is not None,
        "encountered": bool(body.channel.accepted + body.channel.rejected),
        "source_remaining": body.source, "energy_error": body.energy_error,
    }


def summarize(rows: list[tuple[Front, dict]]) -> dict:
    active = [row for case, row in rows if case.occurs]
    sham = [row for case, row in rows if not case.occurs]
    return {
        "true_trials": len(active), "sham_trials": len(sham),
        "mean_cells_exposed": mean(row["exposed"] for row in active),
        "fraction_exposed_distressed": sum(row["distressed"] for row in active) / sum(row["exposed"] for row in active),
        "center_distress_rate": mean(row["center_distressed"] for row in active),
        "fraction_work_unserved": sum(row["unserved"] for row in active) / sum(row["demand"] for row in active),
        "sent_rate": mean(row["sent"] for row in active),
        "encounter_rate": mean(row["encountered"] for row in active),
        "opened_rate": mean(row["opened"] for row in active),
        "prepared_before_front_rate": mean(row["prepared_before_front"] for row in active),
        "mean_sham_center_prepared_ticks": mean(row["center_prepared_ticks"] for row in sham),
        "min_source_remaining": min(row["source_remaining"] for _, row in rows),
        "max_energy_error": max(row["energy_error"] for _, row in rows),
    }


def run_seed(seed: int, size: int, repeats: int) -> tuple[dict, dict]:
    cases = fronts(size, seed, repeats)
    arms = {arm: [(case, run_front(size, case, arm)) for case in cases] for arm in ARMS}
    print(f"Completed tissue front, {size} nodes, seed {seed}", file=sys.stderr, flush=True)
    return {"seed": seed, "arms": {name: summarize(rows) for name, rows in arms.items()}}, arms


def experiment(sizes: tuple[int, ...], seeds: int, repeats: int, jobs: int = 1) -> dict:
    if min(seeds, jobs) < 1 or repeats < 4 or any(size not in (512, 1024) for size in sizes):
        raise ValueError("Use 512 or 1024 nodes, positive seeds and jobs, and at least four cases per cell")
    seeds_by_size = {size: [] for size in sizes}
    arms_by_size = {size: {arm: [] for arm in ARMS} for size in sizes}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(run_seed, seed, size, repeats): size for size in sizes for seed in range(seeds)}
        for future in as_completed(futures):
            size = futures[future]
            summary, arms = future.result()
            seeds_by_size[size].append(summary)
            for arm, rows in arms.items():
                arms_by_size[size][arm].extend(rows)
    return {
        "config": {"width": WIDTH, "seeds": seeds, "cases_per_cell": repeats, "lead_times": LEADS,
                   "radii": RADII, "distances": SPANS, "stress_ticks": STRESS_TICKS,
                   "extra_work_per_tick": EXERCISE_LOAD, "intake_fraction": INFLOW_FRACTION},
        "studies": {
            str(size): {
                "arms": {arm: summarize(rows) for arm, rows in arms_by_size[size].items()},
                "by_radius": {
                    str(radius): {
                        arm: summarize([(case, row) for case, row in rows if case.radius == radius])
                        for arm, rows in arms_by_size[size].items()
                    } for radius in RADII
                },
                "seeds": sorted(seeds_by_size[size], key=lambda record: record["seed"]),
            } for size in sizes
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(512, 1024), default=1024)
    parser.add_argument("--with-512-control", action="store_true")
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    sizes = tuple(dict.fromkeys((512, args.size))) if args.with_512_control else (args.size,)
    print(json.dumps(experiment(sizes, args.seeds, args.cases, args.jobs), indent=2))


if __name__ == "__main__":
    main()
