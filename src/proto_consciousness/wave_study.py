"""Matched rhythmic preparation schedules in an isolated receiving tissue."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
from random import Random
from statistics import mean
import sys

from .front_study import (
    ANNOUNCED_LOAD, EXERCISE_LOAD, STRESS_TICKS, Front, SheetNetwork, SheetTissue,
    affected_sites, fronts, sheet_links,
)
from .tissue import NODE_ALARM, PREPARE_COST, Metabolism, Physiology
from .vesicles import DemandNotice, IntakeRule, VesicleChannel

PERIOD = 4
SIGNAL_RADIUS = 9
GRACE = 1
SAMPLE_COST = 0.012
RELAY_COST = 0.006
SIZES = (512, 1024)
ARMS = ("traveling", "synchronous", "shuffled", "reverse", "silent")


@dataclass(frozen=True)
class Neighborhood:
    nodes: tuple[int, ...]
    hops: dict[int, int]
    parent: dict[int, int]


def neighborhood(contacts: list[list[int]], origin: int) -> Neighborhood:
    """The warning can reach a neighbor in one tick, within its fixed radius."""
    hops = {origin: 0}
    parent = {}
    pending = deque([origin])
    while pending:
        node = pending.popleft()
        if hops[node] == SIGNAL_RADIUS:
            continue
        for other in contacts[node]:
            if other in hops:
                continue
            hops[other] = hops[node] + 1
            parent[other] = node
            pending.append(other)
    return Neighborhood(tuple(sorted(hops)), hops, parent)


@dataclass
class PhasePattern:
    phases: dict[int, int]
    relay_from: dict[int, int]

    def step(self) -> None:
        previous = self.phases
        self.phases = {
            node: previous[self.relay_from[node]] if node in self.relay_from else (phase + 1) % PERIOD
            for node, phase in previous.items()
        }


def phase_pattern(
    area: Neighborhood, arm: str, origin: int, first_open: int, tick: int, seed: int,
) -> PhasePattern:
    offsets = {node: area.hops[node] % PERIOD for node in area.nodes}
    relay_from = {}
    if arm == "traveling":
        relay_from = area.parent
    elif arm == "reverse":
        offsets = {node: -offset for node, offset in offsets.items()}
        # Reverse waves have independent clocks on the outer rim. Interior
        # phase follows a physically adjacent node one hop farther out.
        for child, parent in area.parent.items():
            relay_from.setdefault(parent, child)
    elif arm == "synchronous" or arm == "silent":
        offsets = dict.fromkeys(area.nodes, 0)
    elif arm == "shuffled":
        nodes = [node for node in area.nodes if node != origin]
        shuffled = [offsets[node] for node in nodes]
        Random(seed + 173109).shuffle(shuffled)
        offsets.update(zip(nodes, shuffled, strict=True))
    else:
        raise ValueError(f"Unknown phase pattern: {arm}")
    return PhasePattern({node: (tick - first_open - offset) % PERIOD for node, offset in offsets.items()}, relay_from)


def run_trial(
    size: int, case: Front, arm: str, speed: int, reference: list[float] | None = None,
    *, preparation_cap: int | None = None,
) -> tuple[dict, list[float]]:
    body = SheetTissue(
        SheetNetwork(size, sheet_links(size)), 1, False, physiology=Physiology(metabolism=Metabolism()),
        site=case.center, witness=case.source, channel=VesicleChannel(case.seed), intake=IntakeRule(),
    )
    area = neighborhood(body.baseline_contacts, case.center)
    scheduled = affected_sites(size, case)
    true_onset = {node: case.lead + (due - case.lead) // speed for node, due in scheduled.items()}
    last_needed = case.lead + SIGNAL_RADIUS + max(STRESS_TICKS - 1, GRACE + PERIOD - 1)
    cycles = (last_needed + PERIOD - 1) // PERIOD
    ticks = cycles * PERIOD
    # Buy the same sensing opportunities and oscillator budget at the start.
    # Actual preparation and energy sharing are budgeted independently.
    for node in area.nodes:
        relay_cost = RELAY_COST if node != case.center else 0.0
        if not body.pay_at(node, cycles * SAMPLE_COST + relay_cost):
            raise RuntimeError("The matched oscillator budget exceeded a cell's starting reserve")
    sample_energy = len(area.nodes) * cycles * SAMPLE_COST
    relay_energy = (len(area.nodes) - 1) * RELAY_COST

    token = None
    if arm != "silent":
        token = body.channel.release(
            body, case.source, case.center, ("warning", "inlet_and_work"), 0.0,
            notice=DemandNotice(ANNOUNCED_LOAD, case.lead),
        )
    phase = phase_pattern(area, arm, case.center, case.lead - 1, 0, case.seed)
    priority = list(area.nodes)
    if preparation_cap is not None:
        # Equal ranking in all arms resolves simultaneous requests without
        # selecting cells by their row or proximity to the warning source.
        Random(case.seed + 57569).shuffle(priority)
    received_tick = None
    active_now = set()
    reactive = set()
    prepared_ever = set()
    warning_ticks = 0
    last_ready = None
    distressed = set()
    distress_ticks = 0
    unserved = demand = 0.0
    samples = 0
    warning_samples = 0
    reserve_means = []
    for tick in range(1, ticks + 1):
        body.stressed = {
            node for node, start in true_onset.items()
            if case.occurs and start <= tick < start + STRESS_TICKS
        }
        for node in tuple(reactive):
            if tick >= true_onset[node] + STRESS_TICKS:
                reactive.remove(node)
                if node not in active_now:
                    body.prepared.discard(node)
        # Same local reactive policy in all arms, including the silent reference.
        for node in sorted(body.stressed):
            demand += EXERCISE_LOAD
            unserved += body.apply_load(node, EXERCISE_LOAD)
            if node not in body.prepared and body.node_reserves[node] <= NODE_ALARM + 0.4:
                if body.pay_at(node, PREPARE_COST):
                    reactive.add(node)
                    body.prepared.add(node)

        body.advance()
        phase.step()
        open_nodes = [node for node in priority if phase.phases[node] == 0]
        samples += len(open_nodes)
        if token is not None and body.channel.received.pop(token, None) is not None:
            received_tick = tick

        # Warning relay is held constant across timing arms. A node can use it
        # only after one tick per physical hop from the receiver. The phase
        # gate controls when it samples its own reserve and changes its plan.
        if received_tick is not None:
            for node in open_nodes:
                hops = area.hops[node]
                if tick < received_tick + hops:
                    continue
                warning_samples += 1
                predicted_onset = case.lead + hops
                if node in active_now:
                    absent = tick >= predicted_onset + GRACE and node not in body.stressed
                    if absent or tick >= predicted_onset + STRESS_TICKS:
                        active_now.remove(node)
                        if node not in reactive:
                            body.prepared.discard(node)
                elif (
                    node not in body.prepared and node not in prepared_ever and tick < predicted_onset
                    and (preparation_cap is None or len(prepared_ever) < preparation_cap)
                    and body.prepare(node, ANNOUNCED_LOAD, predicted_onset - tick)
                ):
                    active_now.add(node)
                    prepared_ever.add(node)
        if active_now:
            warning_ticks += len(active_now)
            last_ready = tick
        distress = {node for node in body.stressed if body.node_reserves[node] < NODE_ALARM}
        distressed.update(distress)
        distress_ticks += len(distress)
        reserve_means.append(mean(body.node_reserves[node] for node in area.nodes))

    if reference is None:
        debt = 0.0
    else:
        debt = max(max(0.0, baseline - actual) for baseline, actual in zip(reference, reserve_means, strict=True))
    return {
        "speed": speed, "sent": token is not None, "opened": received_tick is not None,
        "affected_cells": len(true_onset) if case.occurs else 0,
        "distressed_cells": len(distressed), "distress_cell_ticks": distress_ticks,
        "work_due": demand, "work_unserved": unserved,
        "prepared_cells": len(prepared_ever), "warning_prepared_cell_ticks": warning_ticks,
        "ticks_to_clear_after_expected_onset": (
            max(0, last_ready + 1 - case.lead) if last_ready is not None else 0
        ),
        "peak_reserve_deficit_vs_silent": debt, "model_samples": samples, "warning_samples": warning_samples,
        "allocated_samples": len(area.nodes) * cycles, "prepaid_rhythm_energy": sample_energy,
        "prepaid_relay_energy": relay_energy, "active_warning_cells_at_end": len(active_now),
        "remaining_source": body.source, "energy_error": body.energy_error,
    }, reserve_means


def summarize(rows: list[dict], *, sham: bool = False) -> dict:
    if not rows:
        return {"trials": 0}
    common = {
        "trials": len(rows), "opened_rate": mean(row["opened"] for row in rows),
        "mean_prepared_cells": mean(row["prepared_cells"] for row in rows),
        "mean_warning_prepared_cell_ticks": mean(row["warning_prepared_cell_ticks"] for row in rows),
        "mean_rhythm_samples_used": mean(row["model_samples"] for row in rows),
        "mean_warning_samples": mean(row["warning_samples"] for row in rows),
        "mean_paid_samples_allocated": mean(row["allocated_samples"] for row in rows),
        "mean_prepaid_rhythm_energy": mean(row["prepaid_rhythm_energy"] for row in rows),
        "mean_prepaid_relay_energy": mean(row["prepaid_relay_energy"] for row in rows),
        "min_source_remaining": min(row["remaining_source"] for row in rows),
        "max_energy_error": max(row["energy_error"] for row in rows),
    }
    if sham:
        common.update(
            mean_ticks_to_clear=mean(row["ticks_to_clear_after_expected_onset"] for row in rows),
            mean_peak_reserve_deficit_vs_silent=mean(row["peak_reserve_deficit_vs_silent"] for row in rows),
        )
    else:
        common.update(
            fraction_exposed_distressed=sum(row["distressed_cells"] for row in rows)
            / sum(row["affected_cells"] for row in rows),
            mean_distress_cell_ticks=mean(row["distress_cell_ticks"] for row in rows),
            fraction_work_unserved=sum(row["work_unserved"] for row in rows)
            / sum(row["work_due"] for row in rows),
        )
    return common


def seed_trials(seed: int, size: int, repeats: int, preparation_cap: int | None) -> list[dict]:
    rows = []
    for case in fronts(size, seed, repeats):
        for speed in ((1, 2) if case.occurs else (1,)):
            baseline, reference = run_trial(size, case, "silent", speed)
            results = {"silent": baseline}
            for arm in ARMS:
                if arm != "silent":
                    results[arm], _ = run_trial(size, case, arm, speed, reference, preparation_cap=preparation_cap)
            rows.append({"case": asdict(case), "speed": speed, "arms": results})
    print(f"Completed rhythm comparison, seed {seed}, {len(rows)} matched trials", file=sys.stderr, flush=True)
    return rows


def conditions(rows: list[dict], preparation_cap: int | None = None) -> dict:
    groups = {
        "matched_front": [row for row in rows if row["case"]["occurs"] and row["speed"] == 1],
        "faster_front": [row for row in rows if row["case"]["occurs"] and row["speed"] == 2],
        "false_warning": [row for row in rows if not row["case"]["occurs"]],
    }
    # Equal exposure subsets for every rhythmic policy. The silent arm is
    # evaluated on the same cases even though it has no packet to open.
    groups.update({f"{name}_opened": [row for row in cases if row["arms"]["traveling"]["opened"]]
                   for name, cases in tuple(groups.items())})
    if preparation_cap is not None:
        groups.update({
            f"{name}_full_cap": [row for row in cases if all(
                row["arms"][arm]["prepared_cells"] == preparation_cap for arm in ARMS if arm != "silent"
            )] for name, cases in tuple(groups.items()) if name.endswith("_opened")
        })
    return {
        name: {arm: summarize([row["arms"][arm] for row in cases], sham=name.startswith("false_warning"))
               for arm in ARMS}
        for name, cases in groups.items()
    }


def experiment(size: int, seeds: int, repeats: int, jobs: int = 1, *, preparation_cap: int | None = None) -> dict:
    if size not in SIZES or min(seeds, jobs) < 1 or repeats < 4:
        raise ValueError("Use 512 or 1024 nodes, positive workers and seeds, and at least four repetitions")
    if preparation_cap is not None and preparation_cap < 1:
        raise ValueError("The preparation cap must be positive")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(seed_trials, seed, size, repeats, preparation_cap): seed for seed in range(seeds)}
        by_seed = {futures[task]: task.result() for task in as_completed(futures)}
    all_rows = [row for seed in range(seeds) for row in by_seed[seed]]
    config = {"size": size, "seeds": seeds, "repeats": repeats, "period": PERIOD,
              "signal_radius": SIGNAL_RADIUS, "sample_cost": SAMPLE_COST, "relay_cost": RELAY_COST,
              "grace_ticks": GRACE}
    if preparation_cap is not None:
        config["preparation_cap"] = preparation_cap
    return {
        "config": config,
        "conditions": conditions(all_rows, preparation_cap),
        "seed_summaries": [{"seed": seed, "conditions": conditions(by_seed[seed], preparation_cap)}
                           for seed in range(seeds)],
        "trials": [{"seed": seed, **row} for seed in range(seeds) for row in by_seed[seed]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=SIZES, default=1024)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--preparation-cap", type=int, help="maximum paid warning preparations per scenario")
    args = parser.parse_args()
    print(json.dumps(experiment(args.size, args.seeds, args.cases, args.jobs,
                               preparation_cap=args.preparation_cap), indent=2))


if __name__ == "__main__":
    main()
