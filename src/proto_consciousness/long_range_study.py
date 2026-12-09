"""Measure how far advance warnings can protect a 2,056-cell body."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
import json
from random import Random
from statistics import mean
import sys

from .embodied_study import SIZE as BASE_SIZE
from .emergent_waves import FastBurst, WaveTissue
from .front_study import INFLOW_FRACTION, WIDTH, Front, SheetNetwork, affected_sites, sheet_links
from .inner_screen import InnerScreenWorkspace, PatchProposal
from .light_cone import VIABILITY_GATE
from .tissue import NODE_ALARM, PREPARE_COST, PREPARED_INFLOW, REGION_SIZE, Metabolism, Physiology
from .valence_field import DEFAULT_STRESS_COUPLING
from .vesicles import DemandNotice, IntakeRule, VesicleChannel, VesicleRule

SIZE = 2056
DISTANCES = (4, 8, 16, 28)
HORIZONS = (12, 24, 48, 80)
FRONT_RADIUS = 4
STRESS_TICKS = 16
RECOVERY_TICKS = 20
ACTION_LEAD = 8
WORK_PER_TICK = 0.45
BURST_TTL = 6
RETRIES = (0, 4, 8, 12)
ANNOUNCED_LOAD = STRESS_TICKS * (WORK_PER_TICK + (1 - INFLOW_FRACTION) * 2.3 / REGION_SIZE)


@dataclass(frozen=True)
class Arm:
    launch_ticks: tuple[int, ...] = ()
    packet_ttl: int = 9
    response: str = "discard"
    immediate: bool = False
    distributed: bool = False


ARMS = {
    "body_only": Arm(),
    "native_crest": Arm((0,), response="crest"),
    "durable_crest": Arm((0,), 24, "crest"),
    "retry_discard": Arm(RETRIES, 24),
    "retry_crest": Arm(RETRIES, 24, "crest"),
    "retry_workspace": Arm(RETRIES, 24, "workspace"),
    "retry_open_relay": Arm(RETRIES, 24, "open"),
    "retry_open_early": Arm(RETRIES, 24, "open", immediate=True),
}
SHAM_ARMS = ("body_only", "retry_discard", "retry_open_relay", "retry_open_early")
FAR_ARMS = {
    "body_only": ARMS["body_only"],
    "four_one_sender": ARMS["retry_open_relay"],
    "four_several_senders": Arm(RETRIES, 24, "open", distributed=True),
    "eight_one_sender": Arm(tuple(range(0, 32, 4)), 24, "open"),
    "eight_several_senders": Arm(tuple(range(0, 32, 4)), 24, "open", distributed=True),
    "sixteen_one_sender": Arm(tuple(range(0, 48, 3)), 24, "open"),
}


@dataclass(frozen=True)
class Case:
    separation: int
    horizon: int
    seed: int
    sham: bool = False


@dataclass
class LongTrialTissue(WaveTissue):
    preparation_expiry: dict[int, int] = field(default_factory=dict, init=False)

    def prepare(self, node: int, predicted_load: float, lead: int) -> bool:
        if not super().prepare(node, predicted_load, lead):
            return False
        self.preparation_expiry[node] = self.tick + lead + STRESS_TICKS
        return True


def make_tissue(case: Case, arm: Arm, *, tissue_type=LongTrialTissue) -> tuple[LongTrialTissue, dict[int, int]]:
    # Use the same horizontal coordinate on both sides of the interface.
    center = SIZE // 2 + WIDTH + Random(case.seed + 991).randrange(10, 21)
    witness = center - case.separation * WIDTH
    body = tissue_type(
        SheetNetwork(SIZE, sheet_links(SIZE)), 1, False, site=center, witness=witness,
        source=BASE_SIZE * (2.3 / REGION_SIZE + PREPARED_INFLOW)
        * (max(HORIZONS) + FRONT_RADIUS + STRESS_TICKS + RECOVERY_TICKS),
        physiology=Physiology(metabolism=Metabolism()), stress_coupling=DEFAULT_STRESS_COUPLING,
        channel=VesicleChannel(case.seed + 1301, VesicleRule(ttl=arm.packet_ttl)), intake=IntakeRule(),
        wave_seed=case.seed + 211, phase_gate_bursts=arm.response != "open",
    )
    if not body.can_release_between(witness, center) or body.network.distance(witness, center) != case.separation:
        raise ValueError("The warning must cross the interface at the requested distance")
    front = Front(center, witness, FRONT_RADIUS, case.separation, case.horizon, case.seed, True)
    return body, affected_sites(SIZE, front)


def run_trial(case: Case, arm: Arm) -> dict:
    body, onsets = make_tissue(case, arm)
    workspace = InnerScreenWorkspace() if arm.response == "workspace" else None
    active = set()
    distress = set()
    distress_ticks = 0
    unserved = 0.0
    prepared_before = set()
    prepared_ticks = 0
    first_arrival = None
    first_action = None
    waiting = None
    ambient_before = body.source
    end = max(onsets.values()) + STRESS_TICKS + RECOVERY_TICKS
    if arm.distributed:
        # Move toward the boundary one row per horizontal step, preserving
        # the physical distance and cost for every transmitter.
        offsets = (0, -1, 1, -2, 2, -3, 3, -4)
        senders = [body.witness + abs(offset) * WIDTH + offset for offset in offsets[:len(arm.launch_ticks)]]
        if any(not body.can_release_between(sender, body.site) or
               body.network.distance(sender, body.site) != case.separation for sender in senders):
            raise ValueError("The distributed warning sources must be equidistant across the interface")
    else:
        senders = [body.witness] * len(arm.launch_ticks)
    launches = dict(zip(arm.launch_ticks, senders, strict=True))
    for tick in range(1, end + 1):
        if body.tick in launches and body.tick < case.horizon:
            body.channel.release(
                body, launches[body.tick], body.site, ("warning", "inlet_and_work"), 0.0,
                notice=DemandNotice(ANNOUNCED_LOAD, case.horizon),
            )
        for node, expiry in tuple(body.preparation_expiry.items()):
            if expiry <= tick:
                body.prepared.discard(node)
                del body.preparation_expiry[node]
        if not case.sham:
            active = {node for node, start in onsets.items() if start <= tick < start + STRESS_TICKS}
        body.stressed = active
        for node in sorted(active):
            unserved += body.apply_load(node, WORK_PER_TICK)
            if node not in body.prepared and body.node_reserves[node] <= NODE_ALARM + 0.4:
                if body.pay_at(node, PREPARE_COST):
                    body.prepared.add(node)
                    body.preparation_expiry[node] = onsets[node] + STRESS_TICKS
        body.advance()

        if body.channel.received:
            if first_arrival is None:
                first_arrival = tick
                if arm.response != "discard":
                    waiting = next(iter(body.channel.received.values()))[0].notice
            body.channel.received.clear()
        if waiting is not None and tick < waiting.due and (arm.immediate or tick >= waiting.due - ACTION_LEAD):
            if workspace is None:
                body.inject_burst(body.site, FastBurst("shortage", body.site, waiting.energy, waiting.due, BURST_TTL))
                first_action = tick
                waiting = None
            elif body.slow_gate_open()[body.site]:
                proposal = PatchProposal(
                    patch_id=body.patch_of(body.site), origin=body.site, kind="shortage",
                    urgency=0.8, precision=0.85, wave_gate=1.0,
                    neighbor_healthy=False, load=waiting.energy, due=waiting.due,
                )
                (broadcast,) = workspace.contest([proposal], tick)
                workspace.apply_covert_action(body, broadcast)
                first_action = tick
                waiting = None

        prepared_ticks += len(body.prepared)
        prepared_before.update(node for node in body.prepared if tick < onsets.get(node, -1))
        below = {node for node in active if body.node_reserves[node] < NODE_ALARM}
        distress.update(below)
        distress_ticks += len(below)

    return {
        "viability": None if case.sham else 1.0 - len(distress) / len(onsets),
        "exposed": 0 if case.sham else len(onsets),
        "distress_cell_ticks": distress_ticks,
        "unserved_work": unserved,
        "warning_arrival": first_arrival,
        "warning_dispatch": first_action,
        "warning_packets_sent": body.channel.sent,
        "warning_energy": body.channel.release_energy + body.channel.unpack_energy,
        "wave_hops": body.wave_gated_propagations,
        "prepared_before": len(prepared_before),
        "prepared_cell_ticks": prepared_ticks,
        "active_energy": body.active_energy,
        "ambient_used": ambient_before - body.source,
        "ambient_remaining": body.source,
        "energy_error": body.energy_error,
        "ticks": end,
    }


def run_case(case: Case) -> dict:
    names = SHAM_ARMS if case.sham else ARMS
    return {**asdict(case), "arms": {name: run_trial(case, ARMS[name]) for name in names}}


def run_far_case(case: Case) -> dict:
    return {**asdict(case), "arms": {name: run_trial(case, arm) for name, arm in FAR_ARMS.items()}}


def run_far_study(seeds: int, jobs: int, start_seed: int = 0) -> dict:
    if min(seeds, jobs) < 1 or start_seed < 0:
        raise ValueError("Use positive seed and job counts and a nonnegative starting seed")
    cases = [Case(DISTANCES[-1], horizon, seed) for horizon in HORIZONS[-2:]
             for seed in range(start_seed, start_seed + seeds)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(run_far_case, cases))
    return {"size": SIZE, "seeds": seeds, "start_seed": start_seed,
            "arms": {name: asdict(arm) for name, arm in FAR_ARMS.items()}, "cases": rows}


def summarize(cases: list[dict]) -> dict:
    result = {}
    for name in ARMS:
        bins = []
        for separation in DISTANCES:
            for horizon in HORIZONS:
                matches = [case["arms"] for case in cases if not case["sham"]
                           and case["separation"] == separation and case["horizon"] == horizon]
                gain = [row[name]["viability"] - row["body_only"]["viability"] for row in matches]
                bins.append({
                    "separation": separation,
                    "horizon": horizon,
                    "viability": mean(row[name]["viability"] for row in matches),
                    "mean_gain": mean(gain),
                    "gain_on_matched_traffic": mean(
                        row[name]["viability"] - row["retry_discard"]["viability"] for row in matches
                    ) if name.startswith("retry") else None,
                    "improved_seeds": sum(delta > 0 for delta in gain),
                    "worse_seeds": sum(delta < 0 for delta in gain),
                    "warning_open_rate": mean(row[name]["warning_arrival"] is not None for row in matches),
                    "mean_wave_hops": mean(row[name]["wave_hops"] for row in matches),
                    "mean_warning_energy": mean(row[name]["warning_energy"] for row in matches),
                    "mean_excess_ambient": mean(row[name]["ambient_used"] - row["body_only"]["ambient_used"]
                                                for row in matches),
                    "mean_work_saved": mean(row["body_only"]["unserved_work"] - row[name]["unserved_work"]
                                            for row in matches),
                })
        result[name] = {
            "passing_bins": sum(row["mean_gain"] >= VIABILITY_GATE for row in bins),
            "mean_gain": mean(row["mean_gain"] for row in bins),
            "bins": bins,
        }
    return result


def run_study(seeds: int, jobs: int) -> dict:
    if min(seeds, jobs) < 1:
        raise ValueError("Use positive seeds and jobs")
    cases = [Case(distance, horizon, seed) for distance in DISTANCES for horizon in HORIZONS for seed in range(seeds)]
    cases.extend(Case(distance, horizon, seed, sham=True)
                 for distance in (DISTANCES[0], DISTANCES[-1]) for horizon in (HORIZONS[1], HORIZONS[-1])
                 for seed in range(seeds))
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for row in pool.map(run_case, cases):
            rows.append(row)
            if len(rows) % seeds == 0:
                print(f"Completed {len(rows)}/{len(cases)} matched cases", file=sys.stderr, flush=True)
    sham_rows = [row["arms"] for row in rows if row["sham"]]
    sham_summary = {
        name: {
            "warning_open_rate": mean(row[name]["warning_arrival"] is not None for row in sham_rows),
            "mean_prepared_cell_ticks": mean(row[name]["prepared_cell_ticks"] for row in sham_rows),
            "mean_extra_active_energy": mean(row[name]["active_energy"] - row["retry_discard"]["active_energy"]
                                             for row in sham_rows),
            "mean_extra_ambient": mean(row[name]["ambient_used"] - row["retry_discard"]["ambient_used"]
                                       for row in sham_rows),
        }
        for name in ("retry_open_relay", "retry_open_early")
    }
    return {
        "size": SIZE, "seeds": seeds, "distances": DISTANCES, "horizons": HORIZONS,
        "viability_gain_gate": VIABILITY_GATE, "recovery_ticks": RECOVERY_TICKS,
        "arms": {name: asdict(arm) for name, arm in ARMS.items()},
        "summary": summarize(rows), "sham_summary": sham_summary, "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--far", action="store_true", help="Compare retry schedules at the farthest distance")
    parser.add_argument("--start-seed", type=int, default=0, help="First seed for the far comparison")
    args = parser.parse_args()
    if args.start_seed and not args.far:
        parser.error("--start-seed requires --far")
    result = run_far_study(args.seeds, args.jobs, args.start_seed) if args.far else run_study(args.seeds, args.jobs)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
