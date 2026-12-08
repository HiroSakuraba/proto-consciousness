"""Test whether a neutral cue acquires meaning in the existing sheet tissue."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import partial
import json
from random import Random
from statistics import mean

from .embodied_study import SIZE as BASE_SIZE
from .front_study import (
    EXERCISE_LOAD, STRESS_TICKS, WIDTH, Front, SheetNetwork, SheetTissue,
    affected_sites, sheet_links,
)
from .tissue import NODE_ALARM, NODE_CAP, PREPARE_COST, PREPARED_INFLOW, REGION_SIZE, Metabolism, Physiology
from .vesicles import DemandNotice, IntakeRule, VesicleChannel

SIZES = (512, 1024)
WASHOUTS = (12, 48)
RADIUS = 3
SPAN = 4
LEAD = 8
WINDOW = LEAD + RADIUS + STRESS_TICKS + 2
CHALLENGE_WORK = 0.65
HISTORIES = ("paired", "shuffled")
CHALLENGES = {
    "silent": (False, False, False),
    "cue": (True, False, False),
    "shortage": (False, True, False),
    "cue_shortage": (True, True, False),
    "shifted_shortage": (False, True, True),
    "cue_shifted_shortage": (True, True, True),
    "explicit_warning": (True, False, False),
}


@dataclass
class WindowResult:
    sent: bool = False
    opened: bool = False
    opened_before_onset: bool = False
    prepared_before_onset: int = 0
    exposed_below_floor: int = 0
    work_unserved: float = 0.0
    pre_onset_sharing: float = 0.0
    packet_energy: float = 0.0
    minimum_ambient_stock: float = 0.0
    energy_error: float = 0.0


def training_schedule(seed: int, blocks: int) -> list[tuple[bool, bool, bool]]:
    """Each block has two shortages and two cues in each arm."""
    rng = Random(seed)
    schedule = []
    for _ in range(blocks):
        shortages = set(rng.sample(range(4), 2))
        shuffled = {rng.choice(sorted(shortages)), rng.choice(sorted(set(range(4)) - shortages))}
        schedule.extend((slot in shortages, slot in shortages, slot in shuffled) for slot in range(4))
    return schedule


def run_window(
    body: SheetTissue, *, cue: bool, shortage: bool, shifted: bool = False, explicit: bool = False,
    work: float = EXERCISE_LOAD,
) -> WindowResult:
    lead_tick = body.tick + LEAD
    center = body.site + 2 * RADIUS + 1 if shifted else body.site
    case = Front(center, body.witness, RADIUS, SPAN, lead_tick, 0, shortage)
    schedule = affected_sites(body.network.size, case) if shortage else {}
    result = WindowResult()
    token = None
    packet_cost_before = body.channel.release_energy + body.channel.unpack_energy
    shared_before = body.shared_energy
    if cue:
        # A neutral packet has exactly the same transport and uptake as ordinary
        # message-only traffic. Only the explicit control announces a load.
        notice = DemandNotice(NODE_CAP, lead_tick) if explicit else None
        signal = ("warning", "inlet_and_work") if explicit else ("conditioning", "cue")
        token = body.channel.release(body, body.witness, body.site, signal, 0.0, notice=notice)
        result.sent = token is not None

    below_floor = set()
    for _ in range(WINDOW):
        previous_stress = body.stressed
        now = body.tick + 1
        body.stressed = {node for node, onset in schedule.items() if onset <= now < onset + STRESS_TICKS}
        body.prepared.difference_update(previous_stress - body.stressed)
        # Use the established shortage reflex and local preparation rule.
        for node in sorted(body.stressed):
            result.work_unserved += body.apply_load(node, work)
            if node not in body.prepared and body.node_reserves[node] <= NODE_ALARM + 0.4:
                if body.pay_at(node, PREPARE_COST):
                    body.prepared.add(node)
        body.advance()
        if token is not None:
            received = body.channel.received.pop(token, None)
            if received is not None:
                result.opened = True
                result.opened_before_onset = body.tick < lead_tick
                offer, _ = received
                if offer.notice is not None:
                    body.prepare(offer.recipient, offer.notice.energy, offer.notice.due - body.tick)
        if body.tick < lead_tick:
            result.prepared_before_onset = max(result.prepared_before_onset, len(body.prepared))
            result.pre_onset_sharing = body.shared_energy - shared_before
        below_floor.update(node for node in body.stressed if body.node_reserves[node] < NODE_ALARM)

    result.exposed_below_floor = len(below_floor)
    result.packet_energy = body.channel.release_energy + body.channel.unpack_energy - packet_cost_before
    result.minimum_ambient_stock = body.source
    result.energy_error = body.energy_error
    return result


def storage_gap(a: SheetTissue, b: SheetTissue) -> dict:
    return {
        "max_cell_reserve_gap": max(abs(x - y) for x, y in zip(a.node_reserves, b.node_reserves, strict=True)),
        "max_cell_fuel_gap": max(abs(x - y) for x, y in zip(a.metabolic_fuel, b.metabolic_fuel, strict=True)),
        "ambient_stock_gap": abs(a.source - b.source),
    }


def match_storage(a: SheetTissue, b: SheetTissue) -> None:
    """Yoke fuel, reserve, and ambient stock without rewriting local forecasts or gifts."""
    reserves = [mean(pair) for pair in zip(a.node_reserves, b.node_reserves, strict=True)]
    fuel = [mean(pair) for pair in zip(a.metabolic_fuel, b.metabolic_fuel, strict=True)]
    source = mean((a.source, b.source))
    for body in (a, b):
        old_stock = sum(body.node_reserves) + sum(body.metabolic_fuel) + body.source
        body.node_reserves = reserves.copy()
        body.metabolic_fuel = fuel.copy()
        body.source = source
        body.initial_energy += sum(reserves) + sum(fuel) + source - old_stock
        body._summarize_reserves()


def challenge(body: SheetTissue, seed: int) -> dict:
    if body.channel.pending or body.channel.received or body.stressed or body.prepared:
        raise RuntimeError("Training signals and preparation must clear before the challenge")
    rows = {}
    for name, (cue, shortage, shifted) in CHALLENGES.items():
        trial = deepcopy(body)
        # Use the same independent packet draw in each challenge arm.
        trial.channel = VesicleChannel(seed)
        rows[name] = asdict(run_window(trial, cue=cue, shortage=shortage, shifted=shifted,
                                      explicit=name == "explicit_warning", work=CHALLENGE_WORK))
    return rows


def run_pair(task: tuple[int, int], *, blocks: int) -> dict:
    size, seed = task
    site = size // 2 + WIDTH + Random(seed + 179).randrange(4, 21)
    witness = site - SPAN * WIDTH
    # Prepay enough environmental stock for the long protocol at the usual
    # per-cell intake rate. The simulator's default tank serves short incidents.
    metabolism = Metabolism()
    ticks = WINDOW * (blocks * 4 + 1) + max(WASHOUTS)
    stock = BASE_SIZE * (ticks * (2.3 / REGION_SIZE + PREPARED_INFLOW) + metabolism.fuel_per_cell)
    bodies = {
        name: SheetTissue(SheetNetwork(size, sheet_links(size)), 1, False, source=stock,
                          physiology=Physiology(metabolism=metabolism), site=site, witness=witness,
                          channel=VesicleChannel(seed), intake=IntakeRule())
        for name in HISTORIES
    }
    training = {name: {"shortages": 0, "cues_sent": 0, "cues_opened": 0, "opened_before_shortage": 0}
                for name in HISTORIES}
    schedule = training_schedule(seed, blocks)
    for shortage, paired, shuffled in schedule:
        for name, cue in zip(HISTORIES, (paired, shuffled), strict=True):
            event = run_window(bodies[name], cue=cue, shortage=shortage)
            counts = training[name]
            counts["shortages"] += shortage
            counts["cues_sent"] += event.sent
            counts["cues_opened"] += event.opened
            counts["opened_before_shortage"] += event.opened_before_onset and shortage

    results = {}
    for quiet in WASHOUTS:
        restored = {name: deepcopy(body) for name, body in bodies.items()}
        for body in restored.values():
            for _ in range(quiet):
                body.advance()
        storage = storage_gap(*restored.values())
        outcomes = {"natural": {name: challenge(body, seed + 310019) for name, body in restored.items()}}
        match_storage(*restored.values())
        outcomes["storage_matched"] = {name: challenge(body, seed + 310019) for name, body in restored.items()}
        results[str(quiet)] = {"natural_storage_gap": storage, "outcomes": outcomes}
    return {"size": size, "seed": seed, "training": training, "washouts": results}


def summarize(rows: list[dict]) -> dict:
    summaries = {}
    for quiet in WASHOUTS:
        summaries[str(quiet)] = {}
        for condition in ("natural", "storage_matched"):
            summaries[str(quiet)][condition] = arms = {}
            for name in HISTORIES:
                cases = [row["washouts"][str(quiet)]["outcomes"][condition][name] for row in rows]
                arms[name] = {
                    "neutral_cues_opened": sum(case["cue"]["opened"] for case in cases),
                    "neutral_cues_prepared": sum(case["cue"]["prepared_before_onset"] > 0 for case in cases),
                    "explicit_warnings_opened": sum(case["explicit_warning"]["opened"] for case in cases),
                    "explicit_warnings_prepared": sum(case["explicit_warning"]["prepared_before_onset"] > 0 for case in cases),
                    "mean_neutral_packet_energy": mean(case["cue"]["packet_energy"] for case in cases),
                    "mean_neutral_sharing_change": mean(case["cue"]["pre_onset_sharing"]
                                                        - case["silent"]["pre_onset_sharing"] for case in cases),
                    "mean_cells_below_floor_same_site": mean(case["shortage"]["exposed_below_floor"] for case in cases),
                    "mean_cells_below_floor_shifted": mean(case["shifted_shortage"]["exposed_below_floor"] for case in cases),
                    "mean_cue_effect_same_site": mean(case["cue_shortage"]["exposed_below_floor"]
                                                      - case["shortage"]["exposed_below_floor"] for case in cases),
                    "mean_cue_effect_shifted": mean(case["cue_shifted_shortage"]["exposed_below_floor"]
                                                    - case["shifted_shortage"]["exposed_below_floor"] for case in cases),
                    "mean_cue_effect_unserved_work": mean(case["cue_shortage"]["work_unserved"]
                                                          - case["shortage"]["work_unserved"] for case in cases),
                    "minimum_ambient_stock": min(trial["minimum_ambient_stock"] for case in cases for trial in case.values()),
                    "max_energy_error": max(trial["energy_error"] for case in cases for trial in case.values()),
                }
    return summaries


def experiment(sizes: tuple[int, ...], seeds: int, blocks: int, jobs: int = 1) -> dict:
    if min(seeds, blocks, jobs) < 1 or not sizes or any(size not in SIZES for size in sizes):
        raise ValueError("Use 512 or 1024 nodes and positive seed, block, and job counts")
    tasks = [(size, seed) for size in sizes for seed in range(seeds)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(partial(run_pair, blocks=blocks), tasks))
    return {
        "config": {"seeds": seeds, "sizes": sizes, "blocks": blocks, "washouts": WASHOUTS, "lead": LEAD,
                   "radius": RADIUS, "span": SPAN, "window": WINDOW, "training_work_per_tick": EXERCISE_LOAD,
                   "challenge_work_per_tick": CHALLENGE_WORK, "explicit_warning_load": NODE_CAP},
        "summary": {str(size): summarize([row for row in rows if row["size"] == size]) for size in sizes},
        "pairs": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=SIZES, nargs="+", default=SIZES)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(experiment(tuple(args.size), args.seeds, args.blocks, args.jobs), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
