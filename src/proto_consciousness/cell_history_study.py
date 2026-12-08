"""Train the sheet tissue on timing-dependent cues and reverse their meaning."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from functools import partial
import json
from random import Random
from statistics import mean

from .cell_history import HALF_CYCLE, HOP_COST, PERIOD, HistoryOptions, HistoryTissue
from .embodied_study import SIZE as BASE_SIZE
from .front_study import STRESS_TICKS, WIDTH, Front, SheetNetwork, affected_sites, sheet_links
from .tissue import NODE_ALARM, PREPARE_COST, PREPARED_INFLOW, REGION_SIZE, Metabolism, Physiology
from .vesicles import IntakeRule, VesicleChannel

SIZES = (512, 1024)
RADIUS = 2
SPAN = 4
REPORTER_DISTANCE = 4
LEAD = 12
WORK = 0.70
QUIET_CYCLES = 2
ARMS = {
    "full": (HistoryOptions(), False),
    "phase_blind": (HistoryOptions(phase_context=False), False),
    "no_trace": (HistoryOptions(trace=False), False),
    "no_stress": (HistoryOptions(stress=False), False),
    "no_scratchpad": (HistoryOptions(scratchpad=False), False),
    "shuffled_training": (HistoryOptions(), True),
}


def training_schedule(seed: int, blocks: int, reliable_phase: int, shuffled: bool) -> list[tuple[bool, bool]]:
    """Per phase and block, two cues and two shortages with controlled overlap."""
    rng = Random(seed)
    slots = set(range(4))
    windows = []
    for _ in range(blocks):
        by_phase = []
        for phase in range(2):
            cues = set(rng.sample(sorted(slots), 2))
            independent = {rng.choice(sorted(cues)), rng.choice(sorted(slots - cues))}
            shortages = independent
            if not shuffled:
                if phase == reliable_phase:
                    shortages = cues
                elif reliable_phase == 1:
                    # In the reversal, the cue now predicts safety in its old phase.
                    shortages = slots - cues
            by_phase.append([(index in cues, index in shortages) for index in sorted(slots)])
        for early, late in zip(*by_phase, strict=True):
            windows.extend((early, late))
    return windows


def new_tissue(size: int, seed: int, options: HistoryOptions, blocks: int, reversal_blocks: int) -> HistoryTissue:
    site = size // 2 + WIDTH + Random(seed + 999).randrange(5, WIDTH - 8)
    metabolism = Metabolism()
    planned_ticks = PERIOD * (4 * (blocks + reversal_blocks) + QUIET_CYCLES + 2)
    source = BASE_SIZE * (planned_ticks * (2.3 / REGION_SIZE + PREPARED_INFLOW) + metabolism.fuel_per_cell)
    return HistoryTissue(
        SheetNetwork(size, sheet_links(size)), 1, False, source=source,
        physiology=Physiology(metabolism=metabolism), site=site, witness=site - SPAN * WIDTH,
        reporter=site + REPORTER_DISTANCE, channel=VesicleChannel(seed + 703), intake=IntakeRule(),
        options=options, clock_seed=seed,
    )


def quiet(body: HistoryTissue, ticks: int) -> None:
    for _ in range(ticks):
        body.advance_history(False, sample=False)


def run_window(body: HistoryTissue, cue: bool, shortage: bool, *, training: bool) -> dict:
    lead_tick = body.tick + LEAD
    front = Front(body.reporter, body.witness, RADIUS, SPAN, lead_tick, 0, shortage)
    onset = affected_sites(body.network.size, front) if shortage else {}
    since_opened = body.cues_opened
    since_forecasts = body.forecasts_sent
    since_hops = body.contact_hops
    since_history_energy = body.history_energy
    since_reports = body.reports_read
    packet_energy_before = body.channel.release_energy + body.channel.unpack_energy
    body.latest_decision = None
    sent = None
    if cue:
        sent = body.channel.release(body, body.witness, body.site, ("conditioning", "cue"), 0.0)
    prepared_early = False
    below_floor = set()
    work_unserved = 0.0
    worst_reporter_reserve = None
    for _ in range(HALF_CYCLE):
        now = body.tick + 1
        previous_stress = body.stressed
        body.stressed = {node for node, start in onset.items() if start <= now < start + STRESS_TICKS}
        body.prepared.difference_update(previous_stress - body.stressed)
        for node in sorted(body.stressed):
            work_unserved += body.apply_load(node, WORK)
            if node not in body.prepared and body.node_reserves[node] <= NODE_ALARM + 0.4:
                if body.pay_at(node, PREPARE_COST):
                    body.prepared.add(node)
        light = training and body.tick % PERIOD < HALF_CYCLE
        body.advance_history(light, sample=training)
        if now < lead_tick and body.reporter in body.preparation_until:
            prepared_early = True
        below_floor.update(node for node in body.stressed if body.node_reserves[node] < NODE_ALARM)
        if body.reporter in body.stressed:
            reserve = body.node_reserves[body.reporter]
            worst_reporter_reserve = min(worst_reporter_reserve, reserve) if worst_reporter_reserve is not None else reserve
    return {
        "cue": cue, "shortage": shortage, "cue_released": sent is not None,
        "cue_opened": body.cues_opened > since_opened, "prepared_early": prepared_early,
        "forecast_sent": body.forecasts_sent > since_forecasts, "decision": body.latest_decision,
        "exposed_below_floor": len(below_floor), "work_unserved": work_unserved,
        "reporter_reserve_floor": worst_reporter_reserve, "reporter_below_floor": body.reporter in below_floor,
        "contact_hops": body.contact_hops - since_hops, "history_energy": body.history_energy - since_history_energy,
        "packet_energy": body.channel.release_energy + body.channel.unpack_energy - packet_energy_before,
        "reports_read": body.reports_read - since_reports, "energy_error": body.energy_error,
    }


def held_out(body: HistoryTissue, seed: int, *, intervention: str = "") -> dict:
    restored = deepcopy(body)
    before = restored.cells[restored.site].clock.phase
    quiet(restored, PERIOD * QUIET_CYCLES)
    after = restored.cells[restored.site].clock.phase
    if restored.channel.received or restored.channel.pending or restored.frames or restored.prepared:
        raise RuntimeError("Training messages and preparation must clear before the challenge")
    results = {}
    for phase in range(2):
        if phase:
            quiet(restored, HALF_CYCLE)
        outcomes = {}
        for cue, shortage in ((True, True), (True, False), (False, True)):
            trial = deepcopy(restored)
            trial.channel = VesicleChannel(seed + 63009)
            outcomes[("cue" if cue else "silent") + ("_shortage" if shortage else "_sham")] = run_window(
                trial, cue, shortage, training=False,
            )
        if intervention == "erase_notes" or (intervention == "shift_phase" and phase == 0):
            controlled = deepcopy(restored)
            controlled.channel = VesicleChannel(seed + 63009)
            cell = controlled.cells[controlled.site]
            if intervention == "shift_phase":
                cell.clock.phase = (cell.clock.phase + HALF_CYCLE) % PERIOD
            else:
                cell.notes.clear()
            outcomes[intervention] = run_window(controlled, True, True, training=False)
        results[str(phase)] = outcomes
    return {"phases": results, "before_quiet_phase": before, "after_quiet_phase": after}


def run_seed(task: tuple[int, int, str], *, blocks: int, reversal_blocks: int) -> dict:
    size, seed, name = task
    options, shuffled = ARMS[name]
    body = new_tissue(size, seed, options, blocks, reversal_blocks)
    initial = [run_window(body, cue, shortage, training=True)
               for cue, shortage in training_schedule(seed, blocks, 0, shuffled)]
    initial_test = held_out(body, seed, intervention="shift_phase" if name == "full" else "")
    reversal = [run_window(body, cue, shortage, training=True)
                for cue, shortage in training_schedule(seed + 2897, reversal_blocks, 1, shuffled)]
    reversal_test = held_out(body, seed, intervention="erase_notes" if name == "full" else "")
    cell = body.cells[body.site]
    return {"size": size, "seed": seed, "arm": name,
            "initial_training": initial, "initial_test": initial_test,
            "reversal_training": reversal, "reversal_test": reversal_test,
            "receiver_notes": [asdict(note) for note in cell.notes],
            "receiver_predictions": [asdict(prediction) for prediction in cell.predictions],
            "reads": body.reads, "writes": body.writes, "history_energy": body.history_energy,
            "ambient_remaining": body.source, "energy_error": body.energy_error}


def summarize(results: list[dict], stage: str, phase: str) -> dict:
    phases = [result[stage]["phases"][phase] for result in results]
    hit = [row["cue_shortage"] for row in phases]
    sham = [row["cue_sham"] for row in phases]
    silent = [row["silent_shortage"] for row in phases]
    return {
        "cues_opened": sum(row["cue_opened"] for row in hit),
        "early_preparations": sum(row["prepared_early"] for row in hit),
        "forecasts_sent": sum(row["forecast_sent"] for row in hit),
        "sham_preparations": sum(row["prepared_early"] for row in sham),
        "phase_shifted_preparations": sum(row.get("shift_phase", {}).get("prepared_early", False)
                                           for row in phases),
        "erased_notes_preparations": sum(row.get("erase_notes", {}).get("prepared_early", False) for row in phases),
        "mean_reporter_reserve_gain": mean(a["reporter_reserve_floor"] - b["reporter_reserve_floor"]
                                           for a, b in zip(hit, silent, strict=True)),
        "mean_work_saved": mean(b["work_unserved"] - a["work_unserved"] for a, b in zip(hit, silent, strict=True)),
        "mean_cells_protected": mean(b["exposed_below_floor"] - a["exposed_below_floor"]
                                     for a, b in zip(hit, silent, strict=True)),
        "mean_cue_control_energy": mean(row["history_energy"] + row["contact_hops"] * HOP_COST + row["packet_energy"]
                                        + row["prepared_early"] * PREPARE_COST for row in sham),
    }


def experiment(sizes: tuple[int, ...], seeds: int, blocks: int, reversal_blocks: int, jobs: int) -> dict:
    if min(seeds, blocks, reversal_blocks, jobs) < 1 or not sizes or any(size not in SIZES for size in sizes):
        raise ValueError("Use 512 or 1024 cells and positive run counts")
    tasks = [(size, seed, arm) for size in sizes for seed in range(seeds) for arm in ARMS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(partial(run_seed, blocks=blocks, reversal_blocks=reversal_blocks), tasks))
    overview = {}
    for size in sizes:
        overview[str(size)] = {}
        for arm in ARMS:
            results = [row for row in rows if row["size"] == size and row["arm"] == arm]
            overview[str(size)][arm] = {
                stage: {phase: summarize(results, stage, phase) for phase in ("0", "1")}
                for stage in ("initial_test", "reversal_test")
            }
    return {"config": {"sizes": sizes, "seeds": seeds, "training_blocks": blocks, "reversal_blocks": reversal_blocks,
                       "period": PERIOD, "quiet_cycles": QUIET_CYCLES, "work": WORK}, "summary": overview, "runs": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=SIZES, type=int, nargs="+", default=SIZES)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--reversal-blocks", type=int, default=2)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(experiment(tuple(args.size), args.seeds, args.blocks, args.reversal_blocks, args.jobs),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
