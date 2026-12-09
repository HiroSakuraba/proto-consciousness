"""Delayed binding with content-specific phase slots on a shared paid relay."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import cos, pi, tau
from random import Random

from .emergent_waves import WAVE_HOP_COST
from .long_range_study import Arm, Case, make_tissue

ARMS = ("open", "shared_gradient", "phase_slots", "shuffled_slots")
GAIN = 0.45
SLOTS = (0.0, tau / 3, 2 * tau / 3)


@dataclass(frozen=True)
class Trace:
    feature: int
    location: int
    amplitude: float
    offset: float


def select_trace(traces: list[Trace], drive: float, receiver_phase: float, arm: str) -> Trace:
    def strength(trace: Trace) -> float:
        if arm == "open":
            return trace.amplitude
        item_offset = 0.0 if arm == "shared_gradient" else trace.offset
        return trace.amplitude * (1 + GAIN * cos(drive + item_offset - receiver_phase))
    return max(traces, key=strength)


def run_trial(seed: int, arm: str, query: int, delay: int = 12) -> dict:
    rng = Random(seed + 3061)
    body, _ = make_tissue(Case(4, 48, seed), Arm())
    # The same overlapping three-hop route is available to every trace.
    route = tuple(body.site + step for step in range(4))
    if any(dst not in body.baseline_contacts[src] for src, dst in zip(route, route[1:])):
        raise ValueError("Recall test expects a continuous patch-local route")
    features = rng.sample(range(32), 3)
    locations = rng.sample(range(32), 3)
    amplitudes = [rng.uniform(0.72, 0.92) for _ in range(2)] + [rng.uniform(0.76, 0.99)]
    spatial_amplitudes = [rng.uniform(0.72, 0.92) for _ in range(2)] + [rng.uniform(0.76, 0.99)]
    write_jitter = [rng.uniform(-0.65, 0.65) for _ in range(3)]
    spatial_jitter = [rng.uniform(-0.65, 0.65) for _ in range(3)]
    traces = []
    for tick in range(6 + delay):
        body.advance()
        if tick in (0, 2, 5):
            index = len(traces)
            traces.append(Trace(features[index], locations[index], amplitudes[index],
                                SLOTS[index] + write_jitter[index]))
    target = traces[query]
    decays = [0.99 ** (delay + age) for age in (5, 3, 0)]
    active = [replace(item, amplitude=item.amplitude * decay)
              for item, decay in zip(traces, decays, strict=True)]
    spatial = [replace(item, amplitude=spatial_amplitudes[i] * decays[i],
                       offset=SLOTS[i] + spatial_jitter[i]) for i, item in enumerate(traces)]
    if arm == "shuffled_slots":
        # Remove the correspondence between phase slots and content while
        # preserving its multiset and the same wake, capacity and cost.
        permutation = Random(seed + 5971).sample(range(len(active)), k=len(active))
        active = [replace(item, offset=active[permutation[index]].offset)
                  for index, item in enumerate(active)]
        spatial = [replace(item, offset=spatial[permutation[index]].offset)
                   for index, item in enumerate(spatial)]
    start_cost = body.active_energy
    start_phase = body.theta[route[0]]
    receiver_phase = body.theta[route[1]]
    # A query provides an ordinal phase command. It never provides the
    # feature, location, trace object, or an item-specific routing permission.
    command = -SLOTS[query] + rng.uniform(-0.50, 0.50)
    # Use shortest-arc local phase feedback across the phase wrap.
    mismatch = (receiver_phase - start_phase + pi) % tau - pi
    drive = start_phase + 0.75 * mismatch + command
    # Independent competing feature and location pools share the same
    # control phase and the same relay slot. They can reinstate inconsistent
    # items, producing a measurable binding error.
    feature = select_trace(active, drive, receiver_phase, arm).feature
    location = select_trace(spatial, drive, receiver_phase, arm).location
    paid_hops = 0
    for source in route[:-1]:
        if not body.pay_at(source, WAVE_HOP_COST):
            break
        paid_hops += 1
        body.advance()
    recalled = (feature, location) if paid_hops == len(route) - 1 else None
    correct = recalled == (target.feature, target.location)
    intact_bindings = {(item.feature, item.location) for item in traces}
    misbound = recalled is not None and recalled not in intact_bindings
    return {
        "seed": seed, "arm": arm, "query": query, "delay": delay, "correct": correct,
        "distractor": recalled == (traces[2].feature, traces[2].location), "misbound": misbound,
        "other_item": recalled in intact_bindings and not correct
        and recalled != (traces[2].feature, traces[2].location),
        "delivered": recalled is not None, "paid_hops": paid_hops,
        "recall_energy": body.active_energy - start_cost, "energy_error": body.energy_error,
    }


def summarize(rows: list[dict]) -> dict:
    result = {}
    for delay in sorted({row["delay"] for row in rows}):
        result[str(delay)] = {}
        for arm in ARMS:
            trials = [row for row in rows if row["arm"] == arm and row["delay"] == delay]
            result[str(delay)][arm] = {
                "trials": len(trials),
                "correct": sum(row["correct"] for row in trials),
                "distractor": sum(row["distractor"] for row in trials),
                "other_item": sum(row["other_item"] for row in trials),
                "misbound": sum(row["misbound"] for row in trials),
                "delivered": sum(row["delivered"] for row in trials),
                "mean_paid_hops": sum(row["paid_hops"] for row in trials) / len(trials),
                "mean_recall_energy": sum(row["recall_energy"] for row in trials) / len(trials),
                "max_energy_error": max(row["energy_error"] for row in trials),
            }
    return result
