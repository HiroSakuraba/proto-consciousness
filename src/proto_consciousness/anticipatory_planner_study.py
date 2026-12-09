"""Test deadline-aware control with separate physiological and spatial evidence."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import product
import json
from random import Random
from statistics import mean

import numpy as np

from .front_transfer_study import (
    DURATION, FAMILIES, SIGNAL, SIZE, TICKS, TIME_BINS, Event, FrontTissue,
    arrival, expose, infer, inlet_onset_map, make_body, node_at, scene_for,
)
from .internal_model_study import OPTIONAL_WORK_WEIGHT
from .split_evidence_study import cluster_interval
from .tissue import BASAL, NODE_ALARM, PREPARE_COST, PREPARED_INFLOW, REGION_SIZE
from .vesicles import VesicleChannel, VesicleRule

WINDOW = 9
SAMPLE_COST = 0.035
UPTAKE_COST = VesicleRule().uptake_cost
REPORT_LIMIT = 3
CURTAIL_COST = 0.10
INLET = 2.3 / REGION_SIZE
REQUEST = "planner_inlet_request"
REPLY = "planner_inlet_reply"
SCENARIOS = (*FAMILIES, "internal", "mixed")
POLICIES = ("fixed", "reactive", "threshold", "reserve_planner", "ledger_planner",
            "ledger_selective", "ledger_local", "ledger_sensors")
PLANNERS = ("reserve_planner", "ledger_planner", "ledger_selective", "ledger_local", "ledger_sensors")
RESPONSES = ("wait", "prepare", "curtail")


@dataclass
class ObservedTissue(FrontTissue):
    """Measure the signed reserve changes during gift settlement and requests."""

    incoming: float = 0.0
    outgoing: float = 0.0
    external_inlet: float = 0.0

    def _receive_gifts(self) -> None:
        before = self.node_reserves[self.site]
        super()._receive_gifts()
        self.incoming = self.node_reserves[self.site] - before

    def _request_gifts(self) -> None:
        before = self.node_reserves[self.site]
        super()._request_gifts()
        self.outgoing = before - self.node_reserves[self.site]

    def ambient_inflow(self, node: int, patch: int) -> float:
        if node == self.site:
            # The paid sensor reads available supply before the preparation boost.
            self.external_inlet = self.inflow_local[node]
        return super().ambient_inflow(node, patch)


@dataclass
class Observation:
    reserve: float
    gift_balance: float = 0.0
    work_command: float = 0.0
    reserve_change: float = 0.0
    inlet_sample: tuple[int, bool] | None = None
    remote_sample: tuple[int, bool, int] | None = None


@dataclass(frozen=True)
class Plan:
    action: str
    utility: float
    on_time_probability: float = 0.0


def essential(tick: int) -> float:
    """An announced service schedule, shared by all worlds and controllers."""
    return 0.18 if tick < 21 or tick >= 50 else 0.36


def packet_cost(span: int) -> float:
    return 0.10 + 0.012 * span + UPTAKE_COST


def request_delay(span: int) -> tuple[int, float, float]:
    one_way = VesicleChannel.delay(span)
    cost = 2 * packet_cost(span)
    return 2 * one_way + 2, VesicleChannel.encounter_probability(span) ** 2, cost


def deadline_probability(delays: tuple[int, ...], remaining: int, transmission_probability: float) -> float:
    return transmission_probability * sum(delay < remaining for delay in delays) / len(delays)


def scenario_belief(tick: int, forecast, observation: Observation, *, ledger: bool) -> tuple[np.ndarray, np.ndarray]:
    """Model a recent, near-future, or absent shortage conditional on what arrived."""
    first, last = tick - DURATION + 1, tick + WINDOW - 1
    onsets = np.arange(first, last + 1)
    if forecast is None:
        weights = np.zeros(len(onsets), dtype=float)
        weights[(onsets >= tick) & (onsets <= tick + 4)] = 0.11 / 5
        weights[onsets == tick - 1] = 0.07
    else:
        distribution = np.asarray(forecast.distributions[0])
        weights = distribution[onsets - TIME_BINS[0]] * (0.88 if forecast.evidence >= 3 else 0.62)
    onsets = np.append(onsets, TICKS + WINDOW)
    weights = np.append(weights, 1 - weights.sum())
    if ledger and observation.inlet_sample is not None:
        time, low = observation.inlet_sample
        if tick - time <= 5:
            restricted = (onsets <= time) & (time < onsets + DURATION)
            weights *= np.where(restricted == low, 0.92, 0.08)
    if observation.remote_sample is not None:
        time, low, lead = observation.remote_sample
        if tick - time <= 13:
            restricted = (onsets - lead <= time) & (time < onsets - lead + DURATION)
            weights *= np.where(restricted == low, 0.80, 0.20)
    return onsets, weights / weights.sum()


def response_values(tick: int, observation: Observation, onsets: np.ndarray, *,
                    ledger: bool, delay: int, available: tuple[str, ...]) -> dict[str, np.ndarray]:
    # The small forward model conserves local usable reserve. The residual
    # baseline estimates upkeep and production together. Exact simulation
    # outcomes, including changes in gift traffic, are scored separately.
    baseline = INLET - 0.11
    if ledger:
        gifts = np.clip(observation.gift_balance, -0.14, 0.15) * 0.65
        own_load = observation.work_command
    else:
        expected = baseline - essential(max(0, tick - 1))
        gifts = np.clip(observation.reserve_change - expected, -0.14, 0.15) * 0.50
        own_load = 0.08 if observation.reserve_change < -0.20 else 0.0
    values = {}
    for action in available:
        reserve = np.full(len(onsets), observation.reserve, dtype=float)
        score = np.zeros(len(onsets))
        for offset in range(WINDOW):
            v = tick + offset
            active = delay <= offset
            if action != "wait" and offset == delay:
                fee = PREPARE_COST if action == "prepare" else CURTAIL_COST
                reserve -= fee
                score -= fee
            restricted = (onsets <= v) & (v < onsets + DURATION)
            reserve = np.maximum(0, reserve + baseline + gifts - restricted * (INLET * 0.70))
            if active and action == "prepare":
                reserve += PREPARED_INFLOW + 0.64 * BASAL
            if active and action == "curtail":
                score -= OPTIONAL_WORK_WEIGHT * own_load
            else:
                reserve = np.maximum(0, reserve - own_load)
            delivered = np.minimum(reserve, essential(v))
            score += delivered
            reserve -= delivered
        values[action] = score
    return values


def observation_value(weights: np.ndarray, likelihood_low: np.ndarray, delayed: dict[str, np.ndarray],
                      chance: float, cost: float) -> float:
    """Value of choosing a delayed response after a possibly missing binary reading."""
    high = weights * (1 - likelihood_low)
    low = weights * likelihood_low
    informed = max(float(v @ high) for v in delayed.values()) + max(float(v @ low) for v in delayed.values())
    blind = max(float(v @ weights) for v in delayed.values())
    return chance * informed + (1 - chance) * blind - cost


def choose_plan(tick: int, observation: Observation, forecast, *, ledger: bool, can_sample: bool,
                remote_span: int | None, available: tuple[str, ...]) -> Plan:
    onsets, weights = scenario_belief(tick, forecast, observation, ledger=ledger)
    values = response_values(tick, observation, onsets, ledger=ledger, delay=0, available=available)
    action = max(values, key=lambda name: float(values[name] @ weights))
    best = Plan(action, float(values[action] @ weights))
    if can_sample:
        applies = (onsets <= tick) & (tick < onsets + DURATION)
        delayed = response_values(tick, observation, onsets, ledger=ledger, delay=1, available=available)
        sampled = observation_value(weights, np.where(applies, 0.92, 0.08), delayed, 1, SAMPLE_COST)
        if sampled > best.utility + 1e-10:
            best = Plan("sample", sampled, 1.0)
    if remote_span is not None:
        one_way = VesicleChannel.delay(remote_span)
        delay, encounters, cost = request_delay(remote_span)
        # Arrival must precede the end of the response horizon and the estimated
        # first shortage. The remote result is still physically paid if late.
        deadlines = np.minimum(tick + WINDOW, np.where(onsets < tick, tick + 2, onsets))
        delays = tuple(2 * one_way + a + b for a in range(3) for b in range(3))
        timely = sum(w * deadline_probability(delays, int(d - tick), encounters)
                     for w, d in zip(weights, deadlines, strict=True))
        if delay < WINDOW and timely > 0:
            origin = onsets - round(1.4 * remote_span)
            sample_tick = tick + one_way + 1
            low_likelihood = np.where((origin <= sample_tick) & (sample_tick < origin + DURATION), 0.80, 0.20)
            delayed = response_values(tick, observation, onsets, ledger=ledger, delay=delay, available=available)
            queried = observation_value(weights, low_likelihood, delayed, timely, cost)
            if queried > best.utility + 1e-10:
                best = Plan("query", queried, timely)
    return best



def report_margin(tick: int, onset: int, vertical_gap: int, span: int) -> float:
    """Estimate report value from local detection time and known geometry."""
    deadline = onset + round(1.4 * vertical_gap)
    first = VesicleChannel.delay(span)
    timely = deadline_probability(tuple(first + jitter for jitter in range(3)), deadline - tick,
                                  VesicleChannel.encounter_probability(span))
    # A report may be redundant or may describe a local transient. Discount
    # the upper bound on the service that preparation could recover.
    leverage = 0.47 * WINDOW * (PREPARED_INFLOW + 0.64 * BASAL)
    return timely * leverage - packet_cost(span)


def run_episode(args: tuple[int, str, str, int]) -> dict:
    seed, family, policy, fixed_tick = args
    scene = scene_for(seed, "heading" if family == "mixed" else "development" if family == "internal" else family,
                      "ordinary")
    body = make_body(scene, tissue_type=ObservedTissue)
    starts = inlet_onset_map(scene)
    if family == "internal":
        starts.fill(TICKS + 1)
    target_eta = arrival(scene, (0, 0)) if family != "internal" else None
    work_start = scene.eta - 3 if family in ("internal", "mixed") else TICKS + 1
    stations = {node_at(scene.center, point): point for point in scene.sensors
                if node_at(scene.center, point) != body.network.failed}
    near = min(stations, key=lambda n: (body.network.distance(n, body.site), n))
    # The base vesicle interface accepts diagnostic requests at its witness.
    body.witness = near
    remote_span = body.network.distance(near, body.site)
    uses_spatial = policy in ("threshold", "reserve_planner", "ledger_planner", "ledger_selective")
    uses_ledger = policy in ("ledger_planner", "ledger_selective", "ledger_local", "ledger_sensors")
    rng = Random(seed + 381)
    sensor_noise = [tuple(rng.uniform(-0.018, 0.018) for _ in range(len(stations) + 2))
                    for _ in range(TICKS)]
    observation = Observation(body.node_reserves[body.site])
    queued, detected, events = {}, {}, []
    forecast = None
    prep_tick = curtail_tick = query_tick = None
    sample_ticks = []
    response_cost = sensor_cost = optional_deferred = delivered = offered = 0.0
    probable_reply = None
    first_read = None
    reports_sent = 0
    while body.tick < TICKS:
        tick = body.tick
        if prep_tick is not None and tick == prep_tick + WINDOW:
            body.prepared.discard(body.site)
        available = ("wait",)
        if prep_tick is None and observation.reserve >= PREPARE_COST:
            available += ("prepare",)
        if curtail_tick is None and observation.reserve >= CURTAIL_COST:
            available += ("curtail",)
        plan = Plan("wait", 0.0)
        # No policy receives the hidden start time or any future sensor event.
        if tick >= 6:
            if policy in PLANNERS:
                ready_to_sample = (uses_ledger and len(sample_ticks) < 3 and observation.reserve >= SAMPLE_COST
                                   and (not sample_ticks or tick - sample_ticks[-1] >= 4))
                plan = choose_plan(tick, observation, forecast, ledger=uses_ledger, can_sample=ready_to_sample,
                                   remote_span=remote_span if uses_spatial and query_tick is None else None,
                                   available=available)
                if policy == "ledger_sensors" and ready_to_sample and tick in (19, 25, 31):
                    plan = Plan("sample", plan.utility, 1)
            elif policy == "fixed" and tick == fixed_tick and "prepare" in available:
                plan = Plan("prepare", 0)
            elif policy in ("reactive", "threshold") and "prepare" in available:
                imminent = forecast is not None and forecast.likelihood_within(0, tick + 1, tick + 10) >= 0.65
                if imminent or observation.reserve < NODE_ALARM + 0.28:
                    plan = Plan("prepare", 0)

        before = body.node_reserves[body.site]
        sample_paid = plan.action == "sample" and body.pay_at(body.site, SAMPLE_COST)
        if plan.action == "prepare" and body.pay_at(body.site, PREPARE_COST):
            prep_tick = tick
            response_cost += PREPARE_COST
            body.prepared.add(body.site)
        if plan.action == "curtail" and body.pay_at(body.site, CURTAIL_COST):
            curtail_tick = tick
            response_cost += CURTAIL_COST
        if plan.action == "query":
            token = body.channel.release(body, body.site, near, (REQUEST, ""), 0.0)
            # Do not assume success. The observer records no new information
            # and can act locally while the request and reply are in flight.
            if token is not None:
                query_tick, probable_reply = tick, plan.on_time_probability
        own_load = 0.27 if work_start <= tick < work_start + 13 else 0.0
        curtailed = curtail_tick is not None and tick < curtail_tick + WINDOW
        if curtailed:
            optional_deferred += own_load
        else:
            body.apply_load(body.site, own_load)
        demand = essential(tick)
        delivered += demand - body.apply_load(body.site, demand)
        offered += demand
        expose(body, starts)
        body.advance()

        if sample_paid:
            sensor_cost += SAMPLE_COST
            sample_ticks.append(body.tick)
            reading = body.external_inlet + sensor_noise[tick][-1]
            observation.inlet_sample = (body.tick, reading < 0.085)
        observation.reserve = body.node_reserves[body.site]
        observation.reserve_change = observation.reserve - before
        observation.work_command = own_load
        observation.gift_balance = 0.65 * observation.gift_balance + 0.35 * (body.incoming - body.outgoing)

        if uses_spatial:
            for index, station in enumerate(stations):
                value = body.availability.get(station, 1.0) + sensor_noise[tick][index]
                if station not in detected and value < 0.085:
                    detected[station] = queued[station] = body.tick
            for station, time in tuple(queued.items()):
                if policy == "ledger_selective":
                    span = body.network.distance(station, body.site)
                    margin = report_margin(body.tick, time, abs(stations[station][1]), span)
                    if reports_sent >= REPORT_LIMIT or margin <= 0:
                        del queued[station]
                        continue
                if body.channel.release(body, station, body.site, (SIGNAL, str(time)), 0.0) is not None:
                    reports_sent += 1
                    del queued[station]
            changed = False
            for offer, _ in tuple(body.channel.received.values()):
                if offer.signal is None:
                    continue
                code, payload = offer.signal
                if code == SIGNAL and offer.source in stations:
                    events.append(Event(offer.source, stations[offer.source], int(payload), body.tick))
                    changed = True
                elif code == REQUEST and offer.source == body.site and offer.recipient == near:
                    measured = body.availability[near] + sensor_noise[tick][-2]
                    body.channel.release(body, near, body.site, (REPLY, f"{body.tick}:{int(measured < 0.085)}"), 0.0)
                elif code == REPLY and offer.source == near:
                    time, low = map(int, payload.split(":"))
                    observation.remote_sample = (time, bool(low), round(1.4 * abs(stations[near][1])))
                    first_read = body.tick
            if changed:
                forecast = infer(events, "plane", (1.4, 2.0))
        body.channel.received.clear()

    communication = body.channel.release_energy + body.channel.unpack_energy
    cost = communication + sensor_cost + response_cost + OPTIONAL_WORK_WEIGHT * optional_deferred
    return {"seed": seed, "family": family, "policy": policy, "fixed_tick": fixed_tick,
            "delivered": delivered, "offered": offered, "utility": delivered - cost,
            "energy_cost": communication + sensor_cost + response_cost, "sensor_cost": sensor_cost,
            "communication": communication, "response_cost": response_cost,
            "optional_deferred": optional_deferred, "preparation_tick": prep_tick, "curtail_tick": curtail_tick,
            "query_tick": query_tick, "query_predicted_timely": probable_reply, "reply_tick": first_read,
            "sensor_samples": len(sample_ticks), "spatial_reports_sent": reports_sent, "spatial_reports": len(events), "target_eta": target_eta,
            "final_gift_balance": observation.gift_balance, "energy_error": body.energy_error}


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for name in POLICIES:
        chosen = [row for row in rows if row["policy"] == name]
        summary[name] = {
            "episodes": len(chosen),
            "utility": mean(row["utility"] for row in chosen),
            "essential_fraction": sum(row["delivered"] for row in chosen) / sum(row["offered"] for row in chosen),
            "mean_energy_cost": mean(row["energy_cost"] for row in chosen),
            "mean_optional_deferred": mean(row["optional_deferred"] for row in chosen),
            "mean_communication": mean(row["communication"] for row in chosen),
            "actions": dict(Counter(
                action for row in chosen for action, count in (
                    ("prepare", row["preparation_tick"] is not None), ("curtail", row["curtail_tick"] is not None),
                    ("query", row["query_tick"] is not None), ("sample", row["sensor_samples"]),
                ) for _ in range(count)
            )),
            "max_energy_error": max(row["energy_error"] for row in chosen),
        }
    by_episode = {(row["seed"], row["family"], row["policy"]): row for row in rows}
    seeds = sorted({row["seed"] for row in rows})
    pairs = {}
    for policy, baseline in (("ledger_planner", "fixed"), ("ledger_planner", "reactive"),
                             ("ledger_planner", "threshold"), ("ledger_planner", "reserve_planner"),
                             ("ledger_planner", "ledger_local"), ("ledger_sensors", "ledger_local"),
                             ("ledger_selective", "ledger_planner"), ("ledger_selective", "ledger_local"),
                             ("ledger_local", "fixed"), ("ledger_local", "reactive")):
        per_seed = [mean(by_episode[seed, family, policy]["utility"] -
                         by_episode[seed, family, baseline]["utility"] for family in SCENARIOS)
                    for seed in seeds]
        pairs[f"{policy}_vs_{baseline}"] = {"difference": mean(per_seed),
                                          "seed_interval": cluster_interval(per_seed)}
    return {"policies": summary, "paired_utility": pairs}


def run_study(seeds: int, start: int, development: int, jobs: int) -> dict:
    with ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else nullcontext() as pool:
        run = pool.map if pool else map
        # The fixed response is tuned only on separate development seeds.
        fixed_candidates = (21, 27, 33, 39, TICKS)
        train = list(run(run_episode, product(range(development), SCENARIOS, ("fixed",), fixed_candidates)))
        trained = {tick: mean(row["utility"] for row in train if row["fixed_tick"] == tick)
                   for tick in fixed_candidates}
        fixed_tick = max(trained, key=trained.get)
        cases = product(range(start, start + seeds), SCENARIOS, POLICIES, (fixed_tick,))
        rows = list(run(run_episode, cases))
    return {"size": SIZE, "held_out_seeds": seeds, "start_seed": start, "development_seeds": development,
            "fixed_tick": fixed_tick, "development_utility": trained,
            "summary": summarize(rows), "trials": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--start", type=int, default=500)
    parser.add_argument("--development", type=int, default=6)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if min(args.seeds, args.development, args.jobs) < 1 or args.start < args.development:
        parser.error("positive run sizes and a nonoverlapping seed split are required")
    print(json.dumps(run_study(args.seeds, args.start, args.development, args.jobs), separators=(",", ":")))


if __name__ == "__main__":
    main()
