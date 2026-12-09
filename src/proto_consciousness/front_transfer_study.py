"""Blind moving-front transfer and causal swap of a shared forecast."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from itertools import product
import json
from random import Random
from statistics import mean, median

import numpy as np

from .embodied_study import SIZE as BASE_SIZE
from .front_study import WIDTH, SheetNetwork, SheetTissue, sheet_links
from .internal_model_study import DeliveryControl
from .long_range_study import SIZE
from .split_evidence_study import cluster_interval
from .tissue import PREPARE_COST, REGION_SIZE, Metabolism, Physiology
from .vesicles import VesicleChannel, VesicleRule

TICKS = 60
DURATION = 9
KNOWN_LEAD = 6
SIGNAL = "front_sample"
TRANSPORTS = ("ordinary", "loss_free")
FAMILIES = ("speed", "heading", "layout", "lesion", "sham", "away")
MODELS = ("lookup", "plane")
TRAIN_ARRAY = ((-5, -15), (4, -15), (0, -12), (-5, -9), (4, -9), (0, -6))
HELD_ARRAY = ((-4, -18), (4, -16), (-1, -13), (5, -11), (-6, -8), (2, -6))
SWAP_ARRAY = ((-5, -18), (5, -18), (-1, -16), (-4, -14), (4, -14), (1, -11))
TARGETS = ((0, 0), (5, 0))
TIME_BINS = np.arange(-22, TICKS + 24)
ETA_GRID, X_GRID, Y_GRID = (
    part.ravel() for part in np.meshgrid(np.arange(-10, TICKS + 9),
                                        np.arange(-1.6, 1.61, 0.2),
                                        (-2.5, -1.75, -1.2, -0.8, 0.8, 1.0, 1.25, 1.5, 1.8, 2.15, 2.5),
                                        indexing="ij")
)


@dataclass(frozen=True)
class Scene:
    seed: int
    family: str
    transport: str
    center: int
    sensors: tuple[tuple[int, int], ...]
    eta: int
    dx: float
    dy: float


@dataclass
class FrontTissue(SheetTissue):
    """Measure available inlet before uptake is capped by storage."""
    sensors: frozenset[int] = frozenset()
    availability: dict[int, float] = field(default_factory=dict, init=False)

    def structural_links(self):
        return self.network.links

    def ambient_inflow(self, node: int, patch: int) -> float:
        inlet = super().ambient_inflow(node, patch)
        if node in self.sensors:
            self.availability[node] = inlet
        return inlet


def scene_for(seed: int, family: str, transport: str) -> Scene:
    rng = Random(seed + 4513)
    # The target row and sensor locations move between test families.
    center = SIZE // 2 + WIDTH * (4 if family in ("layout", "lesion") else 2) + rng.randrange(11, 21)
    sensors = HELD_ARRAY if family in ("layout", "lesion") else TRAIN_ARRAY
    eta = 33 + rng.randrange(-2, 3)
    dy = (1.25, 1.5)[seed % 2]
    dx = (-0.32, 0.32)[seed % 2]
    if family == "speed":
        dy = (0.8, 2.15)[seed % 2]
        eta = (32, 43)[seed % 2] + rng.randrange(-2, 3)
    elif family == "heading":
        dx = (-1.0, 1.0)[seed % 2]
    elif family == "away":
        eta, dy = (-1, -1.5)
    elif family in ("early", "late"):
        eta, dx, dy = (35 if family == "early" else 47), 0.2, 1.8
        sensors = SWAP_ARRAY
    return Scene(seed, family, transport, center, sensors, eta, dx, dy)


def arrival(scene: Scene, point: tuple[int, int]) -> int | None:
    x, y = point
    if scene.family == "away" and y > -4:
        return None
    if scene.family == "sham":
        return 9 + abs(x) if point in scene.sensors[:2] else None
    tick = round(scene.eta + scene.dx * x + scene.dy * y)
    return max(1, tick)


def node_at(center: int, point: tuple[int, int]) -> int:
    return center + point[0] + WIDTH * point[1]


def make_body(scene: Scene, *, tissue_type: type[FrontTissue] = FrontTissue) -> FrontTissue:
    stations = frozenset(node_at(scene.center, point) for point in scene.sensors)
    failed = node_at(scene.center, scene.sensors[scene.seed % len(scene.sensors)]) if scene.family == "lesion" else None
    links = sheet_links(SIZE)
    if scene.family == "lesion":
        cut = frozenset(node_at(scene.center, (x, -10)) for x in range(-3, 4))
        links = frozenset((a, b) for a, b in links if a not in cut or b != a + WIDTH)
    network = SheetNetwork(SIZE, links, failed=failed)
    channel = DeliveryControl if scene.transport == "loss_free" else VesicleChannel
    return tissue_type(
        network, 1, False, site=scene.center, witness=min(stations),
        source=BASE_SIZE * 0.38 * TICKS,
        physiology=Physiology(metabolism=Metabolism()), sensors=stations | {scene.center},
        channel=channel(scene.seed + 601, VesicleRule(ttl=30)),
    )


@dataclass(frozen=True)
class Event:
    node: int
    point: tuple[int, int]
    seen: int
    received: int


@dataclass
class Trace:
    scene: Scene
    body: FrontTissue
    events: list[Event]
    energy: float
    sent: int


def inlet_onset_map(scene: Scene) -> np.ndarray:
    center_y, center_x = divmod(scene.center, WIDTH)
    points = ((i % WIDTH - center_x, i // WIDTH - center_y) for i in range(SIZE))
    return np.array([arrival(scene, point) or TICKS + 1 for point in points])


def expose(body: FrontTissue, starts: np.ndarray) -> None:
    tick = body.tick + 1
    affected = (starts <= tick) & (tick < starts + DURATION)
    base = 2.3 / REGION_SIZE
    body.inflow_local = np.where(affected, base * 0.30, base).tolist()


def trace_scene(scene: Scene, *, until: int = TICKS) -> Trace:
    body = make_body(scene)
    stations = {node_at(scene.center, point): point for point in scene.sensors}
    starts = inlet_onset_map(scene)
    noise = Random(scene.seed + 1501)
    queued, events, recorded = {}, [], set()
    while body.tick < until:
        tick = body.tick + 1
        expose(body, starts)
        body.apply_load(body.site, 0.20)
        body.advance()
        for station in stations:
            inlet_noise = noise.uniform(-0.018, 0.018)
            if station not in recorded and body.availability.get(station, 1.0) + inlet_noise < 0.085:
                recorded.add(station)
                queued[station] = tick
        for station, time in tuple(queued.items()):
            if body.channel.release(body, station, body.site, (SIGNAL, str(time)), 0.0) is not None:
                del queued[station]
        for offer, _ in body.channel.received.values():
            if offer.signal is not None and offer.signal[0] == SIGNAL and offer.source in stations:
                events.append(Event(offer.source, stations[offer.source], int(offer.signal[1]), tick))
        body.channel.received.clear()
    return Trace(scene, body, events, body.channel.release_energy + body.channel.unpack_energy,
                 body.channel.sent)


@dataclass(frozen=True)
class Forecast:
    """Marginal arrival distributions at the protected and held-out query sites."""
    distributions: tuple[tuple[float, ...], ...]
    evidence: int
    plane_weights: np.ndarray | None = field(default=None, repr=False, compare=False)

    def likelihood_within(self, target: int, first: int, last: int) -> float:
        return sum(p for t, p in zip(TIME_BINS, self.distributions[target], strict=True)
                   if first <= t <= last)

    def eta(self, target: int) -> int:
        weights = self.distributions[target]
        return int(TIME_BINS[np.searchsorted(np.cumsum(weights), 0.5)])

    def interval(self, target: int) -> tuple[int, int]:
        low, high = np.searchsorted(np.cumsum(self.distributions[target]), (0.1, 0.9))
        return int(TIME_BINS[low]), int(TIME_BINS[high])


def fit_lookup(traces: list[Trace]) -> tuple[float, float]:
    values = [(arrival(trace.scene, TARGETS[0]) - event.seen) / -event.point[1]
              for trace in traces for event in trace.events]
    slowness = median(values) if values else 1.35
    # Prediction width is learned only from development worlds.
    residuals = [abs(arrival(trace.scene, TARGETS[0]) - event.seen + slowness * event.point[1])
                 for trace in traces for event in trace.events]
    return slowness, max(1.7, median(residuals) * 1.48) if residuals else 2.5


def project(weights: np.ndarray, point: tuple[int, int]) -> tuple[float, ...]:
    x, y = point
    times = np.rint(ETA_GRID + X_GRID * x + Y_GRID * y)
    bins = np.clip(times.astype(int) - TIME_BINS[0], 0, len(TIME_BINS) - 1)
    return tuple(np.bincount(bins, weights=weights, minlength=len(TIME_BINS)).tolist())


def infer(events: list[Event], model: str, lookup: tuple[float, float]) -> Forecast | None:
    # A single local dip cannot establish a moving front.
    if len({event.node for event in events}) < 2:
        return None
    if model == "lookup":
        slowness, uncertainty = lookup
        eta = median(event.seen - event.point[1] * slowness for event in events)
        weights = np.exp(-0.5 * ((TIME_BINS - eta) / uncertainty) ** 2)
        marginal = tuple((weights / weights.sum()).tolist())
        return Forecast(tuple(marginal for _ in TARGETS), len(events))
    # Broad physical grid, frozen before holdout. Each received event contributes
    # one robust timestamp likelihood. Silence is left unobserved.
    score = np.zeros_like(ETA_GRID, dtype=float)
    for event in events:
        x, y = event.point
        offset = event.seen - (ETA_GRID + X_GRID * x + Y_GRID * y)
        score += np.log(0.003 + np.exp(-0.5 * (offset / 0.95) ** 2))
    weight = np.exp(score - score.max())
    weight /= weight.sum()
    weight.setflags(write=False)
    return Forecast(tuple(project(weight, point) for point in TARGETS), len(events), weight)


def timeline(trace: Trace, model: str, lookup: tuple[float, float]) -> list[Forecast | None]:
    by_tick = {}
    for event in trace.events:
        by_tick.setdefault(event.received, []).append(event)
    belief = None
    events, output = [], [None]
    for tick in range(1, trace.body.tick + 1):
        if tick in by_tick:
            events.extend(by_tick[tick])
            belief = infer(events, model, lookup)
        output.append(belief)
    return output


def score_trace(trace: Trace, model: str, lookup: tuple[float, float]) -> dict:
    forecasts = timeline(trace, model, lookup)
    warnings = [tick for tick, belief in enumerate(forecasts)
                if belief is not None and belief.likelihood_within(0, tick + 1, tick + 10) >= 0.65]
    targets = []
    for index, position in enumerate(TARGETS):
        truth = arrival(trace.scene, position)
        # The scoring clock can use truth to inspect the previously computed
        # timeline; the controller never receives this clock or the true ETA.
        at = max(0, truth - KNOWN_LEAD) if truth is not None else None
        belief = forecasts[at] if at is not None and at < len(forecasts) else None
        predicted = belief.eta(index) if belief is not None else None
        interval = belief.interval(index) if belief is not None else None
        targets.append({"truth": truth, "predicted": predicted, "interval": interval,
                        "error": abs(predicted - truth) if predicted is not None else None})
    first_truth, other_truth = (row["truth"] for row in targets)
    correct_order = None
    if first_truth is not None and other_truth is not None and first_truth != other_truth:
        evaluation_tick = min(first_truth, other_truth) - KNOWN_LEAD
        shared_forecast = forecasts[evaluation_tick] if 0 <= evaluation_tick < len(forecasts) else None
        if shared_forecast is not None:
            correct_order = bool(np.sign(shared_forecast.eta(1) - shared_forecast.eta(0))
                                 == np.sign(other_truth - first_truth))
    truth = targets[0]["truth"]
    first = warnings[0] if warnings else None
    return {"seed": trace.scene.seed, "family": trace.scene.family, "transport": trace.scene.transport,
            "model": model, "targets": targets, "first_alert": first, "correct_order": correct_order,
            "useful_alert": first is not None and truth is not None and 1 <= truth - first <= 10,
            "false_or_mistimed_alert": first is not None and (truth is None or not 1 <= truth - first <= 10),
            "launched": trace.sent, "received": len(trace.events), "transport_energy": trace.energy,
            "events": [asdict(event) for event in trace.events],
            "energy_error": trace.body.energy_error}


def transfer_case(scene: Scene, lookup: tuple[float, float]) -> list[dict]:
    trace = trace_scene(scene)
    return [score_trace(trace, model, lookup) for model in MODELS]


def transfer_summary(rows: list[dict]) -> dict:
    result = {}
    for transport in TRANSPORTS:
        result[transport] = {}
        for family in (*FAMILIES, "fronts"):
            result[transport][family] = {}
            for model in MODELS:
                selected = [row for row in rows if row["transport"] == transport and row["model"] == model
                            and (row["family"] == family or family == "fronts" and row["family"] in FAMILIES[:4])]
                predictions = [target for item in selected for target in item["targets"] if target["error"] is not None]
                possible = sum(target["truth"] is not None for row in selected for target in row["targets"])
                result[transport][family][model] = {
                    "trials": len(selected), "eligible_targets": possible, "forecast_targets": len(predictions),
                    "mae_when_forecast": mean(row["error"] for row in predictions) if predictions else None,
                    "interval_coverage": sum(row["interval"][0] <= row["truth"] <= row["interval"][1]
                                             for row in predictions) / len(predictions) if predictions else None,
                    "interval_mean_width": mean(row["interval"][1] - row["interval"][0]
                                                for row in predictions) if predictions else None,
                    "arrival_orders_scored": sum(row["correct_order"] is not None for row in selected),
                    "arrival_orders_correct": sum(row["correct_order"] is True for row in selected),
                    "useful_alerts": sum(row["useful_alert"] for row in selected),
                    "false_or_mistimed_alerts": sum(row["false_or_mistimed_alert"] for row in selected),
                    "mean_transport_energy": mean(row["transport_energy"] for row in selected),
                    "max_ledger_error": max(row["energy_error"] for row in selected),
                }
        # Models share the exact same receipt history and prediction eligibility.
        # Bootstrap at the seed level across held-out front families.
        active = [row for row in rows if row["transport"] == transport and row["family"] in FAMILIES[:4]]
        by_world = {(r["seed"], r["family"], r["model"]): r for r in active}
        differences = []
        for seed in sorted({r["seed"] for r in active}):
            pairs = [(a["error"], b["error"]) for family in FAMILIES[:4] for a, b in zip(
                by_world[seed, family, "plane"]["targets"], by_world[seed, family, "lookup"]["targets"], strict=True
            ) if a["error"] is not None and b["error"] is not None]
            if pairs:
                differences.append(mean(a - b for a, b in pairs))
        result[transport]["paired_error_plane_minus_lookup"] = {
            "seeds_with_forecasts": len(differences),
            "mean": mean(differences) if differences else None,
            "interval": cluster_interval(differences),
        }
    return result


BLANK = 31
SWAP_STOP = 54
SWAP_ARMS = ("intact", "sham", "swap", "erase")


def delayed_query(belief: Forecast | None, *, point: tuple[int, int], deadline: int) -> dict | None:
    if belief is None or belief.plane_weights is None:
        return None
    mass = project(belief.plane_weights, point)
    eta = int(TIME_BINS[np.searchsorted(np.cumsum(mass), 0.5)])
    probability = sum(p for time, p in zip(TIME_BINS, mass, strict=True) if time <= deadline)
    return {"point": point, "eta": eta, "risk_before_deadline": probability}


def swap_arm(trace: Trace, belief: Forecast | None, query_site: tuple[int, int]) -> dict:
    body = deepcopy(trace.body)
    # Each arm starts from the same bodily snapshot. Packets can still
    # settle and cost energy, but none are delivered to the forecast consumer.
    neighbor = min(body.network.neighbors[body.site])
    hopped = body.authorize_hop(body.site, neighbor, 1)
    before = body.availability[body.site]
    action_tick = None
    query = None
    delivered = 0.0
    starts = inlet_onset_map(trace.scene)
    prepared = False
    while body.tick < SWAP_STOP:
        if body.tick == BLANK + 2:
            query = delayed_query(belief, point=query_site, deadline=BLANK + 10)
        if (action_tick is None and belief is not None
                and belief.likelihood_within(0, body.tick + 1, body.tick + 7) >= 0.65):
            if body.pay_at(body.site, PREPARE_COST):
                action_tick = body.tick
                body.prepared.add(body.site)
                prepared = True
        if prepared and body.tick == action_tick + 12:
            body.prepared.discard(body.site)
        expose(body, starts)
        delivered += 0.45 - body.apply_load(body.site, 0.45)
        body.advance()
        body.channel.received.clear()
    return {"prepared_tick": action_tick, "query": query, "hop_succeeded": hopped,
            "same_time_inlet": before, "service": delivered, "energy_error": body.energy_error}


def swap_case(seed: int, lookup: tuple[float, float]) -> dict:
    traces = {name: trace_scene(scene_for(seed, name, "loss_free"), until=BLANK)
              for name in ("early", "late")}
    beliefs = {name: timeline(trace, "plane", lookup)[-1] for name, trace in traces.items()}
    if any(belief is None for belief in beliefs.values()):
        return {"seed": seed, "eligible": False, "reason": "fewer_than_two_delivered_observations"}
    early, late = beliefs["early"], beliefs["late"]
    assert early is not None and late is not None
    if late.eta(0) - early.eta(0) < 4:
        return {"seed": seed, "eligible": False, "reason": "insufficient_predicted_separation",
                "forecast_etas": (early.eta(0), late.eta(0))}
    # Draw a new query location only after the common blank begins.
    q = (Random(seed + 9731).choice((-6, -3, 3, 7)), 2)
    results = {}
    for name, donor in (("early", "late"), ("late", "early")):
        trace = traces[name]
        original, replacement = beliefs[name], beliefs[donor]
        results[name] = {
            "anticipation_eta": original.eta(0),
            "arms": {arm: swap_arm(trace, payload, q) for arm, payload in zip(
                SWAP_ARMS, (original, deepcopy(original), replacement, None), strict=True
            )},
        }
    return {"seed": seed, "eligible": True, "query_site": q, "worlds": results}


def swap_summary(rows: list[dict]) -> dict:
    report = Counter()
    shifts = []
    for row in rows:
        if not row["eligible"]:
            report[row["reason"]] += 1
            continue
        report["eligible_pairs"] += 1
        worlds = row["worlds"]
        for name, donor in (("early", "late"), ("late", "early")):
            arms = worlds[name]["arms"]
            intact, swapped, erased = (arms[arm] for arm in ("intact", "swap", "erase"))
            report["recipient_forks"] += 1
            report["sham_matches"] += arms["sham"] == intact
            report["query_follows_donor"] += swapped["query"] == worlds[donor]["arms"]["intact"]["query"]
            report["query_changes"] += swapped["query"] != intact["query"]
            report["erase_suppresses_both"] += erased["prepared_tick"] is None and erased["query"] is None
            report["sensing_and_hop_preserved"] += all(
                arm["hop_succeeded"] and arm["same_time_inlet"] == intact["same_time_inlet"]
                for arm in arms.values()
            )
            if intact["prepared_tick"] is not None and swapped["prepared_tick"] is not None:
                shift = swapped["prepared_tick"] - intact["prepared_tick"]
                # Orient both contrasts in the same direction.
                signed_shift = shift if name == "early" else -shift
                report["timed_in_both_arms"] += 1
                report["preparation_follows_swap_direction"] += signed_shift > 0
                shifts.append(signed_shift)
            elif intact["prepared_tick"] != swapped["prepared_tick"]:
                report["swap_changes_action_availability"] += 1
    return {**report, "attempted_pairs": len(rows),
            "mean_signed_preparation_shift": mean(shifts) if shifts else None}


def run_study(development: int, seeds: int, start: int, swap_seeds: int, jobs: int) -> dict:
    with ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else nullcontext() as pool:
        run = pool.map if pool else map
        train = list(run(trace_scene, (scene_for(seed, "development", "loss_free") for seed in range(development))))
        lookup = fit_lookup(train)
        cases = [scene_for(seed, family, transport) for seed, family, transport
                 in product(range(start, start + seeds), FAMILIES, TRANSPORTS)]
        rows = [item for pair in run(transfer_case, cases, [lookup] * len(cases)) for item in pair]
        swap_cases = range(start + seeds, start + seeds + swap_seeds)
        swaps = list(run(swap_case, swap_cases, [lookup] * swap_seeds))
    return {"size": SIZE, "seeds": seeds, "start_seed": start, "development_seeds": development,
            "lookup": lookup, "lead_ticks": KNOWN_LEAD, "blank_tick": BLANK,
            "transfer": transfer_summary(rows), "swap": swap_summary(swaps),
            "transfer_trials": rows, "swap_trials": swaps}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=int, default=12)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--start", type=int, default=400)
    parser.add_argument("--swap-seeds", type=int, default=16)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if min(args.development, args.seeds, args.swap_seeds, args.jobs) < 1 or args.start < args.development:
        parser.error("positive run sizes and a nonoverlapping development split are required")
    print(json.dumps(run_study(args.development, args.seeds, args.start, args.swap_seeds, args.jobs),
                     separators=(",", ":")))


if __name__ == "__main__":
    main()
