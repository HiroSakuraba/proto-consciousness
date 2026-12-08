"""A two-region experiment joining physical reserve, active probes, and plastic wiring."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
import json
from random import Random
from statistics import mean
from typing import Callable, ClassVar

import numpy as np

from .adaptive_relay import Adaptation, Delivery, Network, distance, route_incident, seed_ring
from .adaptive_study import randomized_links
from .contract import MAX_UPTAKE
from .physics import debit, take_up
from .stage_c import ALARM_E
from .stage_d import LikelihoodTable, commit_label
from .two_organisms import Observation

SIZE = 32
CAUSES = ("world_change", "actuator_weak", "link_fault")
PROBES = ("external", "actuator", "link_ping")
READINGS = (("obstacle", "clear"), ("weak", "strong"), ("no_echo", "echo"))
DEADLINE = 16
FOLLOW_UP = 20
INITIAL_RESERVE = 24.0
WIRE_UPKEEP = 0.009
HOP_ENERGY = 0.13
HOP_LIMIT = 32
ROUTE_LEG = 7
BASE_COSTS = (1.6, 1.2, 0.8)
# The experiment's test equipment has different false-positive and miss rates.
SENSOR_ERRORS = ((0.07, 0.04), (0.21, 0.14), (0.27, 0.13))


def region(node: int, size: int = SIZE) -> int:
    return node // (size // 2)


@dataclass(frozen=True)
class Incident:
    seed: int
    site: int
    witness: int
    cause: int
    declining: bool
    failed_relay: int | None = None


@dataclass
class World:
    blocked: bool
    weak: bool
    drive_link_down: bool

    def can_move(self) -> bool:
        return not (self.blocked or self.weak or self.drive_link_down)

    def repair(self, diagnosis: int) -> None:
        if diagnosis == 0:
            self.blocked = False  # take the detour
        elif diagnosis == 1:
            self.weak = False  # service the drive
        else:
            self.drive_link_down = False  # switch to the backup drive channel

    def read(self, probe: int, draw: float, *, steered: bool = False) -> int:
        positive = (self.blocked, self.weak, self.drive_link_down)[probe]
        false_positive, miss = (0.025, 0.015) if steered else SENSOR_ERRORS[probe]
        return int(draw >= (1.0 - miss if positive else false_positive))


@dataclass
class Body:
    retry_power_after: ClassVar[int | None] = None
    network: Network
    patient: int
    declining: bool
    upkeep_rate: float = WIRE_UPKEEP
    reserves: list[float] = field(default_factory=lambda: [INITIAL_RESERVE] * 2)
    source: float = 160.0
    dissipated: float = 0.0
    tick: int = 0
    distress: list[int] = field(default_factory=lambda: [0, 0])
    lowest: float = INITIAL_RESERVE
    active_energy: float = 0.0
    traffic_cost: int = 0
    deliveries: list[Delivery] = field(default_factory=list)
    patch_wire: list[float] = field(init=False)
    sensed_trend: float = field(init=False)
    initial_energy: float = field(init=False)
    size_ratio: float = field(init=False)

    def _configure_energy_budget(self) -> None:
        if self.network.size < 4 or self.network.size % 2:
            raise ValueError("The embodied study needs two equal regions of at least two nodes")
        self.size_ratio = self.network.size / SIZE
        self.source *= self.size_ratio
        self.reserves = [energy * self.size_ratio for energy in self.reserves]
        self.lowest *= self.size_ratio
        self.initial_energy = sum(self.reserves) + self.source

    def patch_of(self, node: int) -> int:
        return region(node, self.network.size)

    def __post_init__(self) -> None:
        self._configure_energy_budget()
        self.patch_wire = [
            sum(self.network.wire_at(node) for node in range(self.network.size) if self.patch_of(node) == patch) / 2
            for patch in range(2)
        ]
        # Initialize from two pre-incident reserve readings at identical current reserves.
        reserve = self.reserves[self.patient]
        previous = reserve - (self.inflow(self.patient) - 1.25 * self.size_ratio - self.upkeep(self.patient))
        self.sensed_trend = reserve - previous

    def upkeep(self, patch: int) -> float:
        return self.upkeep_rate * self.patch_wire[patch]

    def inflow(self, patch: int) -> float:
        inflow = 0.18 if patch == self.patient and self.declining and self.tick <= 9 else 2.3
        return inflow * self.size_ratio

    def pay(self, patch: int, amount: float, *, active: bool = False) -> bool:
        if active and self.reserves[patch] < amount:
            return False
        self.reserves[patch], paid, _ = debit(self.reserves[patch], amount)
        self.dissipated += paid
        if active:
            self.active_energy += paid
        return True

    def pay_at(self, node: int, amount: float) -> bool:
        return self.pay(self.patch_of(node), amount, active=True)

    def authorize_hop(self, source: int, target: int, cost: int) -> bool:
        return self.pay_at(source, HOP_ENERGY * cost)

    def open_view(self, node: int) -> bool:
        return False

    def view_is_open(self, node: int) -> bool:
        return False

    def forecast(self, site: int, witness: int) -> tuple[float, float, tuple[int, ...], tuple[float, ...]]:
        span = self.network.distance(site, witness)
        direct = witness in self.network.neighbors[site]
        remote_ticks = 3 if direct else 1 + 2 * min(4, span)
        hop_estimate = 1 if direct else remote_ticks // 2
        remote_cost = HOP_ENERGY * (8 * hop_estimate + span)
        floor = ALARM_E * self.size_ratio + 1
        return self.reserves[self.patient], floor, (remote_ticks, 1, 1), (remote_cost, *BASE_COSTS[1:])

    def evidence_delivery_probability(self, probe: int, site: int, witness: int) -> float:
        return 1.0

    def fund_repair(self, site: int, amount: float, deadline: int) -> bool:
        return self.pay_at(site, amount)

    def advance(self, *, conserving: bool = False) -> None:
        self.tick += 1
        for patch in range(2):
            before = self.reserves[patch]
            basal = (0.45 if patch == self.patient and conserving else 1.25) * self.size_ratio
            self.pay(patch, basal)
            # Both endpoints contribute to upkeep, including idle links.
            self.pay(patch, self.upkeep(patch))
            intake = min(self.inflow(patch), 36.0 * self.size_ratio - self.reserves[patch])
            self.reserves[patch], self.source, _ = take_up(
                self.reserves[patch], self.source, intake, cap=MAX_UPTAKE * self.size_ratio,
            )
            if patch == self.patient:
                # Compare readings across a physiological tick and subtract the
                # known saving from conserving. Packets and probes are debited
                # between these readings, so they do not masquerade as a supply trend.
                self.sensed_trend = self.reserves[patch] - before - (1.25 * self.size_ratio - basal)
            self.distress[patch] += int(self.reserves[patch] < ALARM_E * self.size_ratio)
        self.lowest = min(self.lowest, *self.reserves)

    def send(
        self, source: int, target: int, probe: str, symbol: str, deadline: int, *, training: bool,
        leg_limit: int = ROUTE_LEG, crossing: Callable[[int, int], bool] | None = None,
    ) -> bool:
        ticks = min(leg_limit, deadline - self.tick)
        if ticks <= 0:
            return False
        start = self.tick
        delivery = route_incident(
            self.network, target, (Observation(len(self.deliveries), source, probe, symbol),),
            deadline=ticks, hop_budget=HOP_LIMIT, cost_budget=420, acknowledge=training,
            authorize_hop=self.authorize_hop, advance_tick=self.advance, allow_link=crossing,
            retry_power_after=self.retry_power_after,
        )
        self.deliveries.append(delivery)
        self.traffic_cost += delivery.traffic.cost
        if not delivery.observations:
            # A failed endpoint provides no instant oracle about missing packets.
            while self.tick < start + ticks:
                self.advance()
        return bool(delivery.observations)

    @property
    def energy_error(self) -> float:
        return abs(sum(self.reserves) + self.source + self.dissipated - self.initial_energy)


@dataclass(frozen=True)
class Trial:
    correct: bool
    wrong: bool
    recovered_by_deadline: bool
    recovery_tick: int
    distress_ticks: int
    donor_distress_ticks: int
    worst_reserve: float
    active_energy: float
    traffic_cost: int
    remote_read: bool
    remote_route_interrupted: bool
    remote_route_repaired: bool
    failed_or_repair_hops: int
    interregion: bool
    witness_distance: int
    first_action: str
    brier: float
    energy_error: float
    steered_observation: bool = False


def base_model() -> LikelihoodTable:
    """The rough prior returned to by the acquired-belief ablation."""
    table = LikelihoodTable()
    for probe_index, (probe, readings) in enumerate(zip(PROBES, READINGS, strict=True)):
        for cause_index, cause in enumerate(CAUSES):
            table.counts[probe][readings[int(probe_index != cause_index)]][cause] += 1
    return table


def matrices(table: LikelihoodTable) -> np.ndarray:
    return np.array([
        [[table.likelihood(probe, reading, cause) for cause in CAUSES] for reading in readings]
        for probe, readings in zip(PROBES, READINGS, strict=True)
    ])


def draw_for(incident: Incident, probe: int, count: int) -> float:
    # Stable across ablations even when they choose different probes or ordering.
    return Random(incident.seed * 101 + probe * 7 + count).random()


def take_reading(
    body: Body, incident: Incident, world: World, probe: int, count: int, *, training: bool
) -> int | None:
    if probe in (0, 3):
        steered = probe == 3
        if not body.send(incident.site, incident.witness, "watch", "shortfall", DEADLINE, training=training):
            return None
        if steered and not body.open_view(incident.witness):
            return None
        if not body.pay_at(incident.witness, BASE_COSTS[0]):
            return None
        body.advance()
        if steered and not body.view_is_open(incident.witness):
            return None
        reading = world.read(0, draw_for(incident, probe, count), steered=steered)
        if not body.send(
            incident.witness, incident.site, PROBES[0], READINGS[0][reading],
            DEADLINE, training=training,
        ):
            return None
        return reading
    if body.pay_at(incident.site, BASE_COSTS[probe]):
        body.advance()
        return world.read(probe, draw_for(incident, probe, count))
    body.advance(conserving=True)
    return None


def probe_value(prob: np.ndarray, model: np.ndarray) -> float:
    joint = model * prob
    outcomes = joint.sum(axis=1)
    return float(np.sum(joint * np.log2(model / outcomes[:, None])))


def choose_probe(
    body: Body, site: int, witness: int, prob: np.ndarray, model: np.ndarray,
    attempts: list[int], *, clamp: bool, remote_enabled: bool = True,
) -> int | None:
    # The present reserve is identical for both trends at onset. The earlier
    # reserve samples imply the slope; the clamp removes just its forecast term.
    slope = 0.0 if clamp else min(0.0, body.sensed_trend)
    reserve, floor, durations, costs = body.forecast(site, witness)
    scores = {}
    for index, (duration, cost, outcomes) in enumerate(zip(durations, costs, model, strict=True)):
        if not remote_enabled and index in (0, 3):
            continue
        predicted = reserve - cost + duration * slope
        if attempts[index] >= (1 if index in (0, 3) else 3) or body.tick + duration >= DEADLINE:
            continue
        if predicted < floor:
            continue
        success = body.evidence_delivery_probability(index, site, witness)
        scores[index] = success * probe_value(prob, outcomes) - 0.008 * duration - 0.012 * cost
    if not scores:
        return None
    return max(scores, key=scores.__getitem__)


def run_trial(
    incident: Incident, network: Network, model: np.ndarray, *, clamp: bool = False,
    upkeep_rate: float = WIRE_UPKEEP, body: Body | None = None, remote_enabled: bool = True,
) -> Trial:
    if body is None:
        body = Body(network, region(incident.site, network.size), incident.declining, upkeep_rate)
    world = World(*(incident.cause == i for i in range(3)))
    assert not world.can_move()  # Every cause produces the same initial shortfall.
    prob = np.full(3, 1 / 3)
    attempts = [0] * len(model)
    diagnosis = None
    recovered = None
    remote_read = False
    steered_observation = False
    first_action = ""
    while body.tick < DEADLINE - 1:
        probe = choose_probe(body, incident.site, incident.witness, prob, model, attempts,
                             clamp=clamp, remote_enabled=remote_enabled)
        if not first_action:
            first_action = "conserve" if probe is None else (*PROBES, "steer_view")[probe]
        if probe is None:
            body.advance(conserving=True)
            continue
        attempts[probe] += 1
        reading = take_reading(body, incident, world, probe, attempts[probe], training=False)
        if reading is None:
            continue
        remote_read |= probe in (0, 3)
        steered_observation |= probe == 3
        prob *= model[probe, reading]
        prob /= prob.sum()
        diagnosis = commit_label(prob, CAUSES)
        if diagnosis is not None:
            break

    if diagnosis is not None and body.tick < DEADLINE and body.fund_repair(incident.site, 2.4, DEADLINE):
        world.repair(CAUSES.index(diagnosis))
        body.advance()
        if world.can_move():
            recovered = body.tick
    while body.tick < FOLLOW_UP:
        body.advance(conserving=True)

    target = np.eye(3)[incident.cause]
    return Trial(
        correct=diagnosis == CAUSES[incident.cause],
        wrong=diagnosis is not None and diagnosis != CAUSES[incident.cause],
        recovered_by_deadline=recovered is not None,
        recovery_tick=recovered if recovered is not None else FOLLOW_UP + 1,
        distress_ticks=body.distress[body.patient], donor_distress_ticks=body.distress[1 - body.patient],
        worst_reserve=body.lowest, active_energy=body.active_energy, traffic_cost=body.traffic_cost,
        remote_read=remote_read,
        remote_route_interrupted=any(delivery.interrupted for delivery in body.deliveries),
        remote_route_repaired=any(delivery.repair_ticks for delivery in body.deliveries),
        failed_or_repair_hops=sum(delivery.traffic.failures + delivery.traffic.backtracks
                                  for delivery in body.deliveries),
        interregion=body.patch_of(incident.site) != body.patch_of(incident.witness),
        witness_distance=network.distance(incident.site, incident.witness),
        first_action=first_action,
        brier=float(np.sum((prob - target) ** 2)),
        energy_error=body.energy_error,
        steered_observation=steered_observation,
    )


def training_sites(seed: int, size: int = SIZE) -> list[tuple[int, int]]:
    rng = Random(seed)
    distances = (3, 4, 6, 8, 10, 13)
    if size > SIZE:
        distances += (size // 16, size // 8, size // 4)
    return [(site, (site + rng.choice((-1, 1)) * rng.choice(distances)) % size)
            for site in range(0, size // 2, max(2, size // 64)) for _ in range(3)]


def acquire(seed: int, epochs: int, *, size: int = SIZE) -> tuple[Adaptation, LikelihoodTable, int]:
    network = Network(size, seed_ring(size))
    adaptation = Adaptation(network, 0.18, False, explore=True, exploration_rng=Random(seed + 300))
    table = base_model()
    sites = training_sites(seed, size)
    regional_use = Counter()
    for epoch in range(epochs):
        deliveries = []
        for index, (site, witness) in enumerate(sites):
            for cause in range(3):
                probe = (index + epoch + cause) % 3
                incident = Incident(seed * 10000 + epoch * 100 + index * 3 + cause, site, witness, cause, False)
                body = Body(network, region(site, size), False)
                world = World(*(cause == i for i in range(3)))
                reading = take_reading(body, incident, world, probe, 1, training=True)
                if reading is not None:
                    table.observe(PROBES[probe], READINGS[probe][reading], CAUSES[cause])
                deliveries.extend(body.deliveries)
        for delivery in deliveries:
            for path in delivery.acknowledged:
                regional_use.update(path[1:-1])
        adaptation.update(deliveries, epoch)
    gateway = max(range(size), key=lambda node: (regional_use[node], len(network.neighbors[node]), -node))
    return adaptation, table, gateway


def evaluation_cases(seed: int, pairs: int, gateway: int, *, shifted: bool) -> list[Incident]:
    rng = Random(seed + (5511 if shifted else 1663))
    trials = []
    for index in range(pairs):
        site = rng.choice([i for i in range(16 if shifted else 0, 32 if shifted else 16) if i != gateway])
        distances = (3, 4, 5, 6, 7) if index % 4 == 0 else (8, 9, 10, 11, 12, 13)
        candidates = [
            witness for witness in range(SIZE)
            if witness != gateway and distance(SIZE, site, witness) in distances
            and (not shifted or index % 4 == 0 or region(witness) != region(site))
        ]
        witness = rng.choice(candidates)
        base = Incident(seed * 10000 + index + (8200 if shifted else 7200), site, witness, index % 3, False)
        trials.extend((base, replace(base, declining=True)))
    return trials


def summary(rows: list[Trial]) -> dict:
    metadata = {"first_action", "energy_error", "interregion", "witness_distance"}
    data = {key: mean(getattr(row, key) for row in rows)
            for key in asdict(rows[0]) if key not in metadata}
    distant = [row for row in rows if row.interregion and row.witness_distance >= 8]
    data["distant_trials"] = len(distant)
    data["distant_remote_read"] = mean(row.remote_read for row in distant) if distant else None
    data["max_energy_error"] = max(row.energy_error for row in rows)
    data["first_actions"] = dict(Counter(row.first_action for row in rows))
    return data


def experiment(seeds: int, pairs: int, epochs: int) -> dict:
    arms = ("adapted", "reset_links", "wire_matched_random", "reset_beliefs", "clamp_trend",
            "reset_links_and_beliefs", "adapted_half_upkeep")
    conditions = ("familiar_region", "shifted_region", "shifted_with_relay_cut")
    records = {condition: {arm: [] for arm in arms} for condition in conditions}
    blocks = []
    training = []
    weak_model = matrices(base_model())
    for seed in range(seeds):
        adaptation, table, gateway = acquire(seed, epochs)
        learned = adaptation.network.links
        shuffled = randomized_links(SIZE, learned, seed + 4096)
        acquired = matrices(table)
        layouts = {arm: learned for arm in arms}
        layouts["reset_links"] = layouts["reset_links_and_beliefs"] = seed_ring(SIZE)
        layouts["wire_matched_random"] = shuffled
        training.append({
            "seed": seed, "gateway": gateway, "learned_links": len(learned),
            "learned_wire": adaptation.network.wire,
            "matched_wire": Network(SIZE, shuffled).wire,
            "training_traffic_cost": adaptation.training_cost,
            "development_control_cost": adaptation.beacon_cost + adaptation.handshake_cost + adaptation.audit_cost,
            "construction_wire": adaptation.built_wire, "development_upkeep_cost": adaptation.maintenance_cost,
        })
        shifts = evaluation_cases(seed, pairs, gateway, shifted=True)
        demands = (
            evaluation_cases(seed, pairs, gateway, shifted=False), shifts,
            [replace(incident, failed_relay=gateway) for incident in shifts],
        )
        block = {"seed": seed}
        for condition, incidents in zip(conditions, demands, strict=True):
            block[condition] = {}
            for arm in arms:
                calibration = weak_model if arm in ("reset_beliefs", "reset_links_and_beliefs") else acquired
                rows = [
                    run_trial(
                        incident, Network(SIZE, layouts[arm], failed=incident.failed_relay),
                        calibration, clamp=arm == "clamp_trend",
                        upkeep_rate=WIRE_UPKEEP / 2 if arm == "adapted_half_upkeep" else WIRE_UPKEEP,
                    )
                    for incident in incidents
                ]
                records[condition][arm].extend(rows)
                block[condition][arm] = summary(rows)
        blocks.append(block)

    summarized = {}
    for condition, results in records.items():
        summarized[condition] = {}
        for arm, rows in results.items():
            summarized[condition][arm] = {
                "pooled": summary(rows), "recovering": summary(rows[::2]), "declining": summary(rows[1::2]),
                "first_action_switches": sum(a.first_action != b.first_action for a, b in zip(rows[::2], rows[1::2], strict=True)),
                "pairs": len(rows) // 2,
            }
    return {"seeds": seeds, "pairs_per_seed": pairs, "epochs": epochs, "training": training,
            "conditions": summarized, "seed_summaries": blocks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--pairs", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if min(args.seeds, args.pairs, args.epochs) <= 0:
        parser.error("seeds, pairs, and epochs must all be positive")
    print(json.dumps(experiment(args.seeds, args.pairs, args.epochs), indent=2))


if __name__ == "__main__":
    main()
