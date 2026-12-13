"""Small embodied test of diagnosis and switching between viable repairs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import product
import json
from math import isclose
from random import Random
from statistics import mean

from .adaptive_relay import Network, edge
from .local_repair_study import ACK_COST, BUILD_TICKS, SCOUT_COST
from .physics import debit
from .split_evidence_study import cluster_interval

CAUSES = ("shortage", "brownout")
ROUTES = ("detour", "bridge")
POLICIES = ("idle", "fixed", "informed", "active", "masked", "late", "frozen", "fresh")
CUT_TICKS = (8, 38)
WINDOW = 24
READ_DELAY = 1
ACTUATOR_DELAYS = (0, 1)
LATE_DELAY = 5
READ_COST = 0.04
DETOUR_COST = 0.07
BRIDGE_BUILD = 0.24   # paid independently at both bridge ports
BRIDGE_UPKEEP = 0.010  # combined draw from both endpoints, until exhausted
FLOW_LOSS = 0.030
FLOOR = 0.04
DEMAND = 0.56
BASE_INLET = 0.46
FAULT_LOAD = 0.26
SEED_LAYOUTS = ((3, 5), (4, 3), (5, 4))
HELD_LAYOUTS = ((5, 3), (3, 4), (4, 5))
ORACLE_MARGIN = 0.10
VIABLE_TAIL_FLOOR = 0.65


@dataclass(frozen=True)
class Zone:
    supply: int
    demand: int
    detour: tuple[int, ...]
    repair_reserve: int


@dataclass(frozen=True)
class Visible:
    tick: int
    reserve: float
    last_service: float


@dataclass(frozen=True)
class Reading:
    due: int
    low: bool


@dataclass
class Body:
    """Both regions share a reserve depot, substrate, and a continuous clock."""

    zones: tuple[Zone, Zone]
    network: Network
    reserves: list[float]
    cap: tuple[float, ...]
    seed: int
    inlet_jitter: float
    feeder_jitter: float
    substrate: float = 240.0
    tick: int = 0
    cut_zone: int | None = None
    cause: str | None = None
    last_service: list[float] = field(default_factory=lambda: [0.0, 0.0])
    route: str | None = None
    commands_ready: int = 0
    pending: tuple[int, Reading] | None = None
    handshake: tuple[int, int] | None = None
    bridge_ready: tuple[int, int] | None = None
    bridges: set[int] = field(default_factory=set)
    debits: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    route_delivery: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    initial_energy: float = field(init=False)

    def __post_init__(self) -> None:
        self.initial_energy = self.substrate + sum(self.reserves)

    @property
    def energy_error(self) -> float:
        return abs(self.initial_energy - self.substrate - sum(self.reserves) - sum(self.debits.values()))

    def visible(self, zone: int) -> Visible:
        return Visible(self.tick, self.reserves[self.zones[zone].demand], self.last_service[zone])

    def inlet(self, zone: int) -> float:
        return BASE_INLET + self.inlet_jitter - FAULT_LOAD * (zone == self.cut_zone and self.cause == "shortage")

    def spend(self, node: int, amount: float, account: str) -> float:
        remaining, paid, _ = debit(self.reserves[node], amount)
        self.reserves[node] = remaining
        self.debits[account] += paid
        return paid

    def fund(self, node: int, amount: float) -> None:
        supplied = min(amount, self.cap[node] - self.reserves[node], self.substrate)
        self.reserves[node] += supplied
        self.substrate -= supplied

    def restore_primary(self) -> None:
        if self.cut_zone is not None:
            previous = self.zones[self.cut_zone]
            self.network.add(previous.supply, previous.demand)
            self.cut_zone, self.cause, self.route = None, None, None

    def retire_bridge(self, zone: int) -> bool:
        """Disconnect an idle bridge after its primary conduit is restored."""
        target = self.zones[zone]
        if zone not in self.bridges or zone == self.cut_zone:
            return False
        if target.demand not in self.network.neighbors[target.supply]:
            return False
        self.network.remove(0, target.demand)
        self.bridges.remove(zone)
        return True

    def move_lesion(self, zone: int, cause: str, actuator_delay: int = 0) -> None:
        self.restore_primary()
        target = self.zones[zone]
        self.network.remove(target.supply, target.demand)
        self.cut_zone, self.cause, self.route = zone, cause, None
        self.commands_ready = self.tick + 1 + actuator_delay

    def start_read(self, zone: int, delay: int) -> bool:
        node = self.zones[zone].repair_reserve
        if self.pending is not None or self.reserves[node] < READ_COST:
            return False
        self.spend(node, READ_COST, "read")
        rng = Random(1789 * self.seed + self.tick * 149 + zone * 31)
        low = self.inlet(zone) + rng.gauss(0, 0.105) < 0.33
        self.pending = (zone, Reading(self.tick + delay, low))
        return True

    def receive_read(self, zone: int) -> bool | None:
        if self.pending is None or self.pending[0] != zone:
            return None
        reading = self.pending[1]
        if self.tick < reading.due:
            return None
        self.pending = None
        return reading.low

    def commit(self, zone: int, route: str) -> bool:
        if zone != self.cut_zone or self.route is not None or self.tick < self.commands_ready:
            return False
        target = self.zones[zone]
        if route == "detour":
            if self.reserves[target.supply] < DETOUR_COST:
                return False
            self.spend(target.supply, DETOUR_COST, "build")
        elif route == "bridge":
            if zone not in self.bridges:
                if self.reserves[target.repair_reserve] < SCOUT_COST or self.handshake or self.bridge_ready:
                    return False
                self.spend(target.repair_reserve, SCOUT_COST, "scout")
                self.handshake = (zone, self.tick + 1)
        else:
            raise ValueError(f"unknown repair {route}")
        self.route = route
        return True

    def settle_bridge(self) -> None:
        if self.handshake is not None and self.handshake[1] == self.tick:
            zone = self.handshake[0]
            self.handshake = None
            target = self.zones[zone].repair_reserve
            if self.reserves[0] >= ACK_COST + BRIDGE_BUILD and self.reserves[target] >= BRIDGE_BUILD:
                self.spend(0, ACK_COST, "scout")
                self.spend(0, BRIDGE_BUILD, "build")
                self.spend(target, BRIDGE_BUILD, "build")
                self.bridge_ready = (zone, self.tick + BUILD_TICKS + 3)
        if self.bridge_ready is not None and self.bridge_ready[1] == self.tick:
            zone = self.bridge_ready[0]
            self.bridge_ready = None
            self.network.add(0, self.zones[zone].demand)
            self.bridges.add(zone)
        for zone in sorted(self.bridges):
            target = self.zones[zone].demand
            fee = BRIDGE_UPKEEP / 2
            wallet = self.zones[zone].repair_reserve
            if min(self.reserves[0], self.reserves[wallet]) < fee:
                self.network.remove(0, target)
                self.bridges.remove(zone)
            else:
                self.spend(0, fee, "upkeep")
                self.spend(wallet, fee, "upkeep")

    def settle_flow(self) -> None:
        flows = []
        for zone, target in enumerate(self.zones):
            if zone != self.cut_zone:
                flows.append((target.supply, target.demand, "primary", 0.32))
            elif self.route == "detour":
                flows.extend((a, b, "detour", 0.53) for a, b in zip(target.detour, target.detour[1:]))
            elif self.route == "bridge" and zone in self.bridges:
                flows.append((0, target.demand, "bridge", 0.55))
        # Plan from a snapshot so fuel cannot traverse several hops in one tick.
        before = self.reserves.copy()
        for source, dest, route, capacity in reversed(flows):
            if dest not in self.network.neighbors[source]:
                continue
            moved = min(capacity, max(0, min(before[source], self.reserves[source]) - FLOOR),
                        self.cap[dest] - self.reserves[dest])
            self.reserves[source] -= moved
            self.reserves[dest] += moved * (1 - FLOW_LOSS)
            self.debits["forward"] += moved * FLOW_LOSS
            if dest in (self.zones[0].demand, self.zones[1].demand):
                self.route_delivery[route] += moved * (1 - FLOW_LOSS)

    def step(self) -> None:
        self.fund(0, 0.56)
        for zone, target in enumerate(self.zones):
            short = zone == self.cut_zone and self.cause == "shortage"
            self.fund(target.supply, (0.24 if short else 0.55) + self.feeder_jitter)
        # Both hidden causes yield the same demand-side deficit before a probe.
        # Cap intake by room after the concurrent internal draw to avoid a
        # storage-edge artifact distinguishing the paired histories.
        for zone, target in enumerate(self.zones):
            draw = FAULT_LOAD if zone == self.cut_zone and self.cause == "brownout" else 0.0
            inlet = self.inlet(zone)
            supplied = min(inlet, self.substrate, self.cap[target.demand] - self.reserves[target.demand] + draw)
            self.reserves[target.demand] += supplied
            self.substrate -= supplied
            self.spend(target.demand, draw, "internal_draw")
        self.settle_bridge()
        self.settle_flow()
        for zone, target in enumerate(self.zones):
            self.last_service[zone] = self.spend(target.demand, DEMAND, "service")
        self.tick += 1

    def advance_to(self, tick: int) -> None:
        while self.tick < tick:
            self.step()


def make_body(seed: int, *, held: bool) -> Body:
    layouts = HELD_LAYOUTS if held else SEED_LAYOUTS
    lengths = layouts[seed % len(layouts)]
    next_node = 1   # both repair zones can connect to the same reserve depot
    links, zones = set(), []
    for hops in lengths:
        chain = tuple(range(next_node, next_node + hops + 1))
        wallet = next_node + len(chain)
        next_node = wallet + 1
        links.update(edge(a, b) for a, b in zip(chain, chain[1:]))
        links.add(edge(chain[0], chain[-1]))
        links.add(edge(chain[-1], wallet))
        zones.append(Zone(chain[0], chain[-1], chain, wallet))
    caps = [0.70] * next_node
    caps[0] = 1.0
    reserves = [0.09] * next_node
    for zone in zones:
        caps[zone.demand] = 1.05
        reserves[zone.demand] = 0.25
        reserves[zone.repair_reserve] = 0.62
    assert next_node <= 32
    noise = Random(seed + 619)
    return Body((zones[0], zones[1]), Network(next_node, links), reserves, tuple(caps), seed,
                noise.uniform(-0.014, 0.014), noise.uniform(-0.018, 0.018))


@dataclass(frozen=True)
class Calibrated:
    values: dict
    probability_low: dict[str, float]
    warm_values: dict | None = None

    def choose(self, hops: int, delay: int, external: float, *, warm_bridge: bool = False) -> tuple[str, float]:
        values = self.warm_values if warm_bridge and self.warm_values is not None else self.values
        options = [(route, external * values[hops, delay, "shortage", route]
                    + (1 - external) * values[hops, delay, "brownout", route])
                   for route in ROUTES]
        return max(options, key=lambda option: option[1])

    def posterior(self, low: bool) -> float:
        outside, inside = (self.probability_low[cause] for cause in CAUSES)
        return outside / (outside + inside) if low else (1 - outside) / (2 - outside - inside)

    def wants_read(self, hops: int, actuator_delay: int, *, warm_bridge: bool = False) -> bool:
        chance_low = mean(self.probability_low.values())
        expected = sum(chance * self.choose(hops, max(READ_DELAY, actuator_delay), self.posterior(low),
                                            warm_bridge=warm_bridge)[1]
                       for low, chance in ((True, chance_low), (False, 1 - chance_low)))
        return expected - READ_COST > self.choose(hops, actuator_delay, 0.5, warm_bridge=warm_bridge)[1]


def phase_result(body: Body, zone: int, start: int, spend_before: dict, paths_before: dict,
                 delivered: list[float], route: str | None, **extra) -> dict:
    costs = {key: body.debits[key] - spend_before.get(key, 0.0)
             for key in ("read", "build", "scout", "upkeep", "forward")}
    current_shortfall = longest_shortfall = 0
    for service in delivered:
        current_shortfall = current_shortfall + 1 if service < 0.90 * DEMAND else 0
        longest_shortfall = max(longest_shortfall, current_shortfall)
    return {
        "zone": zone, "start": start, "route": route, "service": sum(delivered),
        "utility": sum(delivered) - sum(costs.values()), "costs": costs,
        "delivered_by_route": {tag: body.route_delivery[tag] - paths_before.get(tag, 0.0) for tag in ROUTES},
        "recovery_tick": next((i + 1 for i in range(len(delivered) - 2)
                               if min(delivered[i:i + 3]) >= 0.90 * DEMAND), None),
        "tail_service_fraction": mean(delivered[-6:]) / DEMAND,
        "longest_service_shortfall": longest_shortfall,
        "energy_error": body.energy_error, **extra,
    }


def score_development(seed: int, observations: list, outcomes: dict) -> None:
    for phase, zone, cause in product(range(2), range(2), CAUSES):
        template = make_body(seed, held=False)
        start = CUT_TICKS[phase]
        template.advance_to(start)
        template.move_lesion(zone, cause)
        template.step()
        # The observer calibration uses the same paid hardware, separately
        # from route payoff estimation. Payoffs exclude the diagnostic fee.
        probe = deepcopy(template)
        if probe.start_read(zone, READ_DELAY):
            probe.advance_to(probe.tick + READ_DELAY)
            observations.append((cause, probe.receive_read(zone)))
        hops = len(template.zones[zone].detour) - 1
        for delay, route in product(ACTUATOR_DELAYS, ROUTES):
            body = deepcopy(template)
            before, paths = dict(body.debits), dict(body.route_delivery)
            delivered = []
            while body.tick < start + WINDOW:
                if body.tick == start + 1 + delay:
                    body.commit(zone, route)
                body.step()
                delivered.append(body.last_service[zone])
            result = phase_result(body, zone, start, before, paths, delivered, route)
            outcomes[hops, delay, cause, route].append(result["utility"])


def fit(development: int) -> Calibrated:
    observations, outcomes = [], defaultdict(list)
    for seed in range(development):
        score_development(seed, observations, outcomes)
    probabilities = {}
    for cause in CAUSES:
        flags = [low for label, low in observations if label == cause and low is not None]
        probabilities[cause] = (0.5 + sum(flags)) / (1 + len(flags))
    return Calibrated({k: mean(v) for k, v in outcomes.items()}, probabilities)


def evaluate_phase(body: Body, model: Calibrated, zone: int, cause: str,
                   policy: str, actuator_delay: int, route_override: str | None = None) -> dict:
    start = body.tick
    before, paths = dict(body.debits), dict(body.route_delivery)
    body.move_lesion(zone, cause, actuator_delay)
    body.step()
    initial = body.visible(zone)
    hops = len(body.zones[zone].detour) - 1
    read_delay = LATE_DELAY if policy == "late" else READ_DELAY
    buying = policy in ("active", "masked", "late", "frozen", "fresh") and model.wants_read(
        hops, actuator_delay, warm_bridge=zone in body.bridges
    )
    paid = buying and body.start_read(zone, read_delay)
    # The late control commits on the same clock as the timely probe arm.
    # Its reading can still physically arrive, after the route was locked.
    due = max(body.commands_ready, body.tick + (READ_DELAY if paid else 0))
    delivered = [body.last_service[zone]]
    while body.tick < due:
        body.step()
        delivered.append(body.last_service[zone])
    timely = body.receive_read(zone)
    posterior = 0.5
    if policy == "informed":
        posterior = float(cause == "shortage")
    elif timely is not None and policy != "masked":
        posterior = model.posterior(timely)
    delay = body.tick - start - 1
    selected = (route_override or model.choose(hops, delay, posterior,
                                              warm_bridge=zone in body.bridges)[0]) if policy != "idle" else None
    committed = selected is not None and body.commit(zone, selected)
    decision_tick = body.tick
    late = None
    while body.tick < start + WINDOW:
        body.step()
        delivered.append(body.last_service[zone])
        result = body.receive_read(zone)
        if result is not None:
            late = body.tick
    return phase_result(
        body, zone, start, before, paths, delivered, selected,
        cause=cause, hops=hops, pre_read=vars(initial), decision_tick=decision_tick,
        costed_read=bool(paid), timely_read=timely is not None, late_tick=late, posterior=posterior,
        committed=committed, installed_bridges=sorted(body.bridges), remaining_substrate=body.substrate,
        network_size=body.network.size,
    )


def run_trial(seed: int, first: str, second: str, policy: str, model: Calibrated, actuator_delay: int) -> dict:
    body = make_body(seed, held=True)
    initial_zone = (seed // len(HELD_LAYOUTS)) % 2
    body.advance_to(CUT_TICKS[0])
    phase_one = evaluate_phase(body, model, initial_zone, first, policy, actuator_delay)
    if policy == "fresh":
        # Match clock and geometry while withholding the first lesion.
        body = make_body(seed, held=True)
    body.advance_to(CUT_TICKS[1])
    prior_route = phase_one["route"] if policy == "frozen" else None
    phase_two = evaluate_phase(body, model, 1 - initial_zone, second, policy, actuator_delay, prior_route)
    return {"seed": seed, "policy": policy, "phases": (phase_one, phase_two)}


def summarize(rows: list[dict]) -> dict:
    results = {}
    reference = {
        (row["seed"], *(phase["cause"] for phase in row["phases"])):
        tuple(phase["route"] for phase in row["phases"])
        for row in rows if row["policy"] == "informed"
    }
    for policy in POLICIES:
        cases = [row for row in rows if row["policy"] == policy]
        epochs = [p for row in cases for p in row["phases"]]
        switched = [row for row in cases if row["phases"][0]["cause"] != row["phases"][1]["cause"]]
        unchanged = [row for row in cases if row["phases"][0]["cause"] == row["phases"][1]["cause"]]
        choices = Counter((p["cause"], p["route"]) for p in epochs)
        correct_switch_sequences = 0
        for row in switched:
            key = row["seed"], *(phase["cause"] for phase in row["phases"])
            routes = tuple(phase["route"] for phase in row["phases"])
            correct_switch_sequences += routes == reference[key]
        results[policy] = {
            "matched_informed_sequence_after_changed_cause": correct_switch_sequences,
            "episodes": len(cases), "mean_utility": mean(p["utility"] for p in epochs),
            "second_utility": mean(row["phases"][1]["utility"] for row in cases),
            "switched_cause_second_utility": mean(row["phases"][1]["utility"] for row in switched),
            "route_changes_after_changed_cause": sum(row["phases"][0]["route"] != row["phases"][1]["route"]
                                                     for row in switched),
            "changed_cause_episodes": len(switched),
            "route_changes_after_unchanged_cause": sum(row["phases"][0]["route"] != row["phases"][1]["route"]
                                                       for row in unchanged),
            "unchanged_cause_episodes": len(unchanged),
            "recovered": sum(p["recovery_tick"] is not None for p in epochs),
            "max_service_shortfall_ticks": max(p["longest_service_shortfall"] for p in epochs),
            "recovery_opportunities": len(epochs),
            "choices": {f"{cause}_{route}": count for (cause, route), count in choices.items()},
            "timely_reads": sum(p["timely_read"] for p in epochs),
            "late_reads": sum(p["late_tick"] is not None for p in epochs),
            "mean_service": mean(p["service"] for p in epochs),
            "max_energy_error": max(p["energy_error"] for p in epochs),
        }
    return results


def paired_difference(rows: list[dict], policy: str, baseline: str, second_only: bool = False) -> dict:
    values = defaultdict(list)
    for row in rows:
        if row["policy"] in (policy, baseline):
            phases = row["phases"]
            if second_only and phases[0]["cause"] == phases[1]["cause"]:
                continue
            values[row["seed"], row["policy"]].extend(p["utility"] for p in phases[1 if second_only else 0:])
    seeds = sorted({seed for seed, _ in values})
    gains = [mean(values[seed, policy]) - mean(values[seed, baseline]) for seed in seeds]
    return {"difference": mean(gains), "seed_interval": cluster_interval(gains)}


def pre_probe_alias(controls: list[dict]) -> bool:
    matched = {}
    for row in controls:
        if row["policy"] == "fixed":
            first, second = row["phases"]
            matched[row["seed"], None, first["cause"]] = first["pre_read"]
            matched[row["seed"], first["cause"], second["cause"]] = second["pre_read"]
    return all(
        isclose(value, matched[seed, history, "brownout"][key], rel_tol=0.0, abs_tol=1e-12)
        for (seed, history, cause), visible in matched.items() if cause == "shortage"
        for key, value in visible.items()
    )


def qualify_routes(worlds: list[tuple], model: Calibrated, actuator_delay: int) -> dict:
    """Try both repairs from the same body immediately before each lesion."""
    results = defaultdict(list)
    prefixes = {}

    def compare_repairs(body: Body, phase: int, zone: int, cause: str) -> None:
        for route in ROUTES:
            result = evaluate_phase(deepcopy(body), model, zone, cause, "fixed",
                                    actuator_delay, route_override=route)
            results[f"phase_{phase}_{cause}_{route}"].append(result)

    for seed, first, second in worlds:
        initial_zone = (seed // len(HELD_LAYOUTS)) % 2
        key = seed, first
        if key not in prefixes:
            body = make_body(seed, held=True)
            body.advance_to(CUT_TICKS[0])
            compare_repairs(body, 1, initial_zone, first)
            evaluate_phase(body, model, initial_zone, first, "fixed", actuator_delay)
            body.advance_to(CUT_TICKS[1])
            prefixes[key] = body
        compare_repairs(prefixes[key], 2, 1 - initial_zone, second)

    groups = {}
    for group, trials in results.items():
        tails = [row["tail_service_fraction"] for row in trials]
        groups[group] = {
            "tested": len(trials),
            "carried_fuel": sum(row["delivered_by_route"][row["route"]] > 1e-9 for row in trials),
            "met_service_floor": sum(tail >= VIABLE_TAIL_FLOOR for tail in tails),
            "minimum_tail_service_fraction": min(tails),
            "mean_utility": mean(row["utility"] for row in trials),
        }
    passed = all(group["tested"] == group["carried_fuel"] == group["met_service_floor"]
                 for group in groups.values())
    return {"tail_service_floor": VIABLE_TAIL_FLOOR, "passed": passed, "groups": groups}


def run_timing(worlds: list[tuple], model: Calibrated, actuator_delay: int) -> dict:
    # Qualify the task before running any held-out diagnostic policy.
    controls = [run_trial(*world, policy, model, actuator_delay)
                for world, policy in product(worlds, ("fixed", "informed"))]
    oracle = paired_difference(controls, "informed", "fixed")
    alias = pre_probe_alias(controls)
    viability = qualify_routes(worlds, model, actuator_delay)
    passed = alias and viability["passed"] and oracle["difference"] >= ORACLE_MARGIN
    checks = {"oracle_gate": oracle, "pre_probe_alias": alias, "viability": viability, "passed": passed}
    if not passed:
        return {**checks, "trials": controls}
    arms = [p for p in POLICIES if p not in ("fixed", "informed")]
    rows = controls + [run_trial(*world, policy, model, actuator_delay)
                       for world, policy in product(worlds, arms)]
    comparisons = {f"{a}_vs_{b}": paired_difference(rows, a, b)
                   for a, b in (("active", "fixed"), ("active", "masked"), ("active", "late"))}
    comparisons.update({f"{a}_vs_{b}_after_switch": paired_difference(rows, a, b, second_only=True)
                        for a, b in (("active", "frozen"), ("active", "fresh"))})
    return {**checks, "summary": summarize(rows), "comparisons": comparisons, "trials": rows}


def run_study(development: int, seeds: int, start: int) -> dict:
    if development < len(SEED_LAYOUTS) or seeds < 1 or start < development:
        raise ValueError("all development layouts and a disjoint holdout are required")
    model = fit(development)
    worlds = list(product(range(start, start + seeds), CAUSES, CAUSES))
    return {"oracle_margin": ORACLE_MARGIN, "development_seeds": development,
            "held_out_seeds": seeds, "start_seed": start, "calibration": model.probability_low,
            "timing": {name: run_timing(worlds, model, delay) for name, delay in (
                ("immediate", 0), ("one_tick_actuator_startup", 1)
            )}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=int, default=24)
    parser.add_argument("--seeds", type=int, default=48)
    parser.add_argument("--start", type=int, default=600)
    args = parser.parse_args()
    print(json.dumps(run_study(args.development, args.seeds, args.start), separators=(",", ":")))


if __name__ == "__main__":
    main()
