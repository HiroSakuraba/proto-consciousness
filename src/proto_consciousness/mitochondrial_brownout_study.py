"""Paired brownouts with paid diagnosis, intracellular fusion, and capacity goals."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import product
import json
from random import Random
from statistics import mean, median

from .reserve_goal_study import ReserveTissue
from .split_evidence_study import cluster_interval

ESSENTIAL = 1.0
OPTIONAL = 0.22
NORMAL_FUEL = 1.22
GOAL_INLET = 1.00
OUTPUT_RATE = 1.20
WORK_TO_CORE = 0.55
BASE_CAPACITY = OUTPUT_RATE * (0.70 + WORK_TO_CORE * 0.30)
OPTIONAL_VALUE = 0.25
ENERGY_PRICE = 0.40
DONOR_PRICE = 0.25
PULSE_FUEL = 0.24
RELAY_COST = 0.015
REDIRECT_COST = 0.09
REPAIR_COST = 0.12
FUSION_COST = 0.10
FUSION_PAYBACK = 2
ROUTE_FLOW = 0.48
REPAIR_MASS = 0.43
ROUTE_TICKS = 8
REPAIR_TICKS = 7
OBSERVATION_TICK = 7
DURATION = 9
WINDOW = 19
GATE = 0.25
CONE_MARGIN = 0.10
DISTANCES = (1, 2, 4)
LEADS = (2, 4, 7)
CAUSES = ("substrate", "damage")
ACTIONS = ("wait", "redirect", "repair")
RELATED = {"substrate": "redirect", "damage": "repair"}
ARMS = ("learned", "reactive", "no_probe", "forecast_erased", "forecast_frozen", "one_pool",
        "no_fusion", "wait", "fixed_redirect", "fixed_repair", "oracle")
EPS = 1e-10


@dataclass(frozen=True)
class Pool:
    mass: float
    working: float
    core_share: float


@dataclass
class Cell:
    pools: list[Pool]

    @classmethod
    def make(cls, pool_count: int) -> Cell:
        layouts = {1: ((1.0, 0.70),), 2: ((0.70, 1.0), (0.30, 0.0)),
                   3: ((0.48, 1.0), (0.22, 1.0), (0.30, 0.0)),
                   4: ((0.48, 1.0), (0.22, 1.0), (0.16, 0.0), (0.14, 0.0))}
        if pool_count not in layouts:
            raise ValueError("Use one to four pools per cell")
        return cls([Pool(mass, mass, share) for mass, share in layouts[pool_count]])

    @property
    def mass(self) -> float:
        return sum(p.mass for p in self.pools)

    @property
    def working(self) -> float:
        return sum(p.working for p in self.pools)

    @property
    def capacity(self) -> float:
        return OUTPUT_RATE * sum(
            p.working * (p.core_share + (1 - p.core_share) * WORK_TO_CORE) for p in self.pools
        )

    def output(self, fuel: float) -> tuple[float, float]:
        essential = min(ESSENTIAL, self.capacity, fuel)
        work_capacity = OUTPUT_RATE * sum(p.working * (1 - 0.8 * p.core_share) for p in self.pools)
        optional = min(OPTIONAL, work_capacity, fuel - essential,
                       max(0.0, OUTPUT_RATE * self.working - essential))
        return essential, optional

    def damage_to(self, service: float) -> float:
        before = self.working
        scale = min(1.0, service / self.capacity) if self.capacity else 1.0
        self.pools = [Pool(p.mass, p.working * scale, p.core_share) for p in self.pools]
        return before - self.working

    def replace(self, amount: float) -> float:
        defective = self.mass - self.working
        if defective <= EPS:
            return 0.0
        used = min(amount, defective)
        self.pools = [Pool(p.mass, p.working + used * (p.mass - p.working) / defective, p.core_share)
                      for p in self.pools]
        return used

    def output_gain(self, candidate: Cell, fuel: float) -> float:
        before_essential, before_optional = self.output(fuel)
        essential, optional = candidate.output(fuel)
        return (essential - before_essential) + OPTIONAL_VALUE * (optional - before_optional)

    def best_fusion(self, fuel: float) -> tuple[list[Pool], float] | None:
        """Join one pair at an occupied site. The union preserves both mass ledgers."""
        best_gain = 0.0
        best = None
        for i, donor in enumerate(self.pools):
            for j, receiver in enumerate(self.pools):
                if i == j:
                    continue
                joined = Pool(donor.mass + receiver.mass, donor.working + receiver.working,
                              receiver.core_share)
                pools = [p for k, p in enumerate(self.pools) if k not in (i, j)] + [joined]
                gain = self.output_gain(Cell(pools), fuel)
                if gain > best_gain + EPS:
                    best, best_gain = pools, gain
        return (best, best_gain) if best is not None else None


@dataclass
class Body:
    cells: list[Cell]
    fuel: float = 14.0
    donor: float = 3.0
    discarded: float = 0.0
    damage: float = 0.0
    input: float = 0.0
    essential: float = 0.0
    optional: float = 0.0
    unused: float = 0.0
    spent: dict[str, float] = field(default_factory=dict)
    _start: tuple[float, float, float] = field(init=False)

    def __post_init__(self) -> None:
        self._start = self.fuel, self.total_mass, self.total_working

    @property
    def total_mass(self) -> float:
        return self.donor + self.discarded + sum(cell.mass for cell in self.cells)

    @property
    def total_working(self) -> float:
        return self.donor + sum(cell.working for cell in self.cells)

    def spend(self, name: str, amount: float) -> bool:
        if self.fuel < amount:
            return False
        self.fuel -= amount
        self.spent[name] = self.spent.get(name, 0.0) + amount
        return True

    def damage_cell(self, target: int, service: float) -> None:
        self.damage += self.cells[target].damage_to(service)

    def replace(self, target: int, amount: float) -> float:
        used = self.cells[target].replace(min(amount, self.donor))
        self.donor -= used
        self.discarded += used
        return used

    def fuse(self, target: int, available_fuel: float) -> bool:
        cell = self.cells[target]
        candidate = cell.best_fusion(available_fuel)
        if candidate is None or FUSION_PAYBACK * candidate[1] <= ENERGY_PRICE * FUSION_COST:
            return False
        if not self.spend("fusion", FUSION_COST):
            return False
        cell.pools = candidate[0]
        return True

    def concentrate_single_pool(self, target: int, available_fuel: float) -> bool:
        cell = self.cells[target]
        pool, = cell.pools
        candidate = Cell([Pool(pool.mass, pool.working, 1.0)])
        gain = cell.output_gain(candidate, available_fuel)
        if FUSION_PAYBACK * gain <= ENERGY_PRICE * FUSION_COST:
            return False
        if not self.spend("reallocation", FUSION_COST):
            return False
        cell.pools = candidate.pools
        return True

    def serve(self, target: int, ambient: float, routed: float = 0.0) -> float:
        essential, optional = self.cells[target].output(ambient + routed)
        self.input += ambient
        self.essential += essential
        self.optional += optional
        self.unused += ambient + routed - essential - optional
        return essential

    def errors(self) -> dict[str, float]:
        initial_fuel, mass, working = self._start
        return {
            "fuel": abs(initial_fuel + self.input - self.fuel - self.essential - self.optional
                        - self.unused - sum(self.spent.values())),
            "mass": abs(mass - self.total_mass),
            "working": abs(working - self.total_working - self.damage),
        }


@dataclass(frozen=True)
class Disturbance:
    cause: str
    target: int
    distance: int
    lead: int
    low_service: float
    witness: float
    pulse_noise: float


def disturbance(seed: int, cause: str, target: int, distance: int, lead: int) -> Disturbance:
    rng = Random(seed)
    low_service = rng.uniform(0.51, 0.68)
    # The witness measures a noisy upstream inlet, including coincidental fluctuations.
    witness = rng.gauss(0.43 if cause == "substrate" else 0.78, 0.22)
    return Disturbance(cause, target, distance, lead, low_service, witness, rng.gauss(0.0, 0.065))


def cue(value: float) -> str:
    return "low_inlet" if value < 0.63 else "ordinary_inlet"


def pulse_bin(response: float) -> str:
    return "pulse_gain" if response >= 0.12 else "pulse_flat"


@dataclass
class Forecast:
    """Action outcomes recorded by the tissue, without disturbance labels."""

    outcomes: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    probe_samples: dict[str, list[bool]] = field(default_factory=dict)

    def update(self, context: str, action: str, score: float) -> None:
        values = self.outcomes.setdefault(context, {}).setdefault(action, [])
        values.append(score)

    def value(self, context: str, action: str) -> float:
        values = self.outcomes.get(context, {}).get(action)
        if values:
            return mean(values)
        return 0.0

    def best(self, context: str) -> str:
        return max(ACTIONS, key=lambda action: self.value(context, action))

    def probe_value(self, context: str) -> float:
        samples = self.probe_samples.get(context, self.probe_samples.get("local", []))
        if not samples:
            return 0.0
        responsive = mean(samples)
        pulse_ev = (responsive * self.value("pulse_gain", self.best("pulse_gain"))
                    + (1 - responsive) * self.value("pulse_flat", self.best("pulse_flat")))
        direct = self.value(context, self.best(context))
        return pulse_ev - direct - ENERGY_PRICE * PULSE_FUEL - 0.04


@dataclass
class Controller:
    arm: str
    forecast: Forecast | None = None

    def choose(self, context: str, *, alarm: bool) -> str | None:
        if self.arm in ("wait", "fixed_redirect", "fixed_repair"):
            return self.arm.removeprefix("fixed_") if alarm else None
        if self.arm == "reactive" or self.forecast is None:
            if context == "pulse_gain":
                return "redirect"
            if context == "pulse_flat":
                return "repair"
            return "probe" if alarm else None
        if alarm and context in ("local", "low_inlet", "ordinary_inlet"):
            if self.arm != "no_probe" and self.forecast.probe_value(context) > 0:
                return "probe"
        if not alarm:
            early = f"early_{context}"
            best = self.forecast.best(early)
            if self.forecast.value(early, best) - self.forecast.value(early, "wait") < GATE:
                return None
            return best
        return self.forecast.best(context)


def episode(body: Body, scene: Disturbance, controller: Controller, *, record: bool = False,
            forced: str | None = None, force_probe: bool = False, early: bool = False,
            relay: bool = True) -> dict:
    """Advance one body window. Only the arena and the oracle see the cause."""
    target = scene.target
    cell = body.cells[target]
    stocks_before = body.fuel, body.donor, body.essential, body.optional, body.discarded
    pools_before = len(cell.pools)
    service = []
    trace = []
    action = None
    context = "local"
    response = None
    response_context = None
    action_context = None
    order_tick = ready = None
    fused = False
    reallocated = False
    route_delivered = 0.0
    receipt = None
    launch = OBSERVATION_TICK - scene.lead

    for tick in range(WINDOW):
        if tick == launch and relay and body.spend("relay", RELAY_COST * scene.distance):
            receipt = launch + scene.distance
        ambient = NORMAL_FUEL
        if scene.cause == "substrate" and OBSERVATION_TICK <= tick < OBSERVATION_TICK + DURATION:
            ambient = scene.low_service
        if scene.cause == "damage" and tick == OBSERVATION_TICK:
            body.damage_cell(target, scene.low_service)

        if tick == receipt and response is None:
            context = cue(scene.witness)
        raw_service = cell.output(ambient)[0]
        alarm = raw_service < ESSENTIAL - EPS
        if action is None and (tick == receipt or alarm or response is not None):
            if controller.arm == "oracle":
                decision = RELATED.get(scene.cause, "wait") if alarm else None
            elif forced is not None:
                if early:
                    decision = forced if tick == receipt and not alarm else None
                elif alarm or response is not None:
                    decision = "probe" if force_probe and response is None else forced
                else:
                    decision = None
            else:
                decision = controller.choose(context, alarm=alarm)
            if decision == "probe":
                if response is None and body.spend("probe", PULSE_FUEL):
                    response = cell.output(ambient + PULSE_FUEL)[0] - raw_service + scene.pulse_noise
                    response_context = context
                    context = pulse_bin(response)
                else:
                    decision = "wait"
            if decision in ACTIONS:
                price = {"wait": 0.0, "redirect": REDIRECT_COST, "repair": REPAIR_COST}[decision]
                if body.spend(decision, price):
                    action, order_tick = decision, tick
                    action_context = f"early_{context}" if not alarm and response is None else context
                    ready = tick + (2 if decision == "redirect" else 3)
                else:
                    action = "wait"

        routed = 0.0
        if action == "redirect" and ready <= tick < ready + ROUTE_TICKS:
            # A running bypass uses a small flow even when the need was misjudged.
            dose = min(body.fuel, ROUTE_FLOW, max(0.08, NORMAL_FUEL - ambient))
            body.fuel -= dose
            routed = dose
            route_delivered += dose
        if action == "repair" and order_tick < tick < ready + REPAIR_TICKS:
            if tick >= ready and cell.capacity < ESSENTIAL:
                remaining = REPAIR_MASS - (body.discarded - stocks_before[4])
                body.replace(target, max(0.0, remaining))
            # Fusion can supply local work while donor material is in transit.
            # Once the donor arrives we only consider fusion for a remaining gap.
            if cell.capacity < min(ESSENTIAL, ambient):
                if controller.arm == "one_pool" and not reallocated:
                    reallocated = body.concentrate_single_pool(target, ambient)
                elif controller.arm not in ("no_fusion", "one_pool") and not fused:
                    fused = body.fuse(target, ambient)
        service.append(body.serve(target, ambient, routed))
        if record:
            trace.append({"tick": tick, "inlet": ambient, "relayed": tick == receipt,
                          "context": context, "action": action, "service": service[-1],
                          "capacity": cell.capacity, "pools": len(cell.pools), "fuel": body.fuel})

    fuel_draw = stocks_before[0] - body.fuel
    donor_draw = stocks_before[1] - body.donor
    essential = body.essential - stocks_before[2]
    optional = body.optional - stocks_before[3]
    during = service[OBSERVATION_TICK: OBSERVATION_TICK + DURATION]
    recovery = next((i for i, _ in enumerate(during)
                     if len(during[i:i + 2]) == 2 and min(during[i:i + 2]) >= 0.98), None)
    return {
        "action": action or "wait", "action_tick": order_tick, "receipt": receipt,
        "context": action_context or context, "pulse_context": response_context, "pulse_response": response,
        "essential": essential, "optional": optional, "score": essential + OPTIONAL_VALUE * optional
        - ENERGY_PRICE * fuel_draw - DONOR_PRICE * donor_draw, "fuel_draw": fuel_draw,
        "donor_draw": donor_draw, "routed_fuel": route_delivered, "fused": fused,
        "reallocated": reallocated, "pools_before": pools_before,
        "pools_after": len(cell.pools), "initial_shortfall": 1 - scene.low_service,
        "protected_ticks": sum(value >= 0.98 for value in during), "recovery": recovery,
        "final_capacity": cell.capacity, "trace": trace,
    }


def acquire_forecast(start: int, samples: int, pool_count: int) -> Forecast:
    """Record development encounters with balanced exploration and independent noise."""
    forecast = Forecast()
    arm = "one_pool" if pool_count == 1 else "learned"
    for index, cause in product(range(samples), CAUSES):
        seed = start + 3 * index + CAUSES.index(cause)
        scene = disturbance(seed, cause, 0, 1, LEADS[index % len(LEADS)])
        mode = Controller(arm)
        for action in ACTIONS:
            for relay in (False, True):
                body = Body([Cell.make(pool_count)])
                direct = episode(body, scene, mode, forced=action, relay=relay)
                forecast.update(direct["context"], action, direct["score"])
            body = Body([Cell.make(pool_count)])
            tested = episode(body, scene, mode, forced=action, force_probe=True)
            forecast.update(tested["context"], action, tested["score"] + ENERGY_PRICE * PULSE_FUEL)
            if action == "wait":
                responsive = tested["context"] == "pulse_gain"
                forecast.probe_samples.setdefault("local", []).append(responsive)
                if tested["pulse_context"] != "local":
                    forecast.probe_samples.setdefault(tested["pulse_context"], []).append(responsive)

    # Use genuine background reports in the early-action calibration.
    # Wait means withhold preparation here and run the same local fallback at onset.
    expansion = deepcopy(forecast)
    for index, cause in product(range(samples), (*CAUSES, "sham")):
        seed = start + 40_000 + 3 * index + (*CAUSES, "sham").index(cause)
        distance = DISTANCES[index % len(DISTANCES)]
        lead = LEADS[index // len(DISTANCES) % len(LEADS)]
        if lead <= distance:
            continue
        scene = disturbance(seed, cause, 0, distance, lead)
        mode = Controller(arm, expansion)
        context = f"early_{cue(scene.witness)}"
        for action in ACTIONS:
            body = Body([Cell.make(pool_count)])
            if action == "wait":
                result = episode(body, scene, mode)
            else:
                result = episode(body, scene, mode, forced=action, early=True)
            forecast.update(context, action, result["score"])
    return forecast


def sequence(arm: str, forecast: Forecast | None, first: Disturbance, second: Disturbance,
             pool_count: int, *, record: bool) -> dict:
    body = Body([Cell.make(1 if arm == "one_pool" else pool_count)
                 for _ in range(max(first.target, second.target) + 1)])
    controller = Controller(arm, deepcopy(forecast))
    one = episode(body, first, controller, record=record)
    midpoint = {"fuel": body.fuel, "donor": body.donor, "capacity": [c.capacity for c in body.cells],
                "mass": body.total_mass, "working": body.total_working}
    # The forecast intervention changes no resource or geometric state.
    if arm == "forecast_erased":
        controller.forecast = None
    elif arm != "forecast_frozen" and controller.forecast is not None:
        used_probe = one["pulse_response"] is not None
        outcome = one["score"] + ENERGY_PRICE * PULSE_FUEL * used_probe
        controller.forecast.update(one["context"], one["action"], outcome)
        if used_probe:
            controller.forecast.probe_samples.setdefault(one["pulse_context"], []).append(
                one["context"] == "pulse_gain"
            )
    two = episode(body, second, controller, record=record)
    return {"first": one, "second": two, "midpoint": midpoint, "ledger": body.errors(),
            "switched": one["action"] != two["action"],
            "both_correct": (one["action"] == RELATED[first.cause]
                             and two["action"] == RELATED[second.cause])}


def summary(data: dict[int, list[float]]) -> dict:
    by_seed = [mean(group) for group in data.values()]
    return {"mean": mean(by_seed), "interval_95": cluster_interval(by_seed)}


def compare(rows: list[dict], treatment: str, control: str, key: str) -> dict:
    by_seed: dict[int, list[float]] = {}
    for row in rows:
        arms = row["arms"]
        delta = arms[treatment]["second"][key] - arms[control]["second"][key]
        by_seed.setdefault(row["seed"], []).append(delta)
    return summary(by_seed)


def feasibility(rows: list[dict]) -> dict:
    strongest = max(("fixed_redirect", "fixed_repair", "wait"),
                    key=lambda arm: mean(r["arms"][arm]["second"]["score"] for r in rows))
    oracle = compare(rows, "oracle", strongest, "score")
    ranked = {}
    for cause, action in RELATED.items():
        cases = [r for r in rows if r["causes"][1] == cause]
        other = "repair" if action == "redirect" else "redirect"
        ranked[cause] = compare(cases, f"fixed_{action}", f"fixed_{other}", "score")
    passes = (oracle["mean"] > GATE and all(delta["mean"] > GATE for delta in ranked.values()))
    return {"passed": passes, "margin": GATE, "best_fixed": strongest,
            "oracle_gain": oracle, "repair_rank_gains": ranked}


def learn_capacity_goal(seed: int, interrupted: bool, pool_count: int) -> tuple[tuple[float, float, float], dict]:
    body = Body([Cell.make(pool_count)], fuel=8.0, donor=8.0)
    carrier = ReserveTissue(0.0)
    rng = Random(seed)
    for _ in range(10):
        # Read a substrate-replete bench pulse before and after each recovery.
        challenge = rng.uniform(0.51, 0.68) if interrupted else rng.uniform(0.83, 0.91)
        body.damage_cell(0, challenge)
        body.spend("assay", 0.12)
        impaired = body.cells[0].output(NORMAL_FUEL)[0]
        body.spend("training_repair", REPAIR_COST)
        body.replace(0, 1.0)
        recovered = body.cells[0].output(NORMAL_FUEL)[0]
        powered = body.spend("carrier", carrier.renewal_cost(recovered - impaired))
        carrier.update_traces(powered, recovered - impaired)
    return carrier.traces, body.errors()


def defend_capacity(pool_count: int, traces: tuple[float, float, float]) -> dict:
    body = Body([Cell.make(pool_count)])
    carrier = ReserveTissue(0.0, traces)
    cell = body.cells[0]
    body.damage_cell(0, 0.69)
    target = min(BASE_CAPACITY, 0.76 + 0.55 * median(carrier.traces))
    displaced = 0.0
    for _ in range(14):
        repair_mass = min(0.06, max(0.0, target - cell.capacity) * cell.working / cell.capacity)
        renewal = carrier.renewal_cost(0.0)
        expense = renewal + (0.022 + 0.22 * repair_mass if repair_mass > EPS else 0.0)
        # Use same-tick input, displacing fuel that could have supported optional work.
        body.input += expense
        body.fuel += expense
        carrier.update_traces(body.spend("maintenance", expense), 0.0)
        body.replace(0, repair_mass)
        net_inlet = GOAL_INLET - expense
        displaced += cell.output(GOAL_INLET)[1] - cell.output(net_inlet)[1]
        body.serve(0, net_inlet)
    return {"target": target, "capacity": cell.capacity, "optional": body.optional,
            "optional_displaced": displaced,
            "spent": body.spent["maintenance"], "donor_draw": body.discarded,
            "ledger": body.errors()}


def goal_trials(seeds: range, pool_count: int) -> dict:
    trials = []
    for seed in seeds:
        steady, steady_ledger = learn_capacity_goal(seed, False, pool_count)
        injured, injured_ledger = learn_capacity_goal(seed, True, pool_count)
        trials.append({"seed": seed, "learning_ledgers": [steady_ledger, injured_ledger],
                       "steady_retained": defend_capacity(pool_count, steady),
                       "injured_retained": defend_capacity(pool_count, injured),
                       "steady_with_injured_trace": defend_capacity(pool_count, injured),
                       "injured_with_steady_trace": defend_capacity(pool_count, steady),
                       "injured_erased": defend_capacity(pool_count, (0.0, 0.0, 0.0))})
    outcomes = {}
    for b in ("steady_retained", "steady_with_injured_trace", "injured_with_steady_trace", "injured_erased"):
        outcomes[f"injured_minus_{b}"] = {
            metric: summary({r["seed"]: [r["injured_retained"][metric] - r[b][metric]] for r in trials})
            for metric in ("capacity", "spent", "donor_draw", "optional", "optional_displaced")
        }
    return {"outcomes": outcomes, "trials": trials}


def study(seeds: int = 16, start: int = 30_000, development: int = 36, pool_count: int = 3) -> dict:
    if seeds < 1 or development < 12 or start < 0 or pool_count not in (2, 3, 4):
        raise ValueError("Use at least one held-out seed, twelve development seeds, and two to four pools")
    held_out = range(start, start + seeds)
    controls = ("wait", "fixed_redirect", "fixed_repair", "oracle")
    trials = []
    scenes = []
    for seed, distance, lead, causes in product(held_out, DISTANCES, LEADS, (CAUSES, CAUSES[::-1])):
        first = disturbance(seed * 11 + 1, causes[0], distance, distance, lead)
        second = disturbance(seed * 11 + 2, causes[1], distance + 2, distance, lead)
        record = seed == start and (distance, lead) == (2, 4)
        arms = {arm: sequence(arm, None, first, second, pool_count, record=record) for arm in controls}
        scenes.append((first, second, record))
        trials.append({"seed": seed, "distance": distance, "lead": lead, "causes": causes,
                       "targets": (first.target, second.target), "arms": arms})
    gate = feasibility(trials)
    if not gate["passed"]:
        return {"study": "mitochondrial_brownout", "gate": gate, "trials": trials}

    # Negative development seeds and positive evaluation seeds never overlap.
    development_start = -1_000_000 - 3 * development
    models = {arm: acquire_forecast(development_start, development, pools)
              for arm, pools in (("learned", pool_count), ("one_pool", 1))}
    for row, (first, second, record) in zip(trials, scenes, strict=True):
        for arm in ARMS:
            if arm not in controls:
                forecast = None if arm == "reactive" else models.get(arm, models["learned"])
                row["arms"][arm] = sequence(arm, forecast, first, second, pool_count, record=record)
    contrasts = {arm: {metric: compare(trials, "learned", arm, metric)
                       for metric in ("score", "essential", "protected_ticks")}
                 for arm in ARMS if arm not in ("learned", "oracle")}
    bins = []
    for distance, lead in product(DISTANCES, LEADS):
        subset = [row for row in trials if (row["distance"], row["lead"]) == (distance, lead)]
        protection = compare(subset, "learned", "forecast_erased", "protected_ticks")
        net = compare(subset, "learned", "forecast_erased", "score")
        bins.append({"distance": distance, "lead": lead, "protected_ticks_gain": protection, "net_gain": net,
                     "in_cone": gate["passed"] and protection["mean"] >= CONE_MARGIN
                     and net["interval_95"] is not None and net["interval_95"][0] > 0.0})
    arm_summary = {}
    for arm in ARMS:
        runs = [row["arms"][arm] for row in trials]
        arm_summary[arm] = {
            "second_score": mean(r["second"]["score"] for r in runs),
            "second_essential": mean(r["second"]["essential"] for r in runs),
            "second_recovery_rate": mean(r["second"]["recovery"] is not None for r in runs),
            "second_probe_rate": mean(r["second"]["pulse_response"] is not None for r in runs),
            "second_fusion_rate": mean(r["second"]["fused"] for r in runs),
            "second_reallocation_rate": mean(r["second"]["reallocated"] for r in runs),
            "both_correct": mean(r["both_correct"] for r in runs),
        }

    sham = []
    for seed, distance, lead in product(held_out, DISTANCES, LEADS):
        scene = disturbance(seed * 11 + 3, "sham", 0, distance, lead)
        body = Body([Cell.make(pool_count)])
        outcome = episode(body, scene, Controller("learned", models["learned"]))
        sham.append({"seed": seed, "distance": distance, "lead": lead,
                     "outcome": outcome, "ledger": body.errors()})
    for row in bins:
        matches = [r for r in sham if (r["distance"], r["lead"]) == (row["distance"], row["lead"])]
        row["sham_commit_rate"] = mean(r["outcome"]["action_tick"] is not None for r in matches)

    goals = goal_trials(held_out, pool_count)
    ledgers = [arm["ledger"] for row in trials for arm in row["arms"].values()]
    ledgers.extend(row["ledger"] for row in sham)
    ledgers.extend(ledger for r in goals["trials"] for ledger in r["learning_ledgers"])
    ledgers.extend(v["ledger"] for r in goals["trials"] for v in r.values()
                   if isinstance(v, dict) and "ledger" in v)
    return {"study": "mitochondrial_brownout", "seeds": seeds, "start_seed": start,
            "development": development, "pool_count": pool_count, "gate": gate, "arms": arm_summary,
            "comparisons": contrasts, "light_cone": bins, "goals": goals, "sham": sham,
            "max_ledger_error": {key: max(ledger[key] for ledger in ledgers) for key in ledgers[0]},
            "forecast": {arm: {"values": {context: {action: model.value(context, action) for action in ACTIONS}
                                          for context in model.outcomes},
                               "probe_value": {context: model.probe_value(context) for context in model.probe_samples}}
                         for arm, model in models.items()},
            "trials": trials}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--start", type=int, default=30_000)
    parser.add_argument("--development", type=int, default=36)
    parser.add_argument("--pools", type=int, choices=(2, 3, 4), default=3)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args()
    result = study(args.seeds, args.start, args.development, args.pools)
    if args.format == "json":
        print(json.dumps(result, allow_nan=False))
        return
    print(f"Oracle feasibility gate: {result['gate']['passed']}")
    if not result["gate"]["passed"]:
        print(f"Oracle and fixed-action contrasts: {result['gate']}")
        return
    for arm, row in result["arms"].items():
        print(f"{arm:17s} second score={row['second_score']:7.3f}  "
              f"both correct={row['both_correct']:5.1%}  fusion={row['second_fusion_rate']:5.1%}")
    print(f"Light-cone bins passed: {sum(row['in_cone'] for row in result['light_cone'])}")
    print(f"Ledger errors: {result['max_ledger_error']}")


if __name__ == "__main__":
    main()
