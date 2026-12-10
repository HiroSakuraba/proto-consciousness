"""Paired brownouts on bioenergetic cells: diagnosis, network dynamics and capacity memory.

The physiology is bioenergetics.MitoCell (membrane potential, NADH redox,
fission, selective fusion, mitophagy, biogenesis, permeability transition).
One tick is one hour. The experimental skeleton is the earlier study's: two
brownouts per body, counterbalanced causes, an upstream witness relayed over
one to four hops, a paid load-test pulse, a learned action forecast and an
oracle feasibility gate.

What changed with the physiology:

* Both causes are matched on a fresh reference cell, so essential service
  falls to the same drawn severity; the same physical insult is then applied
  in every arm. A substrate brownout lowers glucose delivery; a capacity
  brownout damages the respiratory chain.
* Repair imports healthy mitochondria from a finite donor depot (glial
  transfer). Redirect delivers fuel over a bypass. Fusion and fission are
  constitutive, so their controls are genotypes: Mfn and Drp1 knockouts.
* The cell can read its own NADH redox state for free. Two new arms use it
  in place of the paid pulse.
* The capacity goal is no longer a formula. A slow stress memory in each cell
  lowers the load fraction its PGC-1a drive defends. The transplant test
  crosses body history with memory history, so it can fail.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product
import json
from random import Random
from statistics import mean

from .bioenergetics import PARAMS, WILD_TYPE, Genotype, MitoCell, stress_test
from .split_evidence_study import cluster_interval

# Study units: essential service 1.0 is the cell's essential ATP demand.
ESSENTIAL = 1.0
OPTIONAL = 0.22
NORMAL_FUEL = 1.22
GOAL_INLET = 1.00
OPTIONAL_VALUE = 0.25
ENERGY_PRICE = 0.40
DONOR_PRICE = 0.25
PULSE_FUEL = 0.24
RELAY_COST = 0.015
REDIRECT_COST = 0.09
REPAIR_COST = 0.12
ROUTE_FLOW = 0.48
REPAIR_MASS = 0.43
ROUTE_TICKS = 8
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
ARMS = ("learned", "learned_redox", "reactive", "redox_rule", "no_probe", "forecast_erased",
        "forecast_frozen", "mfn_knockout", "drp1_knockout", "wait", "fixed_redirect", "fixed_repair", "oracle")
GENOTYPES = {"mfn_knockout": Genotype(fusion=False), "drp1_knockout": Genotype(fission=False)}
REDOX_ARMS = ("learned_redox", "redox_rule")
REDOX_NOISE = 0.04
REDOX_MARGIN = 0.12
EPS = 1e-9

# Unit bridge to the bioenergetic model (rates per minute, held for one hour).
DEMAND_ESSENTIAL = PARAMS.basal_demand / (1.0 + OPTIONAL)  # nmol ATP/min/mg
DEMAND_OPTIONAL = OPTIONAL * DEMAND_ESSENTIAL
GLUCOSE_PER_FUEL = PARAMS.glucose_normal / NORMAL_FUEL  # nmol glucose/min/mg per fuel unit
POOLS = 3


def make_cell(arm: str = "learned", pools: int = POOLS) -> MitoCell:
    return MitoCell.make(pools=pools, genotype=GENOTYPES.get(arm, WILD_TYPE))


def essential_service(cell: MitoCell, fuel: float) -> float:
    r = cell.energetics(fuel * GLUCOSE_PER_FUEL, DEMAND_ESSENTIAL, DEMAND_OPTIONAL)
    return r.essential / DEMAND_ESSENTIAL


@lru_cache(maxsize=4096)
def matched_insult(severity: float) -> tuple[float, float]:
    """Glucose (fuel units) and chain hit that each drop a fresh cell's essential service to `severity`."""
    ref = make_cell()
    lo, hi = 0.0, NORMAL_FUEL
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if essential_service(ref, mid) < severity else (lo, mid)
    fuel = hi
    lo, hi = 0.0, 0.999
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        probe = make_cell()
        probe.net.d = 1.0 - (1.0 - probe.net.d) * (1.0 - mid)
        lo, hi = (mid, hi) if essential_service(probe, NORMAL_FUEL) > severity else (lo, mid)
    return fuel, lo


@dataclass
class Body:
    cells: list[MitoCell]
    fuel: float = 14.0
    donor: float = 3.0
    input: float = 0.0
    essential: float = 0.0
    optional: float = 0.0
    burned: float = 0.0
    unused: float = 0.0
    routed: float = 0.0
    spent: dict[str, float] = field(default_factory=dict)
    _start: tuple[float, float] = field(init=False)

    def __post_init__(self) -> None:
        self._start = (self.fuel, self.donor)

    def spend(self, name: str, amount: float) -> bool:
        if self.fuel < amount:
            return False
        self.fuel -= amount
        self.spent[name] = self.spent.get(name, 0.0) + amount
        return True

    def import_mass(self, target: int, amount: float) -> float:
        used = min(amount, self.donor)
        if used > 0:
            self.cells[target].import_mitochondria(used)
            self.donor -= used
        return used

    def serve(self, target: int, ambient: float, routed: float = 0.0, essential=DEMAND_ESSENTIAL,
              optional=DEMAND_OPTIONAL):
        r = self.cells[target].step((ambient + routed) * GLUCOSE_PER_FUEL, essential, optional)
        self.input += ambient
        self.essential += r.essential / DEMAND_ESSENTIAL
        self.optional += r.optional / DEMAND_ESSENTIAL
        self.burned += (r.glucose_oxidized + r.glucose_glycolysed + r.glucose_biogenesis) / GLUCOSE_PER_FUEL
        self.unused += r.glucose_unused / GLUCOSE_PER_FUEL
        return r

    def errors(self) -> dict[str, float]:
        fuel0, donor0 = self._start
        imported = sum(c.imported for c in self.cells)
        return {
            "fuel": abs(fuel0 + self.input - self.fuel - self.burned - self.unused
                        - sum(self.spent.values())),
            "donor": abs(donor0 - self.donor - imported),
            "mass": max(c.mass_error() for c in self.cells),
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
    redox_noise: tuple[float, float]


def disturbance(seed: int, cause: str, target: int, distance: int, lead: int) -> Disturbance:
    rng = Random(seed)
    low_service = rng.uniform(0.51, 0.68)
    # The witness measures a noisy upstream inlet, including coincidental fluctuations.
    witness = rng.gauss(0.43 if cause == "substrate" else 0.78, 0.22)
    pulse = rng.gauss(0.0, 0.065)
    redox = (rng.gauss(0.0, REDOX_NOISE), rng.gauss(0.0, REDOX_NOISE))
    return Disturbance(cause, target, distance, lead, round(low_service, 6), witness, pulse, redox)


def cue(value: float) -> str:
    return "low_inlet" if value < 0.63 else "ordinary_inlet"


def pulse_bin(response: float) -> str:
    return "pulse_gain" if response >= 0.12 else "pulse_flat"


def redox_bin(baseline: float, now: float) -> str:
    return "redox_oxidized" if now < baseline - REDOX_MARGIN else "redox_reduced"


@dataclass
class Forecast:
    """Action outcomes recorded by the tissue, without disturbance labels."""

    outcomes: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    probe_samples: dict[str, list[bool]] = field(default_factory=dict)

    def update(self, context: str, action: str, score: float) -> None:
        self.outcomes.setdefault(context, {}).setdefault(action, []).append(score)

    def value(self, context: str, action: str) -> float:
        values = self.outcomes.get(context, {}).get(action)
        return mean(values) if values else 0.0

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


ALARM_CONTEXTS = ("local", "low_inlet", "ordinary_inlet", "redox_oxidized", "redox_reduced")


@dataclass
class Controller:
    arm: str
    forecast: Forecast | None = None

    def choose(self, context: str, *, alarm: bool) -> str | None:
        if self.arm in ("wait", "fixed_redirect", "fixed_repair"):
            return self.arm.removeprefix("fixed_") if alarm else None
        if self.arm == "redox_rule":
            if context == "redox_oxidized":
                return "redirect"
            if context == "redox_reduced":
                return "repair"
            return None
        if self.arm == "reactive" or self.forecast is None:
            if context == "pulse_gain":
                return "redirect"
            if context == "pulse_flat":
                return "repair"
            return "probe" if alarm else None
        if alarm and context in ALARM_CONTEXTS:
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
    redox_arm = controller.arm in REDOX_ARMS
    stocks_before = body.fuel, body.donor, body.essential, body.optional
    shortage_fuel, hit = matched_insult(scene.low_service)
    service, trace = [], []
    action = None
    context = "local"
    response = response_context = action_context = None
    order_tick = ready = None
    route_delivered = 0.0
    receipt = None
    launch = OBSERVATION_TICK - scene.lead
    baseline = cell.energetics(NORMAL_FUEL * GLUCOSE_PER_FUEL, DEMAND_ESSENTIAL, DEMAND_OPTIONAL).nadh
    sensed_baseline = baseline + scene.redox_noise[0]
    redox_read = None
    imported = 0.0
    died_at = None

    for tick in range(WINDOW):
        if tick == launch and relay and body.spend("relay", RELAY_COST * scene.distance):
            receipt = launch + scene.distance
        ambient = NORMAL_FUEL
        if scene.cause == "substrate" and OBSERVATION_TICK <= tick < OBSERVATION_TICK + DURATION:
            ambient = shortage_fuel
        if scene.cause == "damage" and tick == OBSERVATION_TICK:
            cell.net.d = 1.0 - (1.0 - cell.net.d) * (1.0 - hit)

        if tick == receipt and response is None and not redox_arm:
            context = cue(scene.witness)
        elif tick == receipt and response is None and redox_arm and redox_read is None:
            context = cue(scene.witness)
        now = cell.energetics(ambient * GLUCOSE_PER_FUEL, DEMAND_ESSENTIAL, DEMAND_OPTIONAL)
        raw_service = now.essential / DEMAND_ESSENTIAL
        alarm = raw_service < ESSENTIAL - 1e-6
        if alarm and redox_arm and redox_read is None:
            redox_read = now.nadh + scene.redox_noise[1]
            context = redox_bin(sensed_baseline, redox_read)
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
                    pulsed = cell.energetics((ambient + PULSE_FUEL) * GLUCOSE_PER_FUEL, DEMAND_ESSENTIAL,
                                             DEMAND_OPTIONAL).essential / DEMAND_ESSENTIAL
                    response = pulsed - raw_service + scene.pulse_noise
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
        if action == "repair" and tick == ready:
            imported = body.import_mass(target, REPAIR_MASS)
        result = body.serve(target, ambient, routed)
        service.append(result.essential / DEMAND_ESSENTIAL)
        if cell.dead and died_at is None:
            died_at = tick
        if record:
            trace.append({"tick": tick, "inlet": ambient, "relayed": tick == receipt, "context": context,
                          "action": action, "service": service[-1], "psi": result.psi, "nadh": result.nadh,
                          "ros": result.ros, "pools": len(cell.net.mass), "mass": cell.net.total,
                          "fuel": body.fuel, "dead": cell.dead})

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
        "redox_reading": redox_read, "essential": essential, "optional": optional,
        "score": essential + OPTIONAL_VALUE * optional - ENERGY_PRICE * fuel_draw - DONOR_PRICE * donor_draw,
        "fuel_draw": fuel_draw, "donor_draw": donor_draw, "routed_fuel": route_delivered, "imported": imported,
        "initial_shortfall": 1 - scene.low_service, "protected_ticks": sum(v >= 0.98 for v in during),
        "recovery": recovery, "died": cell.dead, "died_at": died_at, "pools_after": len(cell.net.mass),
        "final_mass": cell.net.total, "final_damage": cell.net.mean("d"), "trace": trace,
    }


def acquire_forecast(start: int, samples: int, arm: str) -> Forecast:
    """Record development encounters with balanced exploration and independent noise."""
    forecast = Forecast()
    for index, cause in product(range(samples), CAUSES):
        seed = start + 3 * index + CAUSES.index(cause)
        scene = disturbance(seed, cause, 0, 1, LEADS[index % len(LEADS)])
        mode = Controller(arm)
        for action in ACTIONS:
            for relay in (False, True):
                direct = episode(Body([make_cell(arm)]), scene, mode, forced=action, relay=relay)
                forecast.update(direct["context"], action, direct["score"])
            if arm in REDOX_ARMS:
                continue
            tested = episode(Body([make_cell(arm)]), scene, mode, forced=action, force_probe=True)
            forecast.update(tested["context"], action, tested["score"] + ENERGY_PRICE * PULSE_FUEL)
            if action == "wait":
                responsive = tested["context"] == "pulse_gain"
                forecast.probe_samples.setdefault("local", []).append(responsive)
                if tested["pulse_context"] != "local":
                    forecast.probe_samples.setdefault(tested["pulse_context"], []).append(responsive)

    # Calibrate early action on genuine background reports, shams included.
    # Wait means withhold preparation and run the same local fallback at onset.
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
            body = Body([make_cell(arm)])
            if action == "wait":
                result = episode(body, scene, mode)
            else:
                result = episode(body, scene, mode, forced=action, early=True)
            forecast.update(context, action, result["score"])
    return forecast


def sequence(arm: str, forecast: Forecast | None, first: Disturbance, second: Disturbance,
             *, record: bool) -> dict:
    body = Body([make_cell(arm) for _ in range(max(first.target, second.target) + 1)])
    controller = Controller(arm, deepcopy(forecast))
    one = episode(body, first, controller, record=record)
    midpoint = {"fuel": body.fuel, "donor": body.donor, "mass": [c.net.total for c in body.cells]}
    # The forecast intervention changes no resource or physiological state.
    if arm == "forecast_erased":
        controller.forecast = None
    elif arm != "forecast_frozen" and controller.forecast is not None:
        used_probe = one["pulse_response"] is not None
        outcome = one["score"] + ENERGY_PRICE * PULSE_FUEL * used_probe
        controller.forecast.update(one["context"], one["action"], outcome)
        if used_probe:
            controller.forecast.probe_samples.setdefault(one["pulse_context"], []).append(
                one["context"] == "pulse_gain")
    two = episode(body, second, controller, record=record)
    return {"first": one, "second": two, "midpoint": midpoint, "ledger": body.errors(),
            "switched": one["action"] != two["action"],
            "both_correct": (one["action"] == RELATED[first.cause] and two["action"] == RELATED[second.cause])}


def summary(data: dict[int, list[float]]) -> dict:
    by_seed = [mean(group) for group in data.values()]
    return {"mean": mean(by_seed), "interval_95": cluster_interval(by_seed)}


def compare(rows: list[dict], treatment: str, control: str, key: str) -> dict:
    by_seed: dict[int, list[float]] = {}
    for row in rows:
        arms = row["arms"]
        delta = float(arms[treatment]["second"][key]) - float(arms[control]["second"][key])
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
    passes = oracle["mean"] > GATE and all(delta["mean"] > GATE for delta in ranked.values())
    return {"passed": passes, "margin": GATE, "best_fixed": strongest,
            "oracle_gain": oracle, "repair_rank_gains": ranked}


# ---------------------------------------------------------------------------
# Capacity memory: learned by damage history, carried by a slow cell variable
# ---------------------------------------------------------------------------

GOAL_CYCLES = 8
GOAL_RECOVERY_H = 240
GOAL_DEFEND_H = 24 * 21
GOAL_REPAIR_DELAY_H = 24
GOAL_REPAIR_MASS = 0.15


def learn_capacity_history(seed: int, severe: bool) -> MitoCell:
    """Eight ten-day cycles of mild (25-40%) or severe (55-70%) respiratory-chain damage.

    Each hit is left for a day, then a fixed amount of healthy mitochondria is imported.
    """
    rng = Random(seed + (7 if severe else 3))
    cell = make_cell()
    glucose = NORMAL_FUEL * GLUCOSE_PER_FUEL
    for _ in range(GOAL_CYCLES):
        hit = rng.uniform(0.55, 0.70) if severe else rng.uniform(0.25, 0.40)
        cell.net.d = 1.0 - (1.0 - cell.net.d) * (1.0 - hit)
        for hour in range(GOAL_RECOVERY_H):
            if hour == GOAL_REPAIR_DELAY_H:
                cell.import_mitochondria(GOAL_REPAIR_MASS)
            cell.step(glucose, DEMAND_ESSENTIAL, DEMAND_OPTIONAL)
    return cell


def defend_capacity(body_cell: MitoCell, memory: float) -> dict:
    """Three weeks on a tighter inlet. Reserve is mitochondrial ATP capacity over resting demand."""
    cell = deepcopy(body_cell)
    cell.memory = memory
    optional = burned = biogenesis = 0.0
    glucose = GOAL_INLET * GLUCOSE_PER_FUEL
    for _ in range(GOAL_DEFEND_H):
        r = cell.step(glucose, DEMAND_ESSENTIAL, DEMAND_OPTIONAL)
        optional += r.optional / DEMAND_ESSENTIAL
        burned += (r.glucose_oxidized + r.glucose_glycolysed) / GLUCOSE_PER_FUEL
        biogenesis += r.glucose_biogenesis / GLUCOSE_PER_FUEL
    demand = DEMAND_ESSENTIAL + DEMAND_OPTIONAL
    capacity = cell.energetics(glucose, 10.0 * demand).atp_mito / demand if not cell.dead else 0.0
    st = stress_test(cell, glucose=glucose, demand=demand) if not cell.dead else None
    return {"reserve": capacity, "spare_ocr_ratio": (st["maximal"] / st["basal"]) if st else 0.0,
            "mass": cell.net.total,
            "damage": cell.net.mean("d"), "memory_end": cell.memory, "optional": optional,
            "fuel_burned": burned, "biogenesis_fuel": biogenesis, "alive": not cell.dead,
            "mass_error": cell.mass_error()}


def goal_trials(seeds: range) -> dict:
    trials = []
    for seed in seeds:
        mild = learn_capacity_history(seed, False)
        severe = learn_capacity_history(seed, True)
        row = {"seed": seed, "memory": {"mild": mild.memory, "severe": severe.memory}}
        for body_name, body in (("mild", mild), ("severe", severe)):
            for trace_name, trace in (("mild", mild.memory), ("severe", severe.memory), ("erased", 0.0)):
                row[f"{body_name}_body_{trace_name}_trace"] = defend_capacity(body, trace)
        trials.append(row)
    effects = {}
    for metric in ("reserve", "mass", "optional", "fuel_burned"):
        trace_effect = {r["seed"]: [mean((r[f"{b}_body_severe_trace"][metric] - r[f"{b}_body_mild_trace"][metric])
                                         for b in ("mild", "severe"))] for r in trials}
        body_effect = {r["seed"]: [mean((r[f"severe_body_{t}_trace"][metric] - r[f"mild_body_{t}_trace"][metric])
                                        for t in ("mild", "severe"))] for r in trials}
        erase_effect = {r["seed"]: [r["severe_body_severe_trace"][metric] - r["severe_body_erased_trace"][metric]]
                        for r in trials}
        effects[metric] = {"trace_effect": summary(trace_effect), "body_effect": summary(body_effect),
                           "severe_retained_minus_erased": summary(erase_effect)}
    return {"effects": effects, "trials": trials}


# ---------------------------------------------------------------------------
# Study
# ---------------------------------------------------------------------------

def study(seeds: int = 16, start: int = 30_000, development: int = 36, goals: bool = True) -> dict:
    if seeds < 1 or development < 12 or start < 0:
        raise ValueError("Use at least one held-out seed and twelve development seeds")
    held_out = range(start, start + seeds)
    controls = ("wait", "fixed_redirect", "fixed_repair", "oracle")
    trials, scenes = [], []
    for seed, distance, lead, causes in product(held_out, DISTANCES, LEADS, (CAUSES, CAUSES[::-1])):
        first = disturbance(seed * 11 + 1, causes[0], distance, distance, lead)
        second = disturbance(seed * 11 + 2, causes[1], distance + 2, distance, lead)
        record = seed == start and (distance, lead) == (2, 4)
        arms = {arm: sequence(arm, None, first, second, record=record) for arm in controls}
        scenes.append((first, second, record))
        trials.append({"seed": seed, "distance": distance, "lead": lead, "causes": causes,
                       "targets": (first.target, second.target), "arms": arms})
    gate = feasibility(trials)
    if not gate["passed"]:
        return {"study": "mitochondrial_brownout_bioenergetic", "gate": gate, "trials": trials}

    # Negative development seeds and positive evaluation seeds never overlap.
    development_start = -1_000_000 - 3 * development
    models = {"learned": acquire_forecast(development_start, development, "learned"),
              "learned_redox": acquire_forecast(development_start, development, "learned_redox")}
    for row, (first, second, record) in zip(trials, scenes, strict=True):
        for arm in ARMS:
            if arm in controls:
                continue
            forecast = None if arm in ("reactive", "redox_rule") else models.get(arm, models["learned"])
            row["arms"][arm] = sequence(arm, forecast, first, second, record=record)
    contrasts = {arm: {metric: compare(trials, "learned", arm, metric)
                       for metric in ("score", "essential", "protected_ticks")}
                 for arm in ARMS if arm not in ("learned", "oracle")}
    contrasts["learned_redox_vs_reactive"] = {m: compare(trials, "learned_redox", "reactive", m)
                                              for m in ("score", "essential", "protected_ticks")}
    contrasts["redox_rule_vs_reactive"] = {m: compare(trials, "redox_rule", "reactive", m)
                                           for m in ("score", "essential", "protected_ticks")}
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
            "death_rate": mean(r["second"]["died"] for r in runs),
            "both_correct": mean(r["both_correct"] for r in runs),
            "second_pools_after": mean(r["second"]["pools_after"] for r in runs),
        }

    sham = []
    for seed, distance, lead in product(held_out, DISTANCES, LEADS):
        scene = disturbance(seed * 11 + 3, "sham", 0, distance, lead)
        for arm in ("learned", "learned_redox"):
            body = Body([make_cell(arm)])
            outcome = episode(body, scene, Controller(arm, models[arm]))
            sham.append({"seed": seed, "arm": arm, "distance": distance, "lead": lead,
                         "outcome": outcome, "ledger": body.errors()})
    sham_rates = {arm: mean(r["outcome"]["action_tick"] is not None for r in sham if r["arm"] == arm)
                  for arm in ("learned", "learned_redox")}
    for row in bins:
        matches = [r for r in sham if r["arm"] == "learned"
                   and (r["distance"], r["lead"]) == (row["distance"], row["lead"])]
        row["sham_commit_rate"] = mean(r["outcome"]["action_tick"] is not None for r in matches)

    goal = goal_trials(held_out) if goals else None
    ledgers = [arm["ledger"] for row in trials for arm in row["arms"].values()]
    ledgers.extend(row["ledger"] for row in sham)
    worst = {key: max(ledger[key] for ledger in ledgers) for key in ledgers[0]}
    if goal:
        worst["goal_mass"] = max(v["mass_error"] for r in goal["trials"] for v in r.values()
                                 if isinstance(v, dict) and "mass_error" in v)
    return {"study": "mitochondrial_brownout_bioenergetic", "seeds": seeds, "start_seed": start,
            "development": development, "pools": POOLS, "tick_hours": 1.0, "gate": gate, "arms": arm_summary,
            "comparisons": contrasts, "light_cone": bins, "sham_commit_rate": sham_rates, "goals": goal,
            "sham": sham, "max_ledger_error": worst,
            "matched_insults": {str(k): v for k, v in sorted(
                {s.low_service: matched_insult(s.low_service) for f, s2, _ in scenes for s in (f, s2)}.items())[:8]},
            "forecast": {arm: {"values": {context: {action: model.value(context, action) for action in ACTIONS}
                                          for context in model.outcomes},
                               "probe_value": {context: model.probe_value(context)
                                               for context in model.probe_samples}}
                         for arm, model in models.items()},
            "trials": trials}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--start", type=int, default=30_000)
    parser.add_argument("--development", type=int, default=36)
    parser.add_argument("--no-goals", action="store_true")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args()
    result = study(args.seeds, args.start, args.development, goals=not args.no_goals)
    if args.format == "json":
        print(json.dumps(result, allow_nan=False, default=float))
        return
    print(f"Oracle feasibility gate: {result['gate']['passed']}")
    if not result["gate"]["passed"]:
        print(f"Oracle and fixed-action contrasts: {json.dumps(result['gate'], default=float)}")
        return
    for arm, row in result["arms"].items():
        print(f"{arm:17s} second score={row['second_score']:7.3f}  both correct={row['both_correct']:5.1%}  "
              f"probe={row['second_probe_rate']:5.1%}  died={row['death_rate']:5.1%}")
    print(f"Light-cone bins passed: {sum(row['in_cone'] for row in result['light_cone'])}")
    print(f"Sham commit rate: {result['sham_commit_rate']}")
    if result["goals"]:
        for metric, eff in result["goals"]["effects"].items():
            print(f"goal {metric:12s} trace={eff['trace_effect']['mean']:+.4f} body={eff['body_effect']['mean']:+.4f}")
    print(f"Ledger errors: {result['max_ledger_error']}")


if __name__ == "__main__":
    main()
