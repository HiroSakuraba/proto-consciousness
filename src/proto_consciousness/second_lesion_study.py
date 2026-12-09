"""Sequential repair on one conserved, locally routed fuel network."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from itertools import product
import json
from random import Random
from statistics import mean

from .adaptive_relay import Network, edge
from .local_repair_study import ACK_COST, BUILD_TICKS, DEMAND, FLOW_COST, SCOUT_COST, UPKEEP
from .split_evidence_study import cluster_interval

SOURCE, LOAD = 0, 1
PRELUDE = 6
WINDOW = 40
DEADLINE = 15
SUSTAINED = 8
OPTIONAL_DRAW = 0.14
CONVERSION = 0.90
OPTIONAL_VALUE = 0.15
REQUEST_HOP_COST = 0.002
PROBE_HOP_COST = 0.006
BRIDGE_BUILD_TICKS = BUILD_TICKS + 2
BRIDGE_ENDPOINT_COST = 0.30
PORT_RESERVE = 0.52
ORACLE_MARGIN = 0.25
DETOURS = ("near", "backup", "far")
WIDTHS = (8, 12, 16)
WORLDS = ("backup_open", "backup_cut")
FIXED = ("detour", "bridge")
WAITS = tuple(range(14))


@dataclass(frozen=True)
class Layout:
    lanes: dict[str, tuple[int, ...]]
    conversion_stock: float
    first_window: int
    probe_draw: float

    @classmethod
    def make(cls, seed: int, width: int) -> Layout:
        rng = Random(seed)
        # Vary corridor length along the lesion independently of bridge span.
        lengths = (2 + seed % 2, 3 + seed % 2, width)
        interiors = list(range(2, 2 + sum(length - 1 for length in lengths)))
        rng.shuffle(interiors)
        lanes = {"trunk": (SOURCE, LOAD), "bridge": (SOURCE, LOAD)}
        for name, length in zip(DETOURS, lengths, strict=True):
            lanes[name] = (SOURCE, *[interiors.pop() for _ in range(length - 1)], LOAD)
        return cls(lanes, rng.uniform(1.30, 1.55), rng.choice((30, 32, 34)), rng.random())


@dataclass
class Body:
    layout: Layout
    graph: Network = field(init=False)
    optional_stock: float = field(init=False)
    convertible: float = field(init=False)
    supply: float = 38.0
    ports: list[float] = field(default_factory=lambda: [PORT_RESERVE, PORT_RESERVE])
    tick: int = 0
    selected: str | None = "trunk"
    requests: dict[str, int] = field(default_factory=dict)
    transit: dict[str, dict[int, float]] = field(default_factory=dict)
    bridge_ready: int | None = None
    built: bool = False
    probe_at: int | None = None
    rows: list[dict] = field(default_factory=list)
    initial_energy: float = field(init=False)

    def __post_init__(self) -> None:
        contacts = {edge(a, b) for name, path in self.layout.lanes.items() if name != "bridge"
                    for a, b in zip(path, path[1:])}
        self.graph = Network(1 + max(max(path) for path in self.layout.lanes.values()), contacts)
        self.optional_stock = OPTIONAL_DRAW * (PRELUDE + self.layout.first_window + WINDOW)
        self.convertible = self.layout.conversion_stock
        self.initial_energy = self.stored_energy()

    def stored_energy(self) -> float:
        return self.supply + sum(self.ports) + self.optional_stock + sum(
            sum(packets.values()) for packets in self.transit.values()
        )

    def cut(self, corridor: str) -> None:
        path = self.layout.lanes[corridor]
        # The backup's break is behind its last relay, beyond the load's own contacts.
        contact = path[-3:-1] if corridor == "backup" else path[-2:]
        self.graph.remove(*contact)

    def _advance_requests(self, send: bool) -> float:
        if send:
            self.requests = {name: len(self.layout.lanes[name]) - 1 for name in DETOURS}
        cost = 0.0
        for name, index in tuple(self.requests.items()):
            path = self.layout.lanes[name]
            if self.supply < REQUEST_HOP_COST:
                self.requests.clear()
                break
            self.supply -= REQUEST_HOP_COST
            cost += REQUEST_HOP_COST
            self.requests.pop(name)
            if path[index - 1] not in self.graph.neighbors[path[index]]:
                continue
            if index == 1:
                # The first request that reaches the depot claims its pump.
                self.selected = name
                self.requests.clear()
                break
            self.requests[name] = index - 1
        return cost

    def _advance_bridge(self, scout: bool, costs: dict) -> None:
        if scout and self.ports[LOAD] >= SCOUT_COST:
            self.ports[LOAD] -= SCOUT_COST
            costs["scout"] += SCOUT_COST
            if self.ports[SOURCE] >= ACK_COST + BRIDGE_ENDPOINT_COST and self.ports[LOAD] >= BRIDGE_ENDPOINT_COST:
                self.ports[SOURCE] -= ACK_COST + BRIDGE_ENDPOINT_COST
                self.ports[LOAD] -= BRIDGE_ENDPOINT_COST
                costs["build"] += ACK_COST + 2 * BRIDGE_ENDPOINT_COST
                self.bridge_ready = self.tick + 1 + BRIDGE_BUILD_TICKS
        if self.tick == self.bridge_ready:
            self.graph.add(SOURCE, LOAD)
            self.built = True
            self.bridge_ready = None
            self.selected = "bridge"
            self.requests.clear()
        if self.built:
            if min(self.ports) < UPKEEP:
                self.graph.remove(SOURCE, LOAD)
                self.built = False
                self.selected = None
            else:
                for port in (SOURCE, LOAD):
                    self.ports[port] -= UPKEEP
                costs["upkeep"] += 2 * UPKEEP

    def _move_fuel(self, costs: dict, demand: float) -> dict[str, float]:
        if self.selected is not None:
            path = self.layout.lanes[self.selected]
            # A depot that has received a request can meter fuel for its hop count.
            fuel = min(self.supply, demand / (1 - FLOW_COST) ** (len(path) - 1))
            self.supply -= fuel
            self.transit.setdefault(self.selected, {})[0] = fuel
        delivered = {}
        for name, packets in self.transit.items():
            path = self.layout.lanes[name]
            next_packets = {}
            for index, fuel in packets.items():
                if path[index + 1] not in self.graph.neighbors[path[index]]:
                    costs["spill"] += fuel
                    continue
                lost = FLOW_COST * fuel
                costs["forward"] += lost
                if index + 1 == len(path) - 1:
                    delivered[name] = fuel - lost
                else:
                    next_packets[index + 1] = fuel - lost
            self.transit[name] = next_packets
        return delivered

    def _advance_probe(self, send: bool, costs: dict) -> bool | None:
        upstream, witness, load = self.layout.lanes["backup"][-3:]
        if send and self.ports[LOAD] >= PROBE_HOP_COST:
            self.ports[LOAD] -= PROBE_HOP_COST
            costs["probe"] += PROBE_HOP_COST
            if witness in self.graph.neighbors[load]:
                self.probe_at = self.tick + 1
        if self.tick != self.probe_at:
            return None
        self.probe_at = None
        if self.supply < PROBE_HOP_COST or load not in self.graph.neighbors[witness]:
            return None
        self.supply -= PROBE_HOP_COST
        costs["probe"] += PROBE_HOP_COST
        if self.layout.probe_draw < 0.10:
            return None  # A paid reply dropped in transit.
        continuity = upstream in self.graph.neighbors[witness]
        return not continuity if self.layout.probe_draw < 0.20 else continuity

    def advance(self, *, request: bool = False, scout: bool = False, probe: bool = False,
                demand: float = DEMAND) -> None:
        costs = dict.fromkeys(("requests", "scout", "build", "upkeep", "forward", "spill", "conversion", "probe"), 0.0)
        if request or (scout and self.selected == "near"):
            # All arms use the same pump interlock after detecting supply loss.
            self.selected = None
        costs["requests"] = self._advance_requests(request)
        self._advance_bridge(scout, costs)
        reading = self._advance_probe(probe, costs)
        arrived = self._move_fuel(costs, demand)
        remote = sum(arrived.values())
        optional = min(self.optional_stock, OPTIONAL_DRAW)
        self.optional_stock -= optional
        diverted = min(optional, self.convertible, max(0.0, demand - remote) / CONVERSION)
        self.convertible -= diverted
        local = CONVERSION * diverted
        costs["conversion"] = diverted - local
        service_by_route = {}
        remaining = demand
        # Equal priority per unit of received fuel when pipelines overlap.
        if remote > 0.0:
            service_by_route = {name: fuel * min(1.0, demand / remote) for name, fuel in arrived.items()}
            remaining -= sum(service_by_route.values())
        service_by_route["local"] = min(local, max(0.0, remaining))
        service = sum(service_by_route.values())
        costs["spill"] += max(0.0, remote - demand)
        self.rows.append({"tick": self.tick, "received": arrived, "service_by_route": service_by_route,
                          "service": service, "optional": optional - diverted, "deferred": diverted,
                          "costs": costs, "pump": self.selected, "request": request, "scout": scout,
                          "probe": probe, "probe_reading": reading, "bridge_built": self.built})
        self.tick += 1

    def ledger_error(self) -> float:
        spent = sum(row["service"] + row["optional"] + sum(row["costs"].values()) for row in self.rows)
        return abs(self.initial_energy - self.stored_energy() - spent)


@dataclass
class Controller:
    """Only receives local fuel arrival and elapsed time since a failed receipt."""

    mode: str = "adaptive"
    prior: int = 10
    learned_wait: int | None = None
    interrupted: int | None = None
    bridge_requested: bool = False
    continuity: bool | None = None

    def act(self, tick: int, remote_fuel: float, reading: bool | None) -> tuple[bool, bool, bool]:
        if remote_fuel >= 0.90 * DEMAND:
            if self.interrupted is not None and not self.bridge_requested:
                # Leave enough slack for one additional hop in both directions.
                self.learned_wait = tick - self.interrupted + 2
            if self.mode == "bridge_then_detour" and self.bridge_requested:
                self.mode = "detour"
            self.interrupted = None
            self.continuity = None
            return False, False, False
        first_miss = self.interrupted is None
        if first_miss:
            self.interrupted = tick
        if self.mode in ("bridge", "bridge_then_detour"):
            scout = not self.bridge_requested
            self.bridge_requested = True
            return False, scout, False
        uses_memory = self.mode in ("adaptive", "probe", "probe_masked")
        wait = self.learned_wait if uses_memory and self.learned_wait is not None else self.prior
        if self.mode == "probe" and reading is not None:
            self.continuity = reading
        # An open report buys one extra round trip before falling back to the bridge.
        if self.continuity is True:
            wait += 2
        switch = self.continuity is False or tick - self.interrupted >= wait
        scout = self.mode != "detour" and not self.bridge_requested and switch
        self.bridge_requested |= scout
        probe = first_miss and self.mode in ("probe", "probe_masked")
        return first_miss, scout, probe


def run_trial(seed: int, width: int, world: str, policy: str, *, prior: int = 10,
              window: int = WINDOW, trace_stocks: bool = False) -> dict:
    if window < SUSTAINED:
        raise ValueError(f"allow at least {SUSTAINED} ticks after the second lesion")
    layout = Layout.make(seed, width)
    body = Body(layout)
    controller = Controller()
    second = PRELUDE + layout.first_window
    first_wait = None
    stocks = []
    for tick in range(second + window):
        if tick == PRELUDE:
            body.cut("trunk")
        if tick == second:
            body.cut("near")
            if world == "backup_cut":
                body.cut("backup")
            first_wait = controller.learned_wait
            if policy in ("fresh", "reactive"):
                # Keep the recipient's current physical state yoked. Only the
                # regulator is newly initialized at the second lesion.
                controller = Controller(mode="reactive", prior=prior if policy == "reactive" else 10)
            elif policy == "frozen":
                controller.mode = "bridge" if body.built else "detour"
            elif policy in (*FIXED, "bridge_then_detour", "probe", "probe_masked"):
                controller.mode = policy
        last = sum(body.rows[-1]["received"].values()) if body.rows else DEMAND
        reading = body.rows[-1]["probe_reading"] if body.rows else None
        request, scout, probe = controller.act(tick, last, reading)
        body.advance(request=request, scout=scout, probe=probe)
        if trace_stocks:
            stocks.append({"supply": body.supply, "optional": body.optional_stock,
                           "convertible": body.convertible, "ports": body.ports.copy()})
    trial = {"seed": seed, "width": width, "world": world, "policy": policy,
             "paths": layout.lanes, "cells": body.graph.size, "second_tick": second, "learned_wait": first_wait,
             "first": outcome(body.rows[PRELUDE:second]), "second": outcome(body.rows[second:]),
             "energy_error": body.ledger_error(), "ticks": body.rows}
    if trace_stocks:
        trial["stocks"] = stocks
    return trial


def outcome(rows: list[dict]) -> dict:
    recovery = next((i + 1 for i in range(len(rows) - SUSTAINED + 1)
                     if all(row["service"] >= 0.90 * DEMAND for row in rows[i:i + SUSTAINED])), None)
    service = sum(row["service"] for row in rows)
    deferred = sum(row["deferred"] for row in rows)
    costs = {key: sum(row["costs"][key] for row in rows) for key in rows[0]["costs"]}
    by_route = {name: sum(row["service_by_route"].get(name, 0.0) for row in rows)
                for name in (*DETOURS, "bridge", "local")}
    endpoint = None if recovery is None else recovery + SUSTAINED - 1
    return {"service": service, "net": service - sum(costs.values()) - OPTIONAL_VALUE * deferred,
            "deferred": deferred, "costs": costs, "by_route": by_route,
            "recovery_tick": recovery, "recovery_confirmed_tick": endpoint,
            "recovered_by_deadline": recovery is not None and recovery <= DEADLINE,
            "dominant_route": max(by_route, key=by_route.get)}


def paired_gain(cases: list[dict], policy: str, baseline: str) -> dict:
    pairs = {}
    for case in cases:
        if case["policy"] in (policy, baseline):
            key = case["seed"], case["width"], case["world"]
            pairs.setdefault(key, {})[case["policy"]] = case["second"]["net"]
    by_seed = {}
    for (seed, _, _), values in pairs.items():
        by_seed.setdefault(seed, []).append(values[policy] - values[baseline])
    differences = [mean(values) for values in by_seed.values()]
    return {"mean_net_gain": mean(differences), "seed_bootstrap_95pct": cluster_interval(differences),
            "independent_seeds": len(differences)}


def summarize(cases: list[dict]) -> list[dict]:
    groups = {}
    for case in cases:
        key = case["world"], case["width"], case["policy"]
        groups.setdefault(key, []).append(case)
    rows = []
    for (world, width, policy), group in sorted(groups.items()):
        outcomes = [case["second"] for case in group]
        recovery = [row["recovery_tick"] for row in outcomes if row["recovery_tick"] is not None]
        total_service = sum(row["service"] for row in outcomes)
        rows.append({"world": world, "width": width, "policy": policy, "trials": len(group),
                     "detour_to_bridge": sum(case["first"]["dominant_route"] == "near"
                                             and case["second"]["dominant_route"] == "bridge" for case in group),
                     "recovered": len(recovery),
                     "recovered_by_deadline": sum(row["recovered_by_deadline"] for row in outcomes),
                     "mean_recovery_tick_when_recovered": mean(recovery) if recovery else None,
                     "mean_net": mean(row["net"] for row in outcomes),
                     "mean_service": mean(row["service"] for row in outcomes),
                     "service_share": {name: sum(row["by_route"][name] for row in outcomes) / total_service
                                       if total_service else 0.0 for name in outcomes[0]["by_route"]}})
    return rows


def run_study(development: int, seeds: int, start: int) -> dict:
    dev_cases = list(product(range(development), WIDTHS, WORLDS))
    held_out = list(product(range(start, start + seeds), WIDTHS, WORLDS))
    fixed_development = [run_trial(*case, policy) for case in dev_cases for policy in FIXED]
    wait_scores = {wait: mean(run_trial(*case, "reactive", prior=wait)["second"]["net"]
                              for case in dev_cases) for wait in WAITS}
    calibrated_wait = max(WAITS, key=wait_scores.get)
    fixed_development.extend(run_trial(*case, "reactive", prior=calibrated_wait) for case in dev_cases)
    baselines = (*FIXED, "reactive")

    def fixed_mean(policy: str, world: str | None = None) -> float:
        return mean(row["second"]["net"] for row in fixed_development
                    if row["policy"] == policy and (world is None or world == row["world"]))

    strongest_fixed = max(baselines, key=fixed_mean)
    oracle_choices = {world: max(baselines, key=lambda policy: fixed_mean(policy, world)) for world in WORLDS}
    cases = [run_trial(*case, policy, prior=calibrated_wait) for case in held_out for policy in baselines]
    cases.extend({**row, "policy": "oracle"} for row in list(cases) if row["policy"] == oracle_choices[row["world"]])
    gate = paired_gain(cases, "oracle", strongest_fixed)
    gate_passed = len(set(oracle_choices.values())) > 1 and gate["mean_net_gain"] >= ORACLE_MARGIN
    comparisons = {}
    probe_comparisons = {}
    if gate_passed:
        cases.extend(run_trial(*case, policy, prior=calibrated_wait) for case in held_out
                     for policy in ("adaptive", "fresh", "frozen", "probe", "probe_masked"))
        comparisons = {policy: paired_gain(cases, "adaptive", policy)
                       for policy in (strongest_fixed, "oracle", "fresh", "reactive", "frozen")}
        comparisons["reactive_by_world"] = {world: paired_gain(
            [row for row in cases if row["world"] == world], "adaptive", "reactive") for world in WORLDS}
        probe_comparisons = {policy: paired_gain(cases, "probe", policy) for policy in
                             ("probe_masked", "adaptive", strongest_fixed, "reactive", "oracle")}
    return {"study": "second_lesion", "start_seed": start, "seeds": seeds, "development_seeds": development,
            "widths": WIDTHS, "window": WINDOW, "deadline": DEADLINE, "sustained_ticks": SUSTAINED,
            "strongest_fixed": strongest_fixed, "oracle_choices": oracle_choices, "oracle_margin": ORACLE_MARGIN,
            "oracle_gate": {**gate, "passed": gate_passed}, "calibrated_wait": calibrated_wait,
            "development_wait_scores": wait_scores, "adaptive_comparisons": comparisons,
            "probe_comparisons": probe_comparisons,
            "max_energy_error": max(row["energy_error"] for row in cases),
            "summary": summarize(cases), "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=int, default=16)
    parser.add_argument("--seeds", type=int, default=48)
    parser.add_argument("--start", type=int, default=900)
    args = parser.parse_args()
    if args.development < 1 or args.seeds < 1 or args.start < args.development:
        parser.error("use positive seed counts and a held-out start after development")
    print(json.dumps(run_study(args.development, args.seeds, args.start), allow_nan=False))


if __name__ == "__main__":
    main()
