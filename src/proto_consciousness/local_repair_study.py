"""Conserved fuel repair by local production, detours, or a discovered bridge."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from statistics import mean

from .adaptive_relay import Network
from .long_range_study import SIZE

WORLDS = ("production", "detour", "bridge")
ARMS = ("intact", "production", "transport", "scout")
DEMAND = 0.34
BASE_RESERVE = 0.10
CAP = 1.9
BASAL = 0.001
DONOR_FLOOR = 0.11
SCOUT_COST = 0.012
ACK_COST = 0.016
BUILD_COST = 0.07    # per endpoint
BUILD_TICKS = 3
FLOW_COST = 0.015   # loss per unit forwarded
UPKEEP = 0.004      # per endpoint per tick
TICKS = 64


@dataclass(frozen=True)
class ScoutRequest:
    requester: int
    resolve_tick: int


def make_arena(seed: int, world: str, rotated: bool):
    """Generate the lesion and the physical channel's radius-limited contacts."""
    rng = Random(seed + 4937)
    cut = rng.choice((20, 21, 22, 23, 24))
    gap_start = rng.choice((11, 12, 13, 14, 15, 16, 17))
    gap = range(gap_start, gap_start + 14)
    target_y = gap.stop - 2 if rotated else gap.start + 1
    # Reflection changes arm and service-region identities on the second layout.
    def orient(x: int, y: int) -> tuple[int, int]:
        return (y, 45 - x) if rotated else (x, y)
    sites = {orient(x, y) for x in range(46) for y in range(45) if not (x == cut and y in gap)}
    addresses = {spot: node for node, spot in enumerate(sorted(sites))}
    assert len(addresses) == SIZE
    links = set()
    for (x, y), node in addresses.items():
        for step in ((1, 0), (0, 1)):
            other = addresses.get((x + step[0], y + step[1]))
            if other is None:
                continue
            line = (45 - min(y, y + step[1])) if rotated else max(x, x + step[0])
            crosses_cut = (step[1] == 1 if rotated else step[0] == 1) and line == cut
            if world != "bridge" or not crosses_cut:
                links.add((min(node, other), max(node, other)))
    demand = addresses[orient(cut + 1, target_y)]
    depot = addresses[orient(cut - 1, target_y)]
    ports = {}
    for y in gap:
        a, b = (addresses[orient(cut + delta, y)] for delta in (-1, 1))
        ports[a] = b if world == "bridge" else None
        ports[b] = a if world == "bridge" else None
    return Network(SIZE, links), ports, depot, demand


def run_trial(seed: int, world: str, removed: str, rotated: bool) -> dict:
    graph, medium, depot, demand = make_arena(seed, world, rotated)
    visible_ports = tuple(medium)
    reserves = [BASE_RESERVE] * SIZE
    reserves[demand] = 0.18
    pressure = [0.0] * SIZE
    request = [0.0] * SIZE
    substrate = 23.0
    depleted = 0.0
    service = []
    traffic = [0.0] * TICKS
    production = [0.0] * TICKS
    work_done = 0.0
    scheduled: list[ScoutRequest] = []
    approved_at_port: dict[int, int] = {}
    pending: dict[tuple[int, int], int] = {}
    grown: set[tuple[int, int]] = set()
    scouts = approvals = commissioned = retired = 0
    scout_cost = build_cost = upkeep_cost = forward_cost = 0.0
    minted_at = demand if world == "production" else depot
    starting_energy = sum(reserves) + substrate
    for tick in range(TICKS):
        for pair in sorted(grown):
            a, b = pair
            if min(reserves[a], reserves[b]) < UPKEEP:
                graph.remove(a, b)
                grown.remove(pair)
                retired += 1
            else:
                reserves[a] -= UPKEEP
                reserves[b] -= UPKEEP
                upkeep_cost += 2 * UPKEEP
        for (a, b), ready in list(pending.items()):
            if tick == ready:
                graph.add(a, b)
                grown.add((a, b))
                commissioned += 1
                del pending[a, b]
        for proposal in scheduled:
            a = proposal.requester
            b = medium[a]  # Only the physical delivery layer sees the destination.
            if b is None or b in graph.neighbors[a] or reserves[b] < ACK_COST + BUILD_COST + DONOR_FLOOR:
                returned = min(BUILD_COST, CAP - reserves[a])
                reserves[a] += returned
                depleted += BUILD_COST - returned
                continue
            pair = (min(a, b), max(a, b))
            if pair in pending:
                returned = min(BUILD_COST, CAP - reserves[a])
                reserves[a] += returned
                depleted += BUILD_COST - returned
                continue
            reserves[b] -= ACK_COST + BUILD_COST
            scout_cost += ACK_COST
            build_cost += 2 * BUILD_COST
            approvals += 1
            pending[pair] = proposal.resolve_tick + BUILD_TICKS
            approved_at_port[a] = b
            approved_at_port[b] = a
        scheduled.clear()

        # Only the cell with substrate can produce fuel. A replenishing local
        # store senses its own reserve. The remote depot supplies all arms
        # except the world where the load has its own emergency production.
        if removed != "production" or minted_at != demand:
            made = min(0.48, substrate, CAP - reserves[minted_at])
            reserves[minted_at] += made
            substrate -= made
            production[tick] = made if minted_at == demand else 0.0
        request[demand] = 1.0
        pressure = [max(request[node], 0.89 * max((pressure[n] for n in neighbors), default=0.0))
                    for node, neighbors in enumerate(graph.neighbors)]
        if removed != "scout":
            # A cell sees its exposed port and local demand. It pays to scout
            # even when the medium has no living destination in range.
            for a in visible_ports:
                if pressure[a] < 0.80 or reserves[a] < SCOUT_COST + BUILD_COST or tick % 3:
                    continue
                known = approved_at_port.get(a)
                if known is not None and (known in graph.neighbors[a] or (min(a, known), max(a, known)) in pending):
                    continue
                reserves[a] -= SCOUT_COST + BUILD_COST
                scout_cost += SCOUT_COST
                scouts += 1
                scheduled.append(ScoutRequest(a, tick + 1))
        before = reserves.copy()
        for a, neighbors in enumerate(graph.neighbors):
            if before[a] < DONOR_FLOOR or a == demand or not neighbors:
                continue
            # The sender chooses a contact by the neighbor's local demand
            # pressure. A commissioned bridge remains available in the
            # detour-disabled arm.
            candidates = (b for b in neighbors if removed != "transport" or (min(a, b), max(a, b)) in grown)
            b = max(candidates, key=lambda node: (pressure[node], -node), default=None)
            if b is None or pressure[b] <= pressure[a] + 1e-9:
                continue
            moved = min(0.42, max(0.0, min(reserves[a], before[a]) - DONOR_FLOOR), CAP - reserves[b])
            cost = moved * FLOW_COST
            reserves[a] -= moved
            reserves[b] += moved - cost
            forward_cost += cost
            if b == demand:
                traffic[tick] += moved - cost
        for cell, reserve in enumerate(reserves):
            idle = min(reserve, BASAL)
            depleted += idle
            reserves[cell] -= idle
        # Keep a small membrane reserve available for link maintenance.
        delivered = min(DEMAND, max(0.0, reserves[demand] - 0.03))
        reserves[demand] -= delivered
        work_done += delivered
        service.append(delivered)
    recovery = next((tick + 1 for tick in range(TICKS - 7)
                     if min(service[tick:tick + 8]) >= 0.90 * DEMAND), None)
    error = abs(starting_energy - (sum(reserves) + substrate + depleted + work_done
                                   + scout_cost + build_cost + upkeep_cost + forward_cost + BUILD_COST * len(scheduled)))
    return {
        "seed": seed, "world": world, "removed": removed, "rotated": rotated,
        "service": work_done, "tail_service_fraction": mean(service[-16:]) / DEMAND,
        "recovery_tick": recovery, "scouts": scouts, "approvals": approvals,
        "bridges": commissioned, "retired_bridges": retired, "local_production": sum(production),
        "fuel_received": sum(traffic), "scout_cost": scout_cost, "build_cost": build_cost,
        "upkeep_cost": upkeep_cost, "forward_cost": forward_cost, "energy_error": error,
    }


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for world in WORLDS:
        summary[world] = {}
        for arm in ARMS:
            trials = [row for row in rows if row["world"] == world and row["removed"] == arm]
            recovery = [row["recovery_tick"] for row in trials if row["recovery_tick"] is not None]
            summary[world][arm] = {
                "trials": len(trials), "recovered": len(recovery),
                "mean_recovery_tick_when_recovered": mean(recovery) if recovery else None,
                "mean_tail_service_fraction": mean(row["tail_service_fraction"] for row in trials),
                "mean_service": mean(row["service"] for row in trials),
                "bridges": sum(row["bridges"] for row in trials),
                "mean_bridge_energy": mean(row["scout_cost"] + row["build_cost"] + row["upkeep_cost"]
                                           for row in trials),
                "mean_forward_cost": mean(row["forward_cost"] for row in trials),
                "max_energy_error": max(row["energy_error"] for row in trials),
            }
    return summary
