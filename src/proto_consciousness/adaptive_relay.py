"""Local report forwarding and link adaptation for the diagnostic network."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .regional_relay import Edge
from .two_organisms import Observation

ACK_WINDOW = 8
FORWARD_BASE_COST = 8
WIRE_ALLOWANCE = 64
SHORTCUT_REPEATS = 2
QUIET_EPOCHS = 2


def distance(size: int, first: int, second: int) -> int:
    gap = abs(first - second)
    return min(gap, size - gap)


def edge(first: int, second: int) -> Edge:
    return min(first, second), max(first, second)


def seed_ring(size: int) -> set[Edge]:
    return {edge(node, (node + 1) % size) for node in range(size)}


@dataclass
class Network:
    size: int
    links: set[Edge]
    failed: int | None = None
    neighbors: list[set[int]] = field(init=False)
    local_failures: dict[int, set[int]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.links = set(self.links)
        self.neighbors = [set() for _ in range(self.size)]
        for left, right in self.links:
            self.neighbors[left].add(right)
            self.neighbors[right].add(left)

    def add(self, left: int, right: int) -> None:
        self.links.add(edge(left, right))
        self.neighbors[left].add(right)
        self.neighbors[right].add(left)

    def remove(self, left: int, right: int) -> None:
        self.links.remove(edge(left, right))
        self.neighbors[left].remove(right)
        self.neighbors[right].remove(left)

    def distance(self, a: int, b: int) -> int:
        return distance(self.size, a, b)

    def wire_at(self, node: int) -> int:
        return sum(self.distance(node, other) for other in self.neighbors[node])

    @property
    def wire(self) -> int:
        return sum(self.distance(a, b) for a, b in self.links)


@dataclass
class Journey:
    observation: Observation
    path: list[int]
    visited: set[int]
    timeout: int = 0
    no_reply_from: int | None = None
    first_failure: int | None = None


@dataclass
class Acknowledgment:
    path: tuple[int, ...]
    index: int


@dataclass
class Traffic:
    forwards: int = 0
    failures: int = 0
    backtracks: int = 0
    acknowledgments: int = 0
    cost: int = 0

    @property
    def hops(self) -> int:
        return self.forwards + self.failures + self.backtracks + self.acknowledgments


@dataclass
class Delivery:
    observations: list[Observation] = field(default_factory=list)
    acknowledged: list[tuple[int, ...]] = field(default_factory=list)
    traffic: Traffic = field(default_factory=Traffic)
    repair_ticks: list[int] = field(default_factory=list)
    interrupted: int = 0


def route_incident(
    network: Network,
    destination: int,
    observations: tuple[Observation, ...],
    *,
    deadline: int,
    hop_budget: int,
    cost_budget: int,
) -> Delivery:
    """Route using local neighbors. An unanswered send exposes the failed neighbor."""
    result = Delivery()
    waiting = []
    for obs in observations:
        if obs.origin == destination:
            if destination != network.failed:
                result.observations.append(obs)
        elif obs.origin != network.failed:
            waiting.append(Journey(obs, [obs.origin], {obs.origin}))
    acknowledgments: list[Acknowledgment] = []
    destination_distances = [network.distance(node, destination) for node in range(network.size)]
    for tick in range(1, deadline + ACK_WINDOW + 1):
        if not waiting and not acknowledgments:
            break
        used: set[Edge] = set()

        def charge(source: int, target: int, kind: str) -> bool:
            direction = source, target
            cost = FORWARD_BASE_COST + network.distance(source, target)
            traffic = result.traffic
            if direction in used or traffic.hops >= hop_budget or traffic.cost + cost > cost_budget:
                return False
            used.add(direction)
            traffic.cost += cost
            setattr(traffic, kind, getattr(traffic, kind) + 1)
            return True

        ready_to_ack = len(acknowledgments)
        pending = []
        for journey in waiting:
            current = journey.path[-1]
            unavailable = network.local_failures.get(current, set())
            if journey.no_reply_from is not None and tick >= journey.timeout:
                unavailable = network.local_failures.setdefault(current, set())
                unavailable.add(journey.no_reply_from)
                journey.no_reply_from = None
            if tick > deadline:
                continue
            if journey.no_reply_from is not None:
                pending.append(journey)
                continue

            candidates = network.neighbors[current] - journey.visited - unavailable
            backtracking = not candidates
            if backtracking:
                if len(journey.path) == 1:
                    continue
                target = journey.path[-2]
            else:
                target = min(candidates, key=lambda node: (destination_distances[node], node))
            kind = "failures" if target == network.failed else "backtracks" if backtracking else "forwards"
            if not charge(current, target, kind):
                pending.append(journey)
                continue

            if kind == "failures":
                journey.no_reply_from = target
                journey.timeout = tick + 2
                if journey.first_failure is None:
                    journey.first_failure = tick
                    result.interrupted += 1
                pending.append(journey)
            elif backtracking:
                journey.path.pop()
                pending.append(journey)
            else:
                journey.visited.add(target)
                journey.path.append(target)
                if target == destination:
                    result.observations.append(journey.observation)
                    acknowledgments.append(Acknowledgment(tuple(journey.path), len(journey.path) - 1))
                    if journey.first_failure is not None:
                        result.repair_ticks.append(tick - journey.first_failure)
                else:
                    pending.append(journey)
        waiting = pending

        unreturned = []
        for ack in acknowledgments[:ready_to_ack]:
            source, target = ack.path[ack.index], ack.path[ack.index - 1]
            if charge(source, target, "acknowledgments"):
                ack.index -= 1
            if ack.index == 0:
                result.acknowledged.append(ack.path)
            else:
                unreturned.append(ack)
        acknowledgments = unreturned + acknowledgments[ready_to_ack:]
    return result


@dataclass
class Adaptation:
    network: Network
    upkeep: float
    allow_seed_expiry: bool
    quiet: Counter[Edge] = field(default_factory=Counter)
    training_traffic: int = 0
    handshake_hops: int = 0
    training_cost: int = 0
    handshake_cost: int = 0
    maintenance_cost: float = 0.0
    built_wire: int = 0
    seed_links_retired: int = 0
    shortcuts_built: int = 0
    shortcuts_retired: int = 0

    def update(self, deliveries: list[Delivery], epoch: int) -> None:
        seeds = seed_ring(self.network.size)
        used: Counter[Edge] = Counter()
        referrals: Counter[tuple[int, int, int]] = Counter()
        for delivery in deliveries:
            self.training_traffic += delivery.traffic.hops
            self.training_cost += delivery.traffic.cost
            used.update(edge(a, b) for path in delivery.acknowledged for a, b in zip(path, path[1:]))
            referrals.update(
                {
                    (a, b, c)
                    for path in delivery.acknowledged
                    for a, b, c in zip(path, path[1:], path[2:])
                }
            )
        self.maintenance_cost += self.upkeep * self.network.wire
        for link in sorted(self.network.links):
            is_seed = link in seeds
            if is_seed and not self.allow_seed_expiry:
                continue
            threshold = self.upkeep * self.network.distance(*link)
            self.quiet[link] = self.quiet[link] + 1 if used[link] < threshold else 0
            if self.quiet[link] >= QUIET_EPOCHS:
                self.network.remove(*link)
                del self.quiet[link]
                if is_seed:
                    self.seed_links_retired += 1
                else:
                    self.shortcuts_retired += 1

        offers: dict[int, list[tuple[float, int, int]]] = {}
        for (source, via, target), count in referrals.items():
            length = self.network.distance(source, target)
            if count >= SHORTCUT_REPEATS and count > self.upkeep * length:
                offers.setdefault(source, []).append((count - self.upkeep * length, via, target))
        # Rotate speaking order. An endpoint considers only its referrals and budget.
        remaining = 2 * self.network.size
        for offset in range(self.network.size):
            source = (offset + epoch) % self.network.size
            for _, via, target in sorted(offers.get(source, []), key=lambda p: (-p[0], p[2], p[1])):
                if remaining < 4:
                    return
                if target in self.network.neighbors[source] or via not in self.network.neighbors[source]:
                    continue
                if target not in self.network.neighbors[via]:
                    continue
                length = self.network.distance(source, target)
                if self.network.wire_at(source) + length > WIRE_ALLOWANCE:
                    continue
                # Both request and reply travel through the introducer, even on rejection.
                remaining -= 4
                self.handshake_hops += 4
                self.handshake_cost += 4 * FORWARD_BASE_COST + 2 * (
                    self.network.distance(source, via) + self.network.distance(via, target)
                )
                if self.network.wire_at(target) + length <= WIRE_ALLOWANCE:
                    self.network.add(source, target)
                    self.shortcuts_built += 1
                    self.built_wire += length
                break
