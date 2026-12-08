"""Local physiology for the embodied study, including paid, delayed link activation."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import AbstractSet, ClassVar

from .adaptive_relay import edge, seed_ring
from .embodied_study import BASE_COSTS, HOP_ENERGY, INITIAL_RESERVE, SIZE, Body
from .physics import debit

REGION_SIZE = SIZE // 2
NODE_ALARM = 14.0 / REGION_SIZE
NODE_CAP = 6.0
BASAL = 1.25 / REGION_SIZE
DONOR_FLOOR = 1.20
MAX_GIFT = 0.46
GIFT_COST = 0.035
SLEEP_FRACTION = 0.12
AWAKE_TICKS = 4
STEER_COST = 0.50
PREPARE_COST = 0.24
PREPARED_INFLOW = 0.19


@dataclass(frozen=True)
class Metabolism:
    """A bounded conversion from local fuel to usable reserve per cell."""

    fuel_per_cell: float = 1.2
    rate: float = 0.20
    efficiency: float = 0.80

    def __post_init__(self) -> None:
        if any(not isfinite(value) or value < 0 for value in (self.fuel_per_cell, self.rate)):
            raise ValueError("Metabolic fuel and rate must be finite and nonnegative")
        if not 0 < self.efficiency <= 1:
            raise ValueError("Metabolic efficiency must be positive and at most one")


@dataclass(frozen=True)
class Physiology:
    share: bool = True
    sleep: bool = True
    steer: bool = True
    metabolism: Metabolism | None = None


@dataclass(frozen=True)
class PendingGift:
    donor: int
    recipient: int
    energy: float


@dataclass
class Tissue(Body):
    """The body exposes local reserves and forecasts to the acting controller.

    The region totals are bookkeeping outputs. Reserve is only available where
    it is held, including when a sender waits for a gift already committed.
    """

    retry_power_after: ClassVar[int | None] = 2
    site: int = 0
    witness: int = 16
    physiology: Physiology = field(default_factory=Physiology)
    node_reserves: list[float] = field(init=False)
    inflow_local: list[float] = field(init=False)
    baseline_contacts: list[list[int]] = field(init=False)
    current_forecast: list[float] = field(init=False)
    metabolic_fuel: list[float] = field(init=False)
    production_rate: list[float] = field(init=False)
    energy_produced: float = field(default=0.0, init=False)
    site_energy_produced: float = field(default=0.0, init=False)
    pending: list[PendingGift] = field(default_factory=list, init=False)
    prepared: set[int] = field(default_factory=set, init=False)
    observation_until: dict[int, int] = field(default_factory=dict, init=False)
    awake_until: dict[tuple[int, int], int] = field(default_factory=dict, init=False)
    ready_at: dict[tuple[int, int], int] = field(default_factory=dict, init=False)
    scaffold: AbstractSet[tuple[int, int]] = field(init=False)
    base_upkeep: list[float] = field(init=False)
    full_upkeep: dict[tuple[int, int], float] = field(init=False)
    wake_count: int = field(default=0, init=False)
    wake_energy: float = field(default=0.0, init=False)
    upkeep_energy: float = field(default=0.0, init=False)
    shared_energy: float = field(default=0.0, init=False)
    share_count: int = field(default=0, init=False)
    node_distress: list[int] = field(default_factory=lambda: [0, 0], init=False)
    node_low: float = field(default=NODE_CAP, init=False)
    site_distress: int = field(default=0, init=False)
    turnover: tuple[int, ...] = ()
    starting_donor: tuple[int, float] | None = None

    def __post_init__(self) -> None:
        self._configure_energy_budget()
        size = self.network.size
        half = size // 2
        if half < 4 or not (0 <= self.site < size and 0 <= self.witness < size):
            raise ValueError("Local tissue needs two regions of at least four nodes and valid sensing sites")
        self.scaffold = self.structural_links()
        self.node_reserves = [INITIAL_RESERVE / REGION_SIZE] * size
        self._redistribute_starting_energy()
        self.inflow_local = [2.3 / REGION_SIZE] * size
        metabolism = self.physiology.metabolism
        fuel = min(metabolism.fuel_per_cell, self.source / size) if metabolism is not None else 0.0
        self.metabolic_fuel = [fuel] * size
        self.production_rate = [metabolism.rate if metabolism is not None else 0.0] * size
        self.source -= fuel * size
        self.baseline_contacts = [[] for _ in range(size)]
        for a, b in sorted(self.scaffold):
            if self.patch_of(a) == self.patch_of(b):
                self.baseline_contacts[a].append(b)
                self.baseline_contacts[b].append(a)
        self.full_upkeep = {
            link: self.upkeep_rate * self.network.distance(*link) / 2 for link in self.network.links
        }
        self.base_upkeep = [0.0] * size
        for link, drain in self.full_upkeep.items():
            weight = SLEEP_FRACTION if self.physiology.sleep and link not in self.scaffold else 1.0
            for node in link:
                self.base_upkeep[node] += drain * weight
        self.current_forecast = [
            self.inflow_local[node] - BASAL - self.base_upkeep[node] for node in range(size)
        ]
        if self.declining:
            for node in range(self.patient * half, (self.patient + 1) * half):
                self.current_forecast[node] += (0.18 - 2.3) / REGION_SIZE
        if self.network.failed is not None:
            self._take_offline(self.network.failed)
        self.sensed_trend = self.current_forecast[self.site] + self.expected_production(self.site, 1)
        self._summarize_reserves()

    def structural_links(self) -> AbstractSet[tuple[int, int]]:
        return seed_ring(self.network.size)

    def _redistribute_starting_energy(self) -> None:
        # The preassigned diagnostic site and witness begin with larger stores,
        # funded by their own region's original 24 units.
        roles = {self.site: 4.6, self.witness: 3.8}
        if self.starting_donor is not None:
            donor, reserve = self.starting_donor
            if not (0 <= donor < self.network.size and 0 <= reserve <= NODE_CAP):
                raise ValueError("The starting donor allocation needs a valid node and reserve")
            roles[donor] = max(roles.get(donor, 0.0), reserve)
        half = self.network.size // 2
        for patch in range(2):
            nodes = range(patch * half, (patch + 1) * half)
            assigned = {node: roles[node] for node in nodes if node in roles}
            reserve = (self.reserves[patch] - sum(assigned.values())) / (half - len(assigned))
            for node in nodes:
                self.node_reserves[node] = assigned.get(node, reserve)

    def _take_offline(self, node: int) -> None:
        self.dissipated += self.node_reserves[node] + self.metabolic_fuel[node]
        self.node_reserves[node] = 0.0
        self.metabolic_fuel[node] = 0.0

    def replace_nodes(self, nodes: tuple[int, ...]) -> None:
        """Reset a subset to a neutral state, charging fresh reserves to the source."""
        for node in nodes:
            self._take_offline(node)
            self.observation_until.pop(node, None)
            self.prepared.discard(node)
            self.current_forecast[node] = 0.0
            refill = min(self.source, INITIAL_RESERVE / REGION_SIZE)
            self.source -= refill
            self.node_reserves[node] = refill
            if self.physiology.metabolism is not None:
                fuel = min(self.source, self.physiology.metabolism.fuel_per_cell)
                self.source -= fuel
                self.metabolic_fuel[node] = fuel
        for link in tuple(self.awake_until):
            if any(node in link for node in nodes):
                self.awake_until.pop(link)
                self.ready_at.pop(link)

    def _debit_node(self, node: int, amount: float) -> float:
        self.node_reserves[node], paid, _ = debit(self.node_reserves[node], amount)
        self.dissipated += paid
        return paid

    def pay_at(self, node: int, amount: float) -> bool:
        if node == self.network.failed or self.node_reserves[node] < amount:
            return False
        self.active_energy += self._debit_node(node, amount)
        return True

    def _awake(self, link: tuple[int, int]) -> bool:
        return (not self.physiology.sleep or link in self.scaffold
                or self.awake_until.get(link, -1) >= self.tick)

    def _prepare_link(self, source: int, target: int, link: tuple[int, int]) -> bool:
        if self._awake(link):
            return self.tick >= self.ready_at.get(link, 0)
        span = self.network.distance(*link)
        send, receive = 0.09 + 0.014 * span, 0.05 + 0.006 * span
        if self.node_reserves[target] < receive or not self.pay_at(source, send):
            return False
        self.pay_at(target, receive)
        self.wake_energy += send + receive
        self.wake_count += 1
        self.ready_at[link] = self.tick + 1
        self.awake_until[link] = self.tick + AWAKE_TICKS
        return False

    def authorize_hop(self, source: int, target: int, cost: int) -> bool:
        # Both ends of a working connection pay the same physical hop cost in
        # total as in the pooled control. A dead endpoint cannot pay its share.
        half = HOP_ENERGY * cost / 2
        if target == self.network.failed:
            # A paid unanswered transmitter pulse still reaches the routing timeout.
            return self.pay_at(source, half)
        link = edge(source, target)
        if not self._prepare_link(source, target, link):
            return False
        if self.node_reserves[target] < half or not self.pay_at(source, half):
            return False
        self.pay_at(target, half)
        if self.physiology.sleep and link not in self.scaffold:
            self.awake_until[link] = self.tick + AWAKE_TICKS
        return True

    def open_view(self, node: int) -> bool:
        if not self.physiology.steer or not self.pay_at(node, STEER_COST):
            return False
        self.advance()
        self.observation_until[node] = self.tick + 2
        return True

    def view_is_open(self, node: int) -> bool:
        return self.tick <= self.observation_until.get(node, -1)

    def forecast(self, site: int, witness: int) -> tuple[float, float, tuple[int, ...], tuple[float, ...]]:
        span = self.network.distance(site, witness)
        link = edge(site, witness)
        direct = witness in self.network.neighbors[site]
        remote_ticks = 3 + int(not self._awake(link)) if direct else 1 + 2 * min(4, span)
        first_span = span if direct else min(3, span)
        wake = (0.09 + 0.014 * span) if direct and not self._awake(link) else 0.0
        # This projects only the site's first hop, its expected receipt, and
        # local reserve. It does not inspect distant nodes' power or the route.
        remote_cost = HOP_ENERGY * (8 + first_span) + wake
        durations = (remote_ticks, 1, 1)
        costs = (remote_cost, *BASE_COSTS[1:])
        if self.physiology.steer:
            durations += (remote_ticks + 1,)
            costs += (remote_cost,)
        return self.node_reserves[site], NODE_ALARM, durations, costs

    def evidence_delivery_probability(self, probe: int, site: int, witness: int) -> float:
        if probe in (1, 2):
            return 1.0
        # A coarse prior, using the only route evidence the
        # initiator has before sending: one of its own ports or a relay route.
        direct = witness in self.network.neighbors[site]
        if probe == 3:
            return 0.83 if direct else 0.48
        return 0.90 if direct else 0.55

    def fund_repair(self, site: int, amount: float, deadline: int) -> bool:
        while self.tick < deadline:
            if self.node_reserves[site] >= amount + NODE_ALARM:
                return self.pay_at(site, amount)
            self.advance(conserving=True)
        return False

    def expected_production(self, node: int, ticks: int) -> float:
        metabolism = self.physiology.metabolism
        if metabolism is None:
            return 0.0
        return min(self.metabolic_fuel[node], max(0, ticks) * self.production_rate[node]) * metabolism.efficiency

    def project_reserve(self, node: int, ticks: int) -> float:
        reserve = self.node_reserves[node] + self.current_forecast[node] * ticks
        return min(NODE_CAP, reserve + self.expected_production(node, ticks))

    def _produce(self, node: int, metabolism: Metabolism) -> None:
        room = max(0.0, NODE_CAP - self.node_reserves[node]) / metabolism.efficiency
        spent = min(self.metabolic_fuel[node], self.production_rate[node], room)
        produced = spent * metabolism.efficiency
        self.metabolic_fuel[node] -= spent
        self.node_reserves[node] += produced
        self.dissipated += spent - produced
        self.energy_produced += produced
        if node == self.site:
            self.site_energy_produced += produced

    def prepare(self, node: int, predicted_load: float, lead: int) -> bool:
        unassisted = self.project_reserve(node, lead) - predicted_load
        if lead <= 0 or unassisted >= NODE_ALARM or not self.pay_at(node, PREPARE_COST):
            return False
        self.prepared.add(node)
        return True

    def apply_load(self, node: int, amount: float) -> float:
        """Apply the physical shortfall and report any load left unserved."""
        return amount - self._debit_node(node, amount)

    def _refund(self, donor: int, value: float) -> None:
        accepted = min(value, NODE_CAP - self.node_reserves[donor])
        self.node_reserves[donor] += accepted
        self.source += value - accepted

    def _receive_gifts(self) -> None:
        for gift in self.pending:
            recipient = gift.recipient
            if recipient == self.network.failed:
                self._refund(gift.donor, gift.energy)
                continue
            room = NODE_CAP - self.node_reserves[recipient]
            amount = min(room, gift.energy)
            self.node_reserves[recipient] += amount
            self._refund(gift.donor, gift.energy - amount)
            self.shared_energy += amount
            self.share_count += int(amount > 0)
        self.pending.clear()

    def _request_gifts(self) -> None:
        if not self.physiology.share:
            return
        # A request is a local contact signal. Donors lock their own stock
        # immediately and delivery takes a tick. No promise spends twice.
        snapshot = self.node_reserves.copy()
        available = snapshot.copy()
        for recipient, contacts in enumerate(self.baseline_contacts):
            if recipient == self.network.failed:
                continue
            goal = self.gift_goal(recipient)
            requested = goal - snapshot[recipient]
            if requested < 0.12:
                continue
            for donor in contacts:
                if snapshot[donor] <= snapshot[recipient] + 0.20 and goal <= 1.25:
                    continue
                room = available[donor] - DONOR_FLOOR - GIFT_COST
                amount = min(requested, room, MAX_GIFT)
                if amount <= 0:
                    continue
                available[donor] -= amount + GIFT_COST
                self.node_reserves[donor] -= amount
                self.active_energy += self._debit_node(donor, GIFT_COST)
                self.pending.append(PendingGift(donor, recipient, amount))
                requested -= amount

    def gift_goal(self, node: int) -> float:
        if node in self.prepared:
            return 5.40
        return 3.45 if node == self.site else 2.90 if node == self.witness else 1.25

    def _upkeep_now(self) -> list[float]:
        cost = self.base_upkeep.copy()
        for link, expiry in tuple(self.awake_until.items()):
            if expiry < self.tick:
                del self.awake_until[link]
                self.ready_at.pop(link)
            else:
                extra = self.full_upkeep[link] * (1.0 - SLEEP_FRACTION)
                for node in link:
                    cost[node] += extra
        return cost

    def _summarize_reserves(self) -> None:
        half = self.network.size // 2
        self.reserves[0] = sum(self.node_reserves[:half])
        self.reserves[1] = sum(self.node_reserves[half:])

    def _settle_medium(self) -> None:
        pass

    def ambient_inflow(self, node: int, patch: int) -> float:
        inflow = self.inflow_local[node]
        if self.declining and patch == self.patient and self.tick <= 9:
            inflow = 0.18 / REGION_SIZE
        return inflow + (PREPARED_INFLOW if node in self.prepared else 0.0)

    def advance(self, *, conserving: bool = False) -> None:
        self.tick += 1
        self._receive_gifts()
        if self.tick == 2 and self.turnover:
            self.replace_nodes(self.turnover)
        upkeep = self._upkeep_now()
        metabolism = self.physiology.metabolism
        half = self.network.size // 2
        for node, charge in enumerate(upkeep):
            if node == self.network.failed:
                continue
            patch = node >= half
            before = self.node_reserves[node]
            rest = node in self.prepared or (node == self.site and conserving)
            basal = BASAL * (0.36 if rest else 1)
            self._debit_node(node, basal)
            self.upkeep_energy += self._debit_node(node, charge)
            inflow = self.ambient_inflow(node, patch)
            intake = min(inflow, NODE_CAP - self.node_reserves[node], self.source)
            self.node_reserves[node] += intake
            self.source -= intake
            self.current_forecast[node] = self.node_reserves[node] - before - (BASAL - basal)
            if metabolism is not None:
                self._produce(node, metabolism)
        self.sensed_trend = self.current_forecast[self.site] + self.expected_production(self.site, 1)
        self._settle_medium()
        self._request_gifts()
        self._summarize_reserves()
        self.lowest = min(self.lowest, *self.reserves)
        for patch, reserve in enumerate(self.reserves):
            self.distress[patch] += int(reserve < NODE_ALARM * half)
        for node, reserve in enumerate(self.node_reserves):
            if node != self.network.failed:
                self.node_low = min(self.node_low, reserve)
                self.node_distress[node >= half] += int(reserve < NODE_ALARM)
        self.site_distress += int(self.node_reserves[self.site] < NODE_ALARM)

    @property
    def energy_in_transit(self) -> float:
        return sum(g.energy for g in self.pending)

    @property
    def energy_error(self) -> float:
        accounted = (sum(self.node_reserves) + sum(self.metabolic_fuel) + self.source
                     + self.dissipated + self.energy_in_transit)
        return abs(accounted - self.initial_energy)
