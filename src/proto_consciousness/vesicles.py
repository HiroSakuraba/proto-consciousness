"""Resource-limited packets that cross the medium without a formed link."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, exp, isfinite
from random import Random
from typing import Callable

from .embodied_study import ROUTE_LEG
from .tissue import NODE_ALARM, NODE_CAP, Tissue


@dataclass(frozen=True)
class VesicleRule:
    cooldown: int = 3
    ttl: int = 9
    payload_limit: float = 0.90
    usable_fraction: float = 0.80
    uptake_cost: float = 0.12

    def __post_init__(self) -> None:
        if self.cooldown < 1 or self.ttl < 1:
            raise ValueError("Vesicle cooldown and lifetime must be positive")
        if not isfinite(self.usable_fraction) or not 0 <= self.usable_fraction <= 1:
            raise ValueError("Usable cargo fraction must be between zero and one")
        if any(not isfinite(value) or value < 0 for value in (self.payload_limit, self.uptake_cost)):
            raise ValueError("Vesicle energy limits must be finite and nonnegative")


@dataclass(frozen=True)
class DemandNotice:
    """A sender's forecast of a load, which the recipient may choose to act on."""

    energy: float
    due: int

    def __post_init__(self) -> None:
        if not isfinite(self.energy) or self.energy < 0 or self.due < 0:
            raise ValueError("A notice needs a finite nonnegative load and due tick")


@dataclass(frozen=True)
class IntakeRule:
    forecast: bool = True
    reserve_target: float = 4.8
    horizon: int = 4

    def __post_init__(self) -> None:
        if not 0.0 <= self.reserve_target <= NODE_CAP or self.horizon < 1:
            raise ValueError("Intake requires a feasible reserve target and a positive horizon")


@dataclass(frozen=True)
class Offer:
    source: int
    recipient: int
    signal: tuple[str, str] | None
    energy: float
    notice: DemandNotice | None = None


@dataclass(frozen=True)
class InFlightOffer:
    offer: Offer
    arrival: int
    expires: int
    encountered: bool


@dataclass
class VesicleChannel:
    seed: int
    rule: VesicleRule = field(default_factory=VesicleRule)
    pending: dict[int, InFlightOffer] = field(default_factory=dict)
    received: dict[int, tuple[Offer, int]] = field(default_factory=dict)
    last_release: dict[int, int] = field(default_factory=dict)
    source_serial: dict[int, int] = field(default_factory=dict)
    sent: int = 0
    accepted: int = 0
    rejected: int = 0
    lost: int = 0
    expired: int = 0
    cooldown_blocked: int = 0
    release_energy: float = 0.0
    unpack_energy: float = 0.0
    packaged_energy: float = 0.0
    delivered_energy: float = 0.0

    @staticmethod
    def delay(span: int) -> int:
        return 1 + ceil(span / 3)

    @staticmethod
    def encounter_probability(span: int) -> float:
        return 0.98 * exp(-span / 17.0)

    def release(
        self, body: Tissue, source: int, recipient: int, signal: tuple[str, str] | None,
        energy: float, *, notice: DemandNotice | None = None,
    ) -> int | None:
        if not isfinite(energy) or energy < 0:
            raise ValueError("Vesicle cargo must be finite and nonnegative")
        if not (0 <= source < body.network.size and 0 <= recipient < body.network.size):
            raise ValueError("Vesicle endpoints must belong to the arena")
        organism = body.patch_of(source)
        if body.patch_of(recipient) == organism or recipient in body.network.neighbors[source]:
            return None
        if body.tick - self.last_release.get(organism, -self.rule.cooldown) < self.rule.cooldown:
            self.cooldown_blocked += 1
            return None
        span = body.network.distance(source, recipient)
        cost = 0.10 + 0.012 * span
        spare = body.node_reserves[source] - NODE_ALARM - cost
        cargo = max(0.0, min(spare, energy, self.rule.payload_limit))
        if signal is None and self.rule.usable_fraction * cargo <= self.rule.uptake_cost:
            return None
        if spare < 0 or not body.pay_at(source, cost):
            return None
        # Cargo is withdrawn from the donor but remains in circulation until
        # delivery or decay. Shell formation is separately dissipated.
        body.node_reserves[source] -= cargo
        self.sent += 1
        token = self.sent
        self.last_release[organism] = body.tick
        self.release_energy += cost
        self.packaged_energy += cargo
        serial = self.source_serial.get(source, 0)
        self.source_serial[source] = serial + 1
        rng = Random(self.seed * 1000003 + source * 3001 + recipient * 97 + serial)
        arrival = body.tick + self.delay(span) + rng.randrange(3)
        encountered = rng.random() < self.encounter_probability(span)
        self.pending[token] = InFlightOffer(Offer(source, recipient, signal, cargo, notice), arrival,
                                            body.tick + self.rule.ttl, encountered)
        return token

    def settle(self, body: Tissue, accepts: Callable[[Offer], bool]) -> None:
        for token, (_, expires) in tuple(self.received.items()):
            if body.tick > expires:
                del self.received[token]
        for token, flight in tuple(self.pending.items()):
            if body.tick < min(flight.arrival, flight.expires):
                continue
            del self.pending[token]
            offer = flight.offer
            if flight.arrival > flight.expires:
                self.expired += 1
                body.dissipated += offer.energy
                continue
            if not flight.encountered or offer.recipient == body.network.failed:
                self.lost += 1
                body.dissipated += offer.energy
                continue
            if not accepts(offer) or not body.pay_at(offer.recipient, self.rule.uptake_cost):
                self.rejected += 1
                body.dissipated += offer.energy
                continue
            usable = min(NODE_CAP - body.node_reserves[offer.recipient],
                         self.rule.usable_fraction * offer.energy)
            body.node_reserves[offer.recipient] += usable
            body.dissipated += offer.energy - usable
            self.delivered_energy += usable
            self.unpack_energy += self.rule.uptake_cost
            self.accepted += 1
            self.received[token] = (offer, flight.expires)

    @property
    def in_transit_energy(self) -> float:
        return sum(flight.offer.energy for flight in self.pending.values())

    def statistics(self) -> dict:
        return {
            "packets_sent": self.sent, "packets_accepted": self.accepted,
            "packets_rejected": self.rejected, "packets_lost": self.lost,
            "packets_expired": self.expired, "packets_pending": len(self.pending),
            "packet_release_energy": self.release_energy, "packet_unpack_energy": self.unpack_energy,
            "packet_packaged_energy": self.packaged_energy, "packet_delivered_energy": self.delivered_energy,
            "packet_cooldown_blocked": self.cooldown_blocked,
        }


@dataclass
class VesicleTissue(Tissue):
    channel: VesicleChannel = field(default_factory=lambda: VesicleChannel(0))
    permit_intake: bool = True
    carried_energy: float = 0.0
    intake: IntakeRule | None = None
    refused_sufficient_supply: int = field(default=0, init=False)
    refused_late_notice: int = field(default=0, init=False)
    refused_uptake_cost: int = field(default=0, init=False)

    def can_release_between(self, source: int, target: int) -> bool:
        return self.patch_of(source) != self.patch_of(target) and target not in self.network.neighbors[source]

    def accepts(self, offer: Offer) -> bool:
        if not self.permit_intake or offer.recipient not in (self.site, self.witness):
            return False
        cost = self.channel.rule.uptake_cost
        node = offer.recipient
        stored = self.node_reserves[node]
        if stored < cost:
            self.refused_uptake_cost += 1
            return False
        if self.intake is not None:
            if offer.notice is not None:
                ticks = offer.notice.due - self.tick
                if ticks <= 0:
                    self.refused_late_notice += 1
                    return False
                target = NODE_ALARM + offer.notice.energy
            elif offer.energy > 0.0:
                ticks = self.intake.horizon
                target = self.intake.reserve_target
            else:
                # Pure diagnostic traffic requires the ability to pay for it.
                return offer.signal is not None
            projected = self.project_reserve(node, ticks) if self.intake.forecast else stored
            if projected >= target:
                self.refused_sufficient_supply += 1
                return False
        if offer.signal is not None:
            return True
        usable = min(NODE_CAP - stored + cost, offer.energy * self.channel.rule.usable_fraction)
        return usable > cost

    def intake_statistics(self) -> dict:
        return {
            "refused_sufficient_supply": self.refused_sufficient_supply,
            "refused_late_notice": self.refused_late_notice,
            "refused_uptake_cost": self.refused_uptake_cost,
        }

    def _settle_medium(self) -> None:
        self.channel.settle(self, self.accepts)

    def await_offer(self, token: int, deadline: int) -> Offer | None:
        while self.tick < deadline and token not in self.channel.received:
            self.advance()
        # A dropped envelope does not return an acknowledgment.
        item = self.channel.received.pop(token, None)
        return item[0] if item is not None and self.tick <= deadline else None

    def send(
        self, source: int, target: int, probe: str, symbol: str, deadline: int, *, training: bool,
        leg_limit: int = ROUTE_LEG, crossing: Callable[[int, int], bool] | None = None,
    ) -> bool:
        if training or crossing is not None or not self.can_release_between(source, target):
            return super().send(source, target, probe, symbol, deadline, training=training,
                                leg_limit=leg_limit, crossing=crossing)
        limit = min(deadline, self.tick + leg_limit)
        if limit <= self.tick:
            return False
        energy = 0.0 if probe == "watch" else self.carried_energy
        token = self.channel.release(self, source, target, (probe, symbol), energy)
        if token is None:
            # A temporarily rate-limited sender can still use a physical route.
            return super().send(source, target, probe, symbol, limit, training=training,
                                leg_limit=leg_limit)
        return self.await_offer(token, limit) is not None

    def forecast(self, site: int, witness: int) -> tuple[float, float, tuple[int, ...], tuple[float, ...]]:
        energy, floor, times, costs = super().forecast(site, witness)
        if not self.can_release_between(site, witness):
            return energy, floor, times, costs
        span = self.network.distance(site, witness)
        one_way = self.channel.delay(span) + 1
        roundtrip = 2 * one_way + 1
        cost = 0.10 + 0.012 * span + self.channel.rule.uptake_cost
        durations = (roundtrip, *times[1:3])
        expected_costs = (cost, *costs[1:3])
        if self.physiology.steer:
            durations += (roundtrip + 1,)
            expected_costs += (cost,)
        return energy, floor, durations, expected_costs

    def evidence_delivery_probability(self, probe: int, site: int, witness: int) -> float:
        if probe in (1, 2) or not self.can_release_between(site, witness):
            return super().evidence_delivery_probability(probe, site, witness)
        # A remote probe needs an accepted request and a separate accepted reply.
        encounter = self.channel.encounter_probability(self.network.distance(site, witness))
        return 0.85 * encounter * encounter

    @property
    def energy_in_transit(self) -> float:
        return super().energy_in_transit + self.channel.in_transit_energy
