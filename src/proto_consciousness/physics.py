"""Energy and heat accounting.

Transfers are antisymmetric, ``F_ji = -F_ij``, and limited to stock that is
not already committed to basal cost, the chosen action, or an in-flight
reservation. Uptake is debited from a source account. Basal cost and action
cost are credited to a dissipated account. Delayed transfers sit in an
in-transit account so the books stay closed while energy is on the way.

Heat is a separate ledger. Neighbor exchange is antisymmetric. Dissipation
moves heat into a bath. Activity and an environmental leak create heat.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .contract import (
    BASAL_COST,
    DISSIPATION,
    E_MAX_VIABLE,
    E_MIN_VIABLE,
    HEAT_EXCHANGE,
    HEAT_FRACTION,
    MAX_UPTAKE,
    T_AMBIENT,
    T_MAX_VIABLE,
    T_MIN_VIABLE,
)


@dataclass
class TransferRequest:
    src: int
    dst: int
    amount: float
    tid: int
    delay: int = 0
    # If set, a delayed transfer is refunded this many ticks from departure
    # when that is earlier than arrival. None delivers at `delay`.
    expiry: int | None = None


@dataclass
class InFlight:
    tid: int
    src: int
    dst: int
    amount: float
    arrive_tick: int
    expiry_tick: int


@dataclass
class Ledger:
    """Closed energy books and a separate heat bath."""

    source: float
    dissipated: float = 0.0
    in_transit: float = 0.0
    heat_bath: float = 0.0
    honored_tids: set[int] = field(default_factory=set)
    flights: list[InFlight] = field(default_factory=list)
    # Last resolved flow matrix, F[j, i] is flow into j from i? We store
    # F[src, dst] = amount that left src toward dst (positive).
    last_flow: np.ndarray | None = None
    shortfall: float = 0.0

    def energy_total(self, reserves: np.ndarray) -> float:
        return float(np.sum(reserves) + self.source + self.dissipated + self.in_transit)

    def transfer_imbalance(self) -> float:
        if self.last_flow is None:
            return 0.0
        # Each accepted flow is stored once as last_flow[src, dst] = +amount
        # and last_flow[dst, src] = -amount. The sum of all entries is 0,
        # and the matrix is exactly antisymmetric.
        return float(np.sum(self.last_flow))


def antisymmetric_residual(flow: np.ndarray) -> float:
    """Max |F_ji + F_ij| plus |sum of all entries|."""
    if flow.size == 0:
        return 0.0
    pair = np.max(np.abs(flow + flow.T))
    return float(max(pair, abs(float(np.sum(flow)))))


def available_stock(energy: float, committed: float) -> float:
    return max(0.0, float(energy) - float(committed))


def resolve_transfers(
    energies: np.ndarray,
    committed: np.ndarray,
    requests: list[TransferRequest],
    *,
    honored: set[int] | None = None,
) -> tuple[np.ndarray, list[TransferRequest], np.ndarray]:
    """Scale simultaneous outflows to stock, conservatively and proportionally.

    Returns ``(net_incoming, accepted_requests, flow)`` where ``flow[src, dst]``
    is positive when energy leaves ``src`` toward ``dst``, ``flow`` is
    antisymmetric, and ``net_incoming`` sums to 0.
    """
    n = len(energies)
    honored = honored if honored is not None else set()
    grouped: dict[int, list[TransferRequest]] = {}
    for req in requests:
        if req.amount <= 0.0 or req.src == req.dst:
            continue
        if req.tid in honored:
            continue
        if not (0 <= req.src < n and 0 <= req.dst < n):
            continue
        grouped.setdefault(req.src, []).append(req)

    flow = np.zeros((n, n), dtype=float)
    accepted: list[TransferRequest] = []
    for src, reqs in grouped.items():
        stock = available_stock(energies[src], committed[src])
        demanded = float(sum(r.amount for r in reqs))
        if demanded <= 0.0 or stock <= 0.0:
            continue
        scale = min(1.0, stock / demanded)
        for req in reqs:
            amount = float(req.amount) * scale
            if amount <= 0.0:
                continue
            flow[src, req.dst] += amount
            flow[req.dst, src] -= amount
            accepted.append(
                TransferRequest(req.src, req.dst, amount, req.tid, req.delay, req.expiry)
            )
    # flow[src, dst] > 0 means energy leaves src toward dst, and flow is antisymmetric,
    # so the reserve change at i is minus the row sum.
    net_incoming = -flow.sum(axis=1)
    return net_incoming, accepted, flow


def viable(energy: float, heat: float) -> bool:
    return (
        E_MIN_VIABLE <= energy <= E_MAX_VIABLE
        and T_MIN_VIABLE <= heat <= T_MAX_VIABLE
    )


def heat_exchange_flows(
    temperatures: np.ndarray,
    edges: list[tuple[int, int]],
    conductance: float = HEAT_EXCHANGE,
) -> np.ndarray:
    """Antisymmetric heat flows from a temperature snapshot."""
    flows = np.zeros(len(temperatures), dtype=float)
    for i, j in edges:
        delta = conductance * (float(temperatures[i]) - float(temperatures[j]))
        flows[i] -= delta
        flows[j] += delta
    return flows


def step_heat(
    temperature: float,
    *,
    activity: float,
    leak: float,
    exchange_in: float,
    dissipation: float = DISSIPATION,
    ambient: float = T_AMBIENT,
    heat_fraction: float = HEAT_FRACTION,
) -> tuple[float, float]:
    """Advance heat. Returns ``(new_T, bath_gain)``.

    Activity and leak create heat. Exchange is applied from a precomputed
    antisymmetric flow. Dissipation then moves ``(T - ambient)`` into the bath.
    """
    t = float(temperature) + heat_fraction * float(activity) + float(leak) + float(exchange_in)
    bath = dissipation * (t - ambient)
    t = t - bath
    return t, bath


def debit(energy: float, amount: float) -> tuple[float, float, float]:
    """Spend up to the reserve. Returns ``(new_E, paid, shortfall)``."""
    amount = max(0.0, float(amount))
    paid = min(max(0.0, float(energy)), amount)
    return float(energy) - paid, paid, amount - paid


def take_up(energy: float, source: float, requested: float, cap: float = MAX_UPTAKE) -> tuple[float, float, float]:
    """Draw from the source into a unit. Returns ``(new_E, new_source, drawn)``."""
    drawn = max(0.0, min(float(requested), float(source), float(cap)))
    return float(energy) + drawn, float(source) - drawn, drawn


def monitor_urgency(
    energy: float,
    heat: float,
    heat_leak: float,
    horizon: int = 4,
    sharpness: float = 2.5,
) -> float:
    """Probability-shaped urgency under the default rest policy.

    Deterministic logistic of the worst predicted viability margin over
    ``horizon`` steps. This is the signal ``D``. It is not the hidden cause
    and it does not read another unit's state.
    """
    e = float(energy)
    t = float(heat)
    worst = 0.0
    for _ in range(horizon):
        spend = BASAL_COST + 0.10  # rest
        e = e - spend
        t, _bath = step_heat(t, activity=spend, leak=heat_leak, exchange_in=0.0)
        margin = min(e - E_MIN_VIABLE, E_MAX_VIABLE - e, T_MAX_VIABLE - t, t - T_MIN_VIABLE)
        pressure = 1.0 / (1.0 + np.exp(margin / sharpness))
        if pressure > worst:
            worst = pressure
    return float(worst)
