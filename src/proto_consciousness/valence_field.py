"""Diffusive valence field and tissue-scale modulation (Levin stress sharing + g).

Connects the Stage A-D modulatory vector ``g = (w_intero, w_contact, w_message,
eta, H, tau)`` and urgency/deterioration dynamics from ``modulation.py`` into
the 512/1024-cell ``SheetTissue``.

Each cell computes its local homeostatic urgency ``D_local`` from its reserve
margin and inlet drop, then blends it with neighbors via a tunable gap-junction
conductance ``stress_coupling`` (lambda):

    D_eff[i](t) = (1 - lambda) * D_local[i](t) + lambda * neighbor_drive(i, t - 1)

Because a cell's modulatory state ``g[i]`` responds to ``D_eff[i]`` rather than
purely local reserve, cells cannot fully distinguish self-stress from neighbor
stress. Setting ``stress_coupling = 0.0`` isolates cells into a selfish control
while preserving identical energy accounting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean

import numpy as np

from .contract import (
    DELTA_D_SCALE,
    DETERIORATION_KEEP,
    ETA,
    G_MAX,
    G_MIN,
    G_REST,
    H_GAIN,
    H_PLAN,
    KAPPA,
    TAU,
    W_CONTACT,
    W_INTERO,
    W_MESSAGE,
    planning_depth,
)
from .front_study import (
    ANNOUNCED_LOAD,
    EXERCISE_LOAD,
    STRESS_TICKS,
    Front,
    SheetNetwork,
    SheetTissue,
    affected_sites,
    sheet_links,
)
from .tissue import (
    DONOR_FLOOR,
    GIFT_COST,
    MAX_GIFT,
    NODE_ALARM,
    PREPARE_COST,
    Metabolism,
    PendingGift,
    Physiology,
)
from .vesicles import IntakeRule, VesicleChannel

DEFAULT_STRESS_COUPLING = 0.45
VALENCE_PREPARE_THRESHOLD = 0.22
VALENCE_DONOR_RELIEF = 0.25
INLET_URGENCY = 0.55


def _local_urgency(reserves: np.ndarray, stressed_mask: np.ndarray) -> np.ndarray:
    """Map reserve margin and active inlet drop to a bounded urgency D in [0, 1]."""
    margin = (reserves - NODE_ALARM) / max(NODE_ALARM, 1e-6)
    reserve_u = 1.0 / (1.0 + np.exp(4.0 * margin))
    inlet_u = np.where(stressed_mask, INLET_URGENCY, 0.0)
    return np.clip(reserve_u + inlet_u, 0.0, 1.0)


@dataclass
class ValenceTissue(SheetTissue):
    """SheetTissue augmented with a diffusive urgency field and per-cell g."""

    stress_coupling: float = DEFAULT_STRESS_COUPLING
    valence_modulation: bool = True
    raise_gift_targets: bool = True
    forecast_preparation: bool = True
    guard_gift_transfers: bool = True
    d_local: np.ndarray = field(init=False)
    d_eff: np.ndarray = field(init=False)
    d_prev: np.ndarray = field(init=False)
    deterioration: np.ndarray = field(init=False)
    g: np.ndarray = field(init=False)
    distal_shares: int = field(default=0, init=False)
    valence_preparations: int = field(default=0, init=False)
    _neighbor_indices: np.ndarray = field(init=False, repr=False)
    _neighbor_counts: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.stress_coupling <= 0.95:
            raise ValueError("stress_coupling must lie in [0.0, 0.95]")
        super().__post_init__()
        n = self.network.size
        self.d_local = np.zeros(n, dtype=float)
        self.d_eff = np.zeros(n, dtype=float)
        self.d_prev = np.zeros(n, dtype=float)
        self.deterioration = np.zeros(n, dtype=float)
        self.g = np.tile(G_REST.astype(float), (n, 1))
        width = max(1, max(map(len, self.baseline_contacts)))
        self._neighbor_indices = np.full((n, width), n, dtype=int)
        self._neighbor_counts = np.ones(n, dtype=int)
        for node, contacts in enumerate(self.baseline_contacts):
            self._neighbor_indices[node, :len(contacts)] = contacts
            self._neighbor_counts[node] = max(1, len(contacts))

    def _update_valence_and_g(self) -> None:
        n = self.network.size
        reserves = np.asarray(self.node_reserves, dtype=float)
        stressed_mask = np.zeros(n, dtype=bool)
        if self.stressed:
            stressed_mask[list(self.stressed)] = True
        self.d_local = _local_urgency(reserves, stressed_mask)
        if self.network.failed is not None:
            self.d_local[self.network.failed] = 0.0

        # Diffusive stress sharing across local contacts (Levin's cognitive glue).
        lam = self.stress_coupling
        if lam > 0.0:
            # Disconnected and padded contacts contribute no urgency.
            previous = np.append(self.d_eff, 0.0)
            values = previous[self._neighbor_indices]
            neighbor_drive = 0.5 * (values.sum(axis=1) / self._neighbor_counts + values.max(axis=1))
            new_d = np.maximum(self.d_local, (1.0 - lam) * self.d_local + lam * neighbor_drive)
        else:
            new_d = self.d_local.copy()

        if self.network.failed is not None:
            new_d[self.network.failed] = 0.0

        delta_d = new_d - self.d_prev
        self.d_prev = new_d.copy()
        self.d_eff = new_d

        # Vectorized equivalent of modulation.advance_deterioration + update_g.
        raw = np.clip(delta_d / DELTA_D_SCALE, -1.0, 1.0)
        pos_target = np.maximum(self.deterioration, raw)
        self.deterioration = np.where(
            raw > 0.0,
            DETERIORATION_KEEP * self.deterioration + (1.0 - DETERIORATION_KEEP) * pos_target,
            np.where(raw < 0.0, DETERIORATION_KEEP * self.deterioration, self.deterioration),
        )
        self.deterioration = np.clip(self.deterioration, 0.0, 1.0)

        if not self.valence_modulation:
            return

        # Combine sustained deterioration and immediate shared urgency.
        drive = np.clip(np.maximum(self.deterioration, self.d_eff), 0.0, 1.0)
        target = np.tile(G_REST.astype(float), (n, 1))
        target[:, W_INTERO] = np.clip(0.85 + 0.15 * self.d_local, G_MIN[W_INTERO], G_MAX[W_INTERO])
        target[:, W_CONTACT] = np.clip(0.75 + 0.25 * drive, G_MIN[W_CONTACT], G_MAX[W_CONTACT])
        target[:, W_MESSAGE] = np.clip(0.70 + 0.30 * drive, G_MIN[W_MESSAGE], G_MAX[W_MESSAGE])
        target[:, ETA] = np.clip(G_REST[ETA] + 0.55 * drive, G_MIN[ETA], G_MAX[ETA])
        target[:, H_PLAN] = np.clip(G_REST[H_PLAN] + H_GAIN * drive, G_MIN[H_PLAN], G_MAX[H_PLAN])
        target[:, TAU] = np.clip(G_REST[TAU] + 0.60 * np.abs(delta_d), G_MIN[TAU], G_MAX[TAU])
        self.g = np.clip(self.g + KAPPA * (target - self.g), G_MIN, G_MAX)

    def gift_goal(self, node: int) -> float:
        base = super().gift_goal(node)
        if not self.valence_modulation or not self.raise_gift_targets:
            return base
        # Shared urgency raises reserve target before the front hits this cell.
        urgency_boost = 0.85 * float(self.d_eff[node])
        return min(base + urgency_boost, NODE_ALARM + ANNOUNCED_LOAD)

    def _request_gifts(self) -> None:
        if not self.physiology.share:
            return
        if not self.valence_modulation:
            super()._request_gifts()
            return
        snapshot = self.node_reserves.copy()
        available = snapshot.copy()
        for recipient, contacts in enumerate(self.baseline_contacts):
            if recipient == self.network.failed:
                continue
            goal = self.gift_goal(recipient)
            requested = goal - snapshot[recipient]
            if requested < 0.10:
                continue
            recip_d = float(self.d_eff[recipient])
            # A raised target alone is a request for energy. A paid
            # preparation can waive the usual reserve advantage.
            allow_small_reserve_gap = recipient in self.prepared if self.guard_gift_transfers else goal > 1.25
            for donor in contacts:
                donor_d = float(self.d_eff[donor])
                # Donors sharing urgency tolerate a slightly lower personal cushion
                # to rescue a distressed neighbor (strictly above NODE_ALARM).
                floor = max(
                    NODE_ALARM + 0.05,
                    DONOR_FLOOR - VALENCE_DONOR_RELIEF * max(donor_d, recip_d),
                )
                if snapshot[donor] <= snapshot[recipient] + 0.15 and not allow_small_reserve_gap:
                    continue
                room = available[donor] - floor - GIFT_COST
                amount = min(requested, room, MAX_GIFT)
                if amount <= 0:
                    continue
                available[donor] -= amount + GIFT_COST
                self.node_reserves[donor] -= amount
                self.active_energy += self._debit_node(donor, GIFT_COST)
                self.pending.append(PendingGift(donor, recipient, amount))
                if donor not in self.stressed and recipient in self.stressed:
                    self.distal_shares += 1
                requested -= amount

    def advance(self, *, conserving: bool = False) -> None:
        self._update_valence_and_g()
        if self.valence_modulation and self.stress_coupling > 0.0:
            # Cells that feel diffused urgency from a nearby approaching front
            # can proactively prepare before their own inlet drops.
            for node in range(self.network.size):
                if (
                    node != self.network.failed
                    and node not in self.prepared
                    and node not in self.stressed
                    and self.d_eff[node] >= VALENCE_PREPARE_THRESHOLD
                    and self.g[node, H_PLAN] > G_REST[H_PLAN] + 0.10
                    and self.node_reserves[node] >= NODE_ALARM + PREPARE_COST + 0.15
                ):
                    if self.forecast_preparation:
                        # Convert the excess over local urgency into a bounded
                        # estimate of the incoming front's additional load.
                        exposure = (self.d_eff[node] - self.d_local[node]) / (self.stress_coupling * INLET_URGENCY)
                        load = ANNOUNCED_LOAD * min(1.0, max(0.0, exposure))
                        prepared = self.prepare(node, load, planning_depth(self.g[node]))
                    else:
                        prepared = self.pay_at(node, PREPARE_COST)
                        if prepared:
                            self.prepared.add(node)
                    self.valence_preparations += int(prepared)
        super().advance(conserving=conserving)

    def apply_covert_precision(self, patch: int, weight_boost: float, eta_boost: float) -> None:
        """Apply top-down covert action (Ramstead inner screen) to a sheet patch."""
        half = self.network.size // 2
        sl = slice(0, half) if patch == 0 else slice(half, self.network.size)
        self.g[sl, W_MESSAGE] = np.clip(
            self.g[sl, W_MESSAGE] + weight_boost, G_MIN[W_MESSAGE], G_MAX[W_MESSAGE]
        )
        self.g[sl, W_CONTACT] = np.clip(
            self.g[sl, W_CONTACT] + 0.5 * weight_boost, G_MIN[W_CONTACT], G_MAX[W_CONTACT]
        )
        self.g[sl, ETA] = np.clip(self.g[sl, ETA] + eta_boost, G_MIN[ETA], G_MAX[ETA])


def run_stress_sharing_comparison(size: int = 512, seeds: int = 4) -> dict:
    """Compare selfish cells (lambda=0) against shared-valence tissue (lambda=0.45)."""
    arms = {
        "selfish_cells": (0.0, False),
        "local_modulation_only": (0.0, True),
        "shared_valence": (DEFAULT_STRESS_COUPLING, True),
    }
    summary = {}
    for arm_name, (lam, mod) in arms.items():
        distressed_fracs = []
        distal_counts = []
        valence_preps = []
        unserved_fracs = []
        max_err = 0.0
        for seed in range(seeds):
            center = size // 2 + 32 * 3 + 10 + (seed % 8)
            front = Front(center, center - 4 * 32, radius=4, span=4, lead=8, seed=seed, occurs=True)
            body = ValenceTissue(
                SheetNetwork(size, sheet_links(size)),
                1,
                False,
                physiology=Physiology(metabolism=Metabolism()),
                site=front.center,
                witness=front.source,
                channel=VesicleChannel(seed),
                intake=IntakeRule(),
                stress_coupling=lam,
                valence_modulation=mod,
            )
            sites = affected_sites(size, front)
            end = max(sites.values()) + STRESS_TICKS
            distressed = set()
            unserved = 0.0
            demand = 0.0
            for tick in range(1, end + 1):
                body.stressed = {
                    node for node, onset in sites.items() if onset <= tick < onset + STRESS_TICKS
                }
                for node in tuple(body.prepared):
                    if node in sites and tick >= sites[node] + STRESS_TICKS:
                        body.prepared.discard(node)
                for node in sorted(body.stressed):
                    demand += EXERCISE_LOAD
                    unserved += body.apply_load(node, EXERCISE_LOAD)
                    if node not in body.prepared and body.node_reserves[node] <= NODE_ALARM + 0.4:
                        if body.pay_at(node, PREPARE_COST):
                            body.prepared.add(node)
                body.advance()
                distressed.update(
                    node for node in body.stressed if body.node_reserves[node] < NODE_ALARM
                )
            distressed_fracs.append(len(distressed) / len(sites))
            distal_counts.append(body.distal_shares)
            valence_preps.append(body.valence_preparations)
            unserved_fracs.append(unserved / max(demand, 1e-9))
            max_err = max(max_err, body.energy_error)
        summary[arm_name] = {
            "fraction_exposed_distressed": mean(distressed_fracs),
            "mean_distal_shares": mean(distal_counts),
            "mean_valence_preparations": mean(valence_preps),
            "fraction_work_unserved": mean(unserved_fracs),
            "max_energy_error": max_err,
        }
    return {"size": size, "seeds": seeds, "arms": summary}
