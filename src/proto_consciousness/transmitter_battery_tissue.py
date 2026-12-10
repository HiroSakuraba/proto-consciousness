"""Local changes to transmitter release, clearance, and contact growth."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .transmitter_battery_core import CUTOVER, WINDOW, World, noise_field, transport
from .transmitter_study import RELEASE_COST


@dataclass(frozen=True)
class Intervention:
    mode: str = "none"
    pair: tuple[int, ...] = ()


@dataclass(frozen=True)
class Medium:
    cue: np.ndarray
    charge: np.ndarray
    emitted: np.ndarray
    clearance: np.ndarray
    traits: np.ndarray


def plastic_medium(world: World, *, rule: str = "release", intervention: Intervention = Intervention(),
                   switching_cost: float = 0.0, uniform_clearance: np.ndarray | None = None,
                   initial_trait: float = 0.5) -> Medium:
    """Every cell uses the same local rule. Interventions begin at cutover."""
    noise, keep = noise_field(world, "burst" if rule == "clear" else "extra", 0.13)
    if rule == "clear":
        # Place persistent interference in part of the sheet. Cells see only
        # their local concentration.
        noise *= (world.coords[:, 1] == 0)
        noise += 0.05 * (world.coords[:, 1] == 0)
    field = np.zeros(world.n)
    trait = np.full(world.n, initial_trait)
    prior = np.zeros(world.n)
    cue, release, clearance, charge, traits = (np.zeros_like(world.inlet) for _ in range(5))
    starts = world.starts
    killed = np.ones(world.n, dtype=bool)
    selected = list(intervention.pair)
    for t, original_links in enumerate(world.links):
        active = t >= CUTOVER
        if t == CUTOVER and intervention.mode == "swap":
            trait[selected] = trait[selected[::-1]]
        if active and intervention.mode == "kill":
            killed[selected] = False
            field[~killed] = 0.0
        links = original_links & killed[:, None] & killed
        field = (transport(field, links) + noise[t]) * killed
        level = field / (0.10 + field)
        if rule == "suppress":
            desired = np.clip(1.6 * starts[t] - 0.7 * prior, -1.0, 1.0)
        elif rule == "clear":
            desired = np.clip(level * ~starts[t], 0.0, 1.0)
        else:
            desired = np.clip(0.78 * trait + 1.4 * starts[t] - 0.12 * prior, 0.0, 1.0)
        change = 0.09 * (desired - trait)
        if switching_cost:
            change *= abs(desired - trait) > switching_cost
        if intervention.mode == "uniform" or (active and intervention.mode == "freeze"):
            change[:] = 0.0
        available = world.inlet[t] * killed
        upkeep = np.minimum(switching_cost * abs(change), available * 0.15)
        trait += change * killed
        local = trait.copy()
        if active and intervention.mode == "block_negative":
            local = np.maximum(local, 0.0)
        gain = 0.40 + 1.6 * np.maximum(local, 0.0)
        amount = gain * starts[t] + 0.18 * np.maximum(local, 0.0) * level
        if active and intervention.mode == "mute":
            amount[selected] = 0.0
        release[t] = np.minimum(available * 0.38 / RELEASE_COST, amount) * keep[t]
        if rule == "clear":
            spending = np.minimum(available * 0.20, 0.013 * gain * level)
            if active and intervention.mode == "clear_block":
                spending[selected] = 0.0
            if uniform_clearance is not None:
                spending = uniform_clearance[t] * available / max(float(available.sum()), 1e-12)
            field = np.maximum(0, field - spending / 0.024)
            clearance[t] = spending
            level = field / (0.10 + field)
        cue[t] = level if rule != "suppress" else np.clip(level * (1.0 + local), 0, 1)
        charge[t] = upkeep + release[t] * RELEASE_COST + clearance[t]
        field += release[t]
        prior = level
        traits[t] = trait
    return Medium(cue, charge, release, clearance, traits)


def select_pair(world: World, medium: Medium, *, metric: str = "release") -> tuple[int, int]:
    early = slice(0, CUTOVER)
    support = medium.emitted if metric == "release" else medium.clearance
    contribution = support[early].sum(axis=0)
    high = int(contribution.argmax())
    exposure = world.starts[early].sum(axis=0)
    degree = world.links[0].sum(axis=1)
    candidates = [i for i in range(world.n) if i != high]
    # Match initial degree and exposure where possible. Break ties by
    # selecting a lower contributor based only on training observations.
    low = min(candidates, key=lambda i: (abs(degree[i] - degree[high]),
                                        abs(exposure[i] - exposure[high]), contribution[i]))
    return high, low


def grow_links(world: World, *, schedule: list[tuple[int, int, int, int]] | None = None,
               randomize: bool = False) -> tuple[World, np.ndarray, list[tuple[int, int, int, int]]]:
    """Scout equal-length contacts using recent endpoint advertisements."""
    links = world.links.copy()
    charge = np.zeros_like(world.inlet)
    distance = abs(world.coords[:, None] - world.coords).sum(axis=2)
    available_pairs = np.argwhere(np.triu(distance == 3))
    active: list[tuple[int, int, int, int]] = []
    starts = world.starts
    for start in range(CUTOVER, len(links), WINDOW // 2):
        recent = starts[start - WINDOW // 2:start].sum(axis=0)
        end = min(start + WINDOW // 2, len(links))
        if schedule is None:
            # Each cell sees only the recent advertisements of endpoints
            # within scouting range. Both must select the same contact.
            reach = distance == 3
            nominated = {}
            for i in range(world.n):
                candidates = np.flatnonzero(reach[i] & (recent[i] != recent))
                if candidates.size:
                    nominated[i] = max(candidates, key=lambda j: (abs(recent[i] - recent[j]), -int(j)))
            pairs = [(i, int(j)) for i, j in nominated.items() if i < j and nominated.get(j) == i]
        else:
            count = sum(row[0] == start for row in schedule)
            if not count:
                continue
            if randomize:
                rng = np.random.default_rng(int(world.random[start, 0] * 2**32))
                pairs = [tuple(map(int, pair)) for pair in
                         rng.choice(available_pairs, count, replace=False)]
            else:
                # Hold the slots to contacts first encountered in the
                # adaptive schedule and match the number of occupied slots.
                pairs = list(dict.fromkeys(row[2:] for row in schedule))[:count]
        for a, b in pairs:
            charge[start, [a, b]] += 0.018
            charge[start:end, [a, b]] += 0.0015
            links[start:end, a, b] = links[start:end, b, a] = True
            active.append((start, end, a, b))
    return replace(world, links=links), charge, active
