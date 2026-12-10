"""Test recovery of inhibitory shunting after large chemical transients."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
import json
from statistics import mean

import numpy as np

from .split_evidence_study import cluster_interval
from .transmitter_battery_core import CUTOVER, READY, make_world, simulate, transport
from .transmitter_study import RELEASE_COST

PROFILES = ("clean", "reversed", "drop", "background", "extra", "burst")
KINETICS = ("linear", "capped", "fast_capped")
ARMS = ("local", "passive", "spatial_only", *(f"{k}_{c}" for k, c in product(KINETICS, ("zero", "low"))))
DELAYS = tuple(range(1, 11))
ACTIVE_HIT_TARGET = 15.0
LIGAND_RELEASE = 0.55
CLEARANCE_COST = 0.014
MARGIN = 0.25


@dataclass(frozen=True)
class Channel:
    kinetics: str
    clearance: float
    spatial: bool


@dataclass
class State:
    field: np.ndarray
    inhib: np.ndarray

    @classmethod
    def empty(cls, cells: int) -> State:
        return cls(np.zeros(cells), np.zeros(cells))

    def advance(self, links: np.ndarray, noise: np.ndarray, release: np.ndarray,
                inlet: np.ndarray, channel: Channel) -> tuple[np.ndarray, np.ndarray]:
        ligand = transport(self.field, links) + noise
        cleared = np.minimum(channel.clearance * ligand, 0.15 * inlet / CLEARANCE_COST)
        ligand -= cleared
        neighbors = np.maximum(links.sum(axis=1), 1)
        neighbor_mean = (links @ ligand) / neighbors
        agreeing = (links @ (ligand > 0.03).astype(np.int8)) >= 2
        spatial = agreeing & (ligand <= 3.5 * neighbor_mean)
        if channel.kinetics != "off":
            # A large transient drives suppression even if it is spatially
            # coherent. The separate spatial check rejects isolated outliers.
            drive = np.maximum(ligand - 0.11, 0.0) + 0.5 * np.where(spatial, 0.0, ligand)
            if channel.kinetics == "linear":
                increment = 0.90 * drive
            else:
                increment = 0.30 * drive / (0.18 + drive)
            retention = 0.43 if channel.kinetics == "fast_capped" else 0.76
            self.inhib = retention * self.inhib + increment
        response = ligand / (0.10 + ligand) / (1.0 + 4.0 * self.inhib)
        if channel.spatial:
            response *= spatial
        self.field = ligand + release
        spend = CLEARANCE_COST * cleared + RELEASE_COST * release
        return response, spend


def variant(name: str) -> Channel:
    if name == "passive":
        return Channel("off", 0, False)
    if name == "spatial_only":
        return Channel("off", 0, True)
    kinetics, clearance = name.rsplit("_", maxsplit=1)
    return Channel(kinetics, 0.08 if clearance == "low" else 0.0, True)


def interference(world, profile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = world.random
    noise = np.zeros_like(values)
    releases = LIGAND_RELEASE * world.starts
    arriving = releases.copy()
    if profile == "drop":
        arriving *= values >= 0.25
    elif profile == "extra":
        noise = 0.70 * (values < 0.035).astype(float)
    elif profile == "burst":
        is_burst = values[:, :1] < 0.025
        noise = np.broadcast_to(1.40 * is_burst, values.shape)
    elif profile == "background":
        noise = np.full_like(values, 0.06)
    return noise, arriving, releases


def readout(world, profile: str, channel: Channel) -> tuple[np.ndarray, np.ndarray]:
    noise, arriving, intended = interference(world, profile)
    cues, costs = (np.zeros_like(world.inlet) for _ in range(2))
    state = State.empty(world.n)
    for t, links in enumerate(world.links):
        cues[t], costs[t] = state.advance(links, noise[t], arriving[t], world.inlet[t], channel)
    # A dropped pulse is already paid for by the sender.
    costs += RELEASE_COST * (intended - arriving)
    return cues, costs


def bank(seed: int, profile: str):
    world = make_world(seed, reverse=profile == "reversed")
    inputs = {"local": (np.zeros_like(world.inlet), None), "oracle": (world.warning(), None)}
    for arm in ARMS[1:]:
        inputs[arm] = readout(world, profile, variant(arm))
    return world, inputs


def assess(world, inputs, arm, settings):
    cue, charge = inputs[arm]
    reserve, threshold = settings
    return simulate(world, cue, reserve=reserve, threshold=threshold, charge=charge)


def mechanism_probe(channel: Channel, seed: int, *, coherent: bool, delay: int) -> dict:
    """Four clones identify the extra response to the same physical pulse."""
    world = make_world(seed)
    links = world.links[0]
    target_column = 1 if world.random[0, 0] < 0.5 else 2
    focus = int(np.flatnonzero((world.coords[:, 0] == target_column)
                               & (world.coords[:, 1] == (2 + seed % 2)))[0])
    sources = world.coords[:, 0] == target_column - 1
    burst = np.zeros(world.n)
    burst[:] = 1.40 if coherent else 0.0
    burst[focus] = 1.40
    pulse = sources * LIGAND_RELEASE
    zeros = np.zeros_like(burst)
    inlet = np.full(world.n, 0.49)
    states = [State.empty(world.n) for _ in range(4)]
    # Both pulsed arms emit at the end of the same tick, so the receiver
    # has its first physical arrival exactly delay ticks after interference.
    for t in range(delay + 1):
        responses = []
        for state, (noise_enabled, pulse_enabled) in zip(states, product((False, True), repeat=2), strict=True):
            noise = burst if t == 0 and noise_enabled else zeros
            release = pulse if t == delay - 1 and pulse_enabled else zeros
            cue, _ = state.advance(links, noise, release, inlet, channel)
            responses.append(float(cue[focus]))
    quiet, clean, noise_only, both = responses
    return {"clean_increment": clean - quiet, "burst_increment": both - noise_only,
            "noise_only": noise_only, "inhibition_after_burst": float(states[2].inhib[focus])}


def recovery_probes(seeds: range) -> dict:
    result = {}
    for name in ARMS[1:]:
        categories = {}
        for coherent in (False, True):
            measures = []
            for delay in DELAYS:
                rows = [mechanism_probe(variant(name), seed, coherent=coherent, delay=delay)
                        for seed in seeds]
                row = {key: mean(item[key] for item in rows) for key in rows[0]}
                row["delay"] = delay
                measures.append(row)
            # Require recovery at this delay and all longer sampled delays.
            # A still-bright noise-only trace is not counted as recovery.
            first = next((m["delay"] for i, m in enumerate(measures)
                          if all(x["clean_increment"] > 0
                                 and x["burst_increment"] >= 0.8 * x["clean_increment"]
                                 and x["noise_only"] <= 0.2 * x["clean_increment"] for x in measures[i:])), None)
            categories["coherent" if coherent else "isolated"] = {"recovery_tick": first, "measurements": measures}
        result[name] = categories
    return result


def study(seeds: int = 16, tuning_seeds: int = 4) -> dict:
    if min(seeds, tuning_seeds) < 2:
        raise ValueError("use at least two seeds per split")
    tuning = [bank(s, p) for s, p in product(range(tuning_seeds), PROFILES)]
    settings = {}
    active_settings = {}
    for arm in ARMS:
        candidates = (product((READY, 0.32, 0.55, 0.90), (1.01,)) if arm == "local" else
                      product((READY, 0.32), (0.05, 0.10, 0.15, 0.24, 0.32, 0.45, 0.65, 1.01)))
        ranking = []
        for choice in candidates:
            outcomes = [assess(world, inputs, arm, choice) for world, inputs in tuning]
            ranking.append((choice, mean(x.score for x in outcomes), mean(x.hits for x in outcomes)))
        settings[arm] = max(ranking, key=lambda row: row[1])[0]
        if arm != "local":
            # Use a finer grid and the same reserve in all active arms so the
            # comparison isolates warning selectivity at similar sensitivity.
            cue_rows = [(world, inputs[arm][0]) for world, inputs in tuning]
            signals = np.stack([cue[CUTOVER:] for _, cue in cue_rows])
            valid = np.stack([world.warning()[CUTOVER:] for world, _ in cue_rows])
            elevated = signals[valid]
            grid = np.unique(np.r_[np.linspace(0.001, 0.95, 150), elevated[elevated > 0]])
            ordered = np.sort(elevated)
            hits = (len(ordered) - np.searchsorted(ordered, grid)) / len(cue_rows)
            index = int(np.argmin(abs(hits - ACTIVE_HIT_TARGET)))
            active_settings[arm] = (READY, float(grid[index]))
    settings["oracle"] = (READY, 0.5)
    heldout = range(53_000, 53_000 + seeds)
    rows = []
    metrics = ("score", "essential", "false", "hits", "signaling", "error")
    for seed, profile in product(heldout, PROFILES):
        world, inputs = bank(seed, profile)
        output = {arm: assess(world, inputs, arm, choice) for arm, choice in settings.items()}
        active = {arm: assess(world, inputs, arm, choice) for arm, choice in active_settings.items()}
        collect = lambda group: {arm: {k: getattr(outcome, k) for k in metrics}
                                 for arm, outcome in group.items()}
        rows.append({"seed": seed, "profile": profile, "arms": collect(output), "active": collect(active)})

    def compare(a, b, metric, profile=None):
        subset = rows if profile is None else [row for row in rows if row["profile"] == profile]
        grouped = {}
        for row in subset:
            arms = row["arms"]
            grouped.setdefault(row["seed"], []).append(arms[a][metric] - arms[b][metric])
        deltas = list(map(mean, grouped.values()))
        return {"mean": mean(deltas), "interval_95": cluster_interval(deltas)}

    contrasts = tuple((arm, "local") for arm in ARMS[1:]) + tuple(
        (f"{a}_{c}", f"{b}_{c}") for (a, b), c in product(
            (("capped", "linear"), ("fast_capped", "capped")), ("zero", "low")))
    contrasts += tuple((f"{k}_low", f"{k}_zero") for k in KINETICS) + (("oracle", "local"),)
    comparisons = {f"{a}_vs_{b}": {m: compare(a, b, m) for m in ("score", "essential", "false", "hits")}
                   for a, b in contrasts}
    by_profile = {p: {arm: {m: compare(arm, "local", m, p) for m in ("score", "essential", "false", "hits")}
                      for arm in ARMS[1:]} for p in PROFILES}
    return {"study": "inhibitory_recovery", "seeds": seeds, "tuning_seeds": tuning_seeds, "profiles": PROFILES,
            "settings": settings, "active_settings": active_settings, "active_hit_target": ACTIVE_HIT_TARGET,
            "score_margin": MARGIN, "comparisons": comparisons, "by_profile": by_profile,
            "recovery": recovery_probes(heldout), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--tuning-seeds", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(study(args.seeds, args.tuning_seeds), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
