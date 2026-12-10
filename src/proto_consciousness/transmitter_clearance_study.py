"""Factorial test of paid transmitter uptake and local corroboration."""

from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import product
import json
from statistics import mean

import numpy as np

from .split_evidence_study import cluster_interval
from .transmitter_battery_core import (
    CUTOVER, READY, TICKS, WINDOW, World, features_for, fit_receivers, make_world, simulate, transport,
)
from .transmitter_study import RELEASE_COST

PROFILES = ("single_decoy", "multi_decoy", "electrical_noise", "axial")
ARMS = ("local", "passive", "uptake", "learn_passive", "learn_uptake",
        "one_port", "gate", "combined", "oracle", "duplicates")
UPTAKE_COST = 0.014
PORT_COST = 0.0005
HISTORY = 3


def arena(seed: int, profile: str) -> World:
    base = make_world(seed)
    rng = np.random.default_rng(seed ^ 0x5ECA)
    inlet = rng.uniform(0.47, 0.51, base.inlet.shape)
    first_direction = rng.integers(0, 2, size=2)
    for epoch in range(TICKS // WINDOW):
        direction = first_direction if epoch * WINDOW < CUTOVER else 1 - first_direction
        axes = np.abs(base.coords - direction * base.coords.max(axis=0))
        # Oblique fronts can give cells two staggered predecessor inputs.
        stages = 3 * axes[:, 0] + 2 * axes[:, 1] if profile != "axial" else 3 * axes[:, 0]
        start = epoch * WINDOW + int(rng.integers(2, 5))
        limit = int(stages.max()) if rng.random() < 0.6 else (3 if profile == "multi_decoy" else 0)
        for node in np.flatnonzero(stages <= limit):
            onset = start + stages[node]
            inlet[onset:onset + int(rng.integers(5, 8)), node] *= 0.11
    return replace(base, inlet=inlet)


def medium(world: World, profile: str, *, uptake: bool) -> dict:
    starts = world.starts
    emitted = 0.55 * starts
    ligand = np.zeros(world.n)
    previous = ligand.copy()
    field, clearing, port_cost = (np.zeros_like(world.inlet) for _ in range(3))
    memory = np.zeros((world.n, world.n), dtype=np.int8)
    ports = np.zeros_like(field, dtype=np.int8)
    for tick, links in enumerate(world.links):
        ligand = transport(ligand, links)
        if profile in ("electrical_noise", "multi_decoy"):
            ligand += 0.11 * (world.random[tick] < 0.12)
        raw = ligand.copy()
        if uptake:
            residue = (raw <= previous + 0.005) | (raw < 0.085)
            removed = np.minimum(0.65 * raw, 0.20 * world.inlet[tick] / UPTAKE_COST) * residue
            ligand -= removed
            clearing[tick] = UPTAKE_COST * removed
        previous = raw
        field[tick] = ligand / (0.10 + ligand)
        memory = np.maximum(memory - 1, 0)
        memory *= links
        if tick:
            # Only direct onset arrivals count, one recent vote per live port.
            heard = links & starts[tick - 1][None, :]
            memory[heard] = HISTORY
            port_cost[tick] = PORT_COST * heard.sum(axis=1)
        ports[tick] = (memory > 0).sum(axis=1)
        ligand += emitted[tick]
    assess = slice(CUTOVER, None)
    background = ~world.warning()[assess] & ~world.shortage[assess]
    return {"field": field, "ports": ports, "cost": emitted * RELEASE_COST + clearing,
            "port_cost": port_cost, "uptake_paid": float(clearing[assess].sum()),
            "background": float(field[assess][background].mean())}


def prepare(world: World, profile: str) -> dict:
    p = medium(world, profile, uptake=False)
    a = medium(world, profile, uptake=True)
    old, _ = fit_receivers(world, features_for(p["field"]))
    new, _ = fit_receivers(world, features_for(a["field"]))
    one = (p["ports"] >= 1) * p["field"]
    p_cost = p["cost"] + p["port_cost"]
    return {"local": (np.zeros_like(world.inlet), None), "oracle": (world.warning().astype(float), None),
            "passive": (p["field"], p["cost"]), "uptake": (a["field"], a["cost"]),
            "learn_passive": (old, p["cost"]), "learn_uptake": (new, a["cost"]),
            "one_port": (one, p_cost), "gate": ((p["ports"] >= 2) * p["field"], p_cost),
            "combined": ((a["ports"] >= 2) * a["field"], a["cost"] + a["port_cost"]),
            # One real arrival masquerades as two votes. The duplicate
            # does not change the physical signal or the measurement cost.
            "duplicates": (one, p_cost), "uptake_paid": a["uptake_paid"],
            "background_passive": p["background"], "background_uptake": a["background"]}


def trial(world: World, inputs: dict, arm: str, params: tuple[float, float]):
    field, cost = inputs[arm]
    threshold, reserve = params
    return simulate(world, field, threshold=threshold, reserve=reserve, charge=cost)


def calibrate(seeds: int) -> dict:
    bank = []
    for seed, profile in product(range(seeds), PROFILES):
        world = arena(seed, profile)
        bank.append((world, prepare(world, profile)))
    settings = {}
    for arm in ARMS[:-1]:
        if arm == "local":
            candidates = [(1.1, reserve) for reserve in (READY, 0.32, 0.55, 0.9)]
        elif arm == "oracle":
            candidates = [(0.5, READY), (0.5, 0.32)]
        else:
            candidates = list(product((0.05, 0.12, 0.25, 0.40, 0.65, 1.01), (READY, 0.32)))
        settings[arm] = max(candidates, key=lambda params: mean(
            trial(world, inputs, arm, params).score for world, inputs in bank))
    settings["duplicates"] = settings["gate"]
    return settings


def run_study(seeds: int = 16, tuning_seeds: int = 4) -> dict:
    if min(seeds, tuning_seeds) < 2:
        raise ValueError("use at least two seeds per split")
    settings = calibrate(tuning_seeds)
    metrics = ("score", "essential", "optional", "false", "hits", "signaling", "error")
    rows = []
    for seed, profile in product(range(47_000, 47_000 + seeds), PROFILES):
        world = arena(seed, profile)
        inputs = prepare(world, profile)
        arms = {}
        for arm in ARMS:
            result = trial(world, inputs, arm, settings[arm])
            arms[arm] = {metric: getattr(result, metric) for metric in metrics}
        window = slice(CUTOVER, None)
        healthy = ~world.shortage[window]
        warning = world.warning()[window][healthy]
        brier = {arm: float(((inputs[arm][0][window][healthy] - warning)**2).mean())
                 for arm in ("learn_passive", "learn_uptake")}
        rows.append({"seed": seed, "profile": profile, "arms": arms, "brier": brier,
                     **{k: inputs[k] for k in ("uptake_paid", "background_passive", "background_uptake")}})
    comparisons = {}
    pairs = (("oracle", "local"), ("uptake", "passive"), ("learn_uptake", "learn_passive"),
             ("gate", "one_port"), ("gate", "duplicates"), ("combined", "gate"),
             ("combined", "local"), ("combined", "passive"), ("one_port", "local"), ("one_port", "passive"))
    for a, b in pairs:
        comparisons[f"{a}_vs_{b}"] = {}
        for metric in ("score", "essential", "false", "hits"):
            delta = [mean(r["arms"][a][metric] - r["arms"][b][metric] for r in rows if r["seed"] == seed)
                     for seed in range(47_000, 47_000 + seeds)]
            comparisons[f"{a}_vs_{b}"][metric] = {"mean": mean(delta), "interval_95": cluster_interval(delta)}
    return {"seeds": seeds, "tuning_seeds": tuning_seeds, "profiles": PROFILES, "settings": settings,
            "comparisons": comparisons, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--tuning-seeds", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run_study(args.seeds, args.tuning_seeds), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
