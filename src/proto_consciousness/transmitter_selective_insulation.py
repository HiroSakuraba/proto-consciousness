"""Compare sparse and blanket one-hop insulation with a fixed-wiring cost replay."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
import json
from statistics import mean

import numpy as np

from .split_evidence_study import cluster_interval
from .transmitter_battery_core import CUTOVER, READY, TICKS, WINDOW, make_world, simulate
from .transmitter_inhibition_study import Channel, PROFILES, State, interference
from .transmitter_study import RELEASE_COST

POLICIES = ("local", "uninsulated", "directed_bare", "blanket", "fixed", "random", "predictive")
SPARSE = ("fixed", "random", "predictive")
PRICED = ("blanket", *SPARSE)
UPKEEP = 0.0004
SCOUT_COST = 0.0005
SPARSE_SLOTS = 8
CHANGE_COST = 0.003
DIRECT_SHARE = 0.65
HORIZON = 5
START = 2 * WINDOW
PROMOTION_MARGIN = 0.25
SCALES = (0.0, 0.25, 0.50, 1.0, 2.0)


@dataclass(frozen=True)
class Wiring:
    active: np.ndarray
    probe_cost: np.ndarray
    switching_cost: np.ndarray
    changes: int

    def cost(self, rate: float) -> np.ndarray:
        return self.active.sum(axis=2) * rate + self.probe_cost + self.switching_cost


def wire(world, sent: np.ndarray, policy: str, seed: int) -> Wiring:
    """Each sparse receiver can recruit one adjacent source using local history."""
    rng = np.random.default_rng(seed ^ 0x46EE)
    n = world.n
    active = np.zeros_like(world.links)
    probes = np.zeros_like(world.inlet)
    changes = np.zeros_like(probes)
    switches = 0
    if policy in ("local", "uninsulated"):
        return Wiring(active, probes, changes, switches)
    if policy == "blanket":
        active[START:] = world.links[START:]
        changes[START] = CHANGE_COST * active[START].sum(axis=1)
        return Wiring(active, probes, changes, switches)
    if policy not in SPARSE:
        raise ValueError(policy)

    # All sparse arms have the same sites and socket counts.
    sockets = sorted(rng.choice(n, SPARSE_SLOTS, replace=False))
    preference = rng.random((n, n))
    by_site = np.full(n, -1)
    evidence = np.zeros((n, n))
    starts = world.starts
    observed = (sent > 0)[:, None, :] & world.links
    # Candidate pulse observations use a paid, one-tick local probe.
    arrivals = np.zeros_like(observed)
    arrivals[1:] = observed[:-1] & world.links[1:]
    for tick in range(TICKS):
        if policy == "predictive":
            probes[tick, sockets] = SCOUT_COST * arrivals[tick, sockets].sum(axis=1)
            first = tick - HORIZON
            if first >= 1:
                # Update only after the entire outcome window has elapsed.
                useful = starts[first + 1:tick + 1].any(axis=0)
                evidence *= 0.997
                evidence += arrivals[first] * np.where(useful, 1.0, -1.25)[:, None]
        if tick < START:
            continue
        for receiver in sockets:
            prior = int(by_site[receiver])
            linked = prior >= 0 and world.links[tick, receiver, prior]
            revise = not linked or (policy == "predictive" and tick % (WINDOW // 2) == 0)
            if revise:
                neighbors = np.flatnonzero(world.links[tick, receiver])
                if not neighbors.size:
                    continue
                if policy == "fixed":
                    upstream = world.coords[neighbors, 0] < world.coords[receiver, 0]
                    ranking = upstream.astype(float) + 0.1 * preference[receiver, neighbors]
                elif policy == "random":
                    ranking = preference[receiver, neighbors]
                else:
                    ranking = evidence[receiver, neighbors] + 0.001 * preference[receiver, neighbors]
                winner = int(neighbors[ranking.argmax()])
                if linked and policy == "predictive" and evidence[receiver, winner] - evidence[receiver, prior] < 0.24:
                    winner = prior
                if winner != prior:
                    by_site[receiver] = winner
                    changes[tick, receiver] = CHANGE_COST
                    switches += int(prior >= 0)
            active[tick, receiver, by_site[receiver]] = True
    return Wiring(active, probes, changes, switches)


def emissions(world, profile):
    noise, true_arrivals, intended = interference(world, profile)
    # Strong nearby interference can create a false source pulse too.
    spikes = noise >= 0.65
    previous = np.vstack((np.zeros_like(spikes[:1]), spikes[:-1]))
    false = 0.35 * (spikes & ~previous & ~world.starts)
    return noise, true_arrivals + false, intended + false


def readout(world, noise: np.ndarray, emission: np.ndarray, paid: np.ndarray, wiring: Wiring, *, delivered_fraction: float = 1.0):
    """Split each paid release between extracellular and protected paths."""
    channel = Channel("linear", 0.0, True)
    state = State.empty(world.n)
    cues = np.zeros_like(world.inlet)
    in_flight = np.zeros((world.n, world.n))
    for tick, links in enumerate(world.links):
        edges = wiring.active[tick]
        recipients = edges.sum(axis=0)
        directed = np.where(recipients > 0, DIRECT_SHARE * emission[tick], 0.0)
        extracellular = emission[tick] - directed
        # In-flight signals respect physical cuts while surviving reassignment.
        delivered = delivered_fraction * (in_flight * links).sum(axis=1)
        ambient, _ = state.advance(links, noise[tick], extracellular, world.inlet[tick], channel)
        # Both paths face the same inhibition. The spatial consistency
        # check applies to the ambient path.
        axon = delivered / (0.10 + delivered) / (1 + 4 * state.inhib)
        cues[tick] = np.maximum(ambient, axon)
        # Each source splits a single diverted amount over its outgoing links.
        in_flight = edges * directed[None, :] / np.maximum(recipients, 1)[None, :]
    return cues, RELEASE_COST * paid


def bank(seed: int, profile: str):
    world = make_world(seed, reverse=profile == "reversed")
    noise, sent, intended = emissions(world, profile)
    results = {}
    for arm in POLICIES:
        wiring = wire(world, sent, "fixed" if arm == "directed_bare" else arm, seed)
        if arm == "local":
            cue, release_cost = np.zeros_like(world.inlet), np.zeros_like(world.inlet)
        else:
            cue, release_cost = readout(world, noise, sent, intended, wiring,
                                        delivered_fraction=0.30 if arm == "directed_bare" else 1.0)
        results[arm] = (cue, release_cost, wiring)
    results["oracle"] = (world.warning(), np.zeros_like(world.inlet), results["local"][2])
    return world, results


def act(world, inputs, arm, rule, upkeep=UPKEEP):
    cue, emission_cost, wiring = inputs[arm]
    reserve, threshold = rule
    charge = emission_cost + wiring.cost(0.0 if arm == "directed_bare" else upkeep)
    if np.any(charge > world.inlet):
        raise ArithmeticError("upkeep replay exceeded pre-action funding")
    return simulate(world, cue, reserve=reserve, threshold=threshold, charge=charge)


def study(seeds: int = 16, tuning_seeds: int = 4) -> dict:
    if min(seeds, tuning_seeds) < 2:
        raise ValueError("use at least two seeds per split")
    training = [bank(seed, profile) for seed, profile in product(range(tuning_seeds), PROFILES)]
    rules = {}
    for arm in (*POLICIES, "oracle"):
        thresholds = (1.01,) if arm == "local" else (0.5,) if arm == "oracle" else (
            0.10, 0.18, 0.24, 0.32, 0.40, 0.52, 0.64, 0.80, 1.01)
        rules[arm] = max(product((READY, 0.32, 0.55, 0.90), thresholds), key=lambda choice: mean(
            act(world, scene, arm, choice).score for world, scene in training))

    heldout = range(56_000, 56_000 + seeds)
    metrics = ("score", "essential", "optional", "false", "hits", "signaling", "error")
    rows = []
    for seed, profile in product(heldout, PROFILES):
        world, inputs = bank(seed, profile)
        arms = {}
        for arm, rule in rules.items():
            result = act(world, inputs, arm, rule)
            wiring = inputs[arm][2]
            link_ticks = int(wiring.active[CUTOVER:].sum())
            arms[arm] = {**{k: getattr(result, k) for k in metrics}, "directed_link_ticks": link_ticks,
                         "upkeep": 0.0 if arm == "directed_bare" else link_ticks * UPKEEP, "probing": float(wiring.probe_cost[CUTOVER:].sum()),
                         "switching": float(wiring.switching_cost[CUTOVER:].sum()),
                         "training_and_test_switches": wiring.changes}
        costs = {}
        for arm, scale in product(PRICED, SCALES):
            result = act(world, inputs, arm, rules[arm], upkeep=scale * UPKEEP)
            costs.setdefault(arm, {})[str(scale)] = {k: getattr(result, k) for k in metrics}
        rows.append({"seed": seed, "profile": profile, "arms": arms, "price_replay": costs})

    def compare(a, b, metric, *, profile=None, price=None):
        grouped: dict[int, list[float]] = {}
        for row in rows:
            if profile is not None and profile != row["profile"]:
                continue
            result = row["arms"][a] if price is None else row["price_replay"][a][price]
            grouped.setdefault(row["seed"], []).append(result[metric] - row["arms"][b][metric])
        values = list(map(mean, grouped.values()))
        return {"mean": mean(values), "interval_95": cluster_interval(values)}

    comparisons = {}
    for a, b in (*((x, "local") for x in rules if x != "local"),
                 *((x, "uninsulated") for x in PRICED),
                 ("predictive", "fixed"), ("predictive", "random"), ("predictive", "blanket"),
                 ("fixed", "directed_bare")):
        comparisons[f"{a}_vs_{b}"] = {m: compare(a, b, m) for m in ("score", "essential", "hits", "false")}
    return {"study": "selective_one_hop_insulation", "seeds": seeds, "tuning_seeds": tuning_seeds,
            "profiles": PROFILES, "rules": rules, "upkeep_per_link_tick": UPKEEP,
            "minimum_score_advantage": PROMOTION_MARGIN, "comparisons": comparisons,
            "by_profile": {p: {arm: {m: compare(arm, "local", m, profile=p)
                                     for m in ("score", "essential", "hits", "false")} for arm in rules if arm != "local"}
                           for p in PROFILES},
            "price_replay": {arm: {str(scale): compare(arm, "local", "score", price=str(scale))
                                   for scale in SCALES} for arm in PRICED},
            "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--tuning-seeds", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(study(args.seeds, args.tuning_seeds), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
