"""Run the twenty transmitter and specialization experiments with paired seeds."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import lru_cache
from itertools import product
import json
from statistics import mean

import numpy as np

from .split_evidence_study import cluster_interval
from .transmitter_battery_core import (
    CUTOVER, READY, TICKS, WINDOW, World, features_for, fit_receivers, isolate, make_world,
    signal_cues, simulate,
)
from .transmitter_battery_tissue import Intervention, grow_links, plastic_medium, select_pair
from .transmitter_reserve_study import CAP, ESSENTIAL, OPTIONAL

SEED_BASE = 32_000
MARGIN = 0.25
THRESHOLDS = (0.025, 0.06, 0.12, 0.25, 0.40, 0.65, 1.01)
RESERVES = (READY, 0.32, 0.55, CAP)
ZERO = 1.01


def metrics(run) -> dict:
    if run.error > 1e-7:
        raise ArithmeticError(f"fuel ledger does not close: {run.error}")
    return {key: getattr(run, key) for key in
            ("score", "essential", "optional", "carrying", "signaling", "false", "hits", "error")}


def learned(world: World, cue: np.ndarray, *, temporal: bool = False, **kwargs) -> np.ndarray:
    return fit_receivers(world, features_for(cue, temporal), **kwargs)[0]


@lru_cache(maxsize=6)
def calibration(tuning_seeds: int) -> dict[str, tuple[float, float]]:
    bank = []
    for seed in range(tuning_seeds):
        world = make_world(seed)
        cue, _, charge = signal_cues(world)
        bank.append((world, cue, learned(world, cue), learned(world, cue, rule="rate"),
                     learned(world, cue, temporal=True), charge))
    settings = {}
    for index, name in enumerate(("fixed", "logistic", "rate", "temporal"), start=1):
        def score(pair):
            threshold, reserve = pair
            return mean(simulate(row[0], row[index], threshold=threshold, reserve=reserve, charge=row[-1]).score
                        for row in bank)
        settings[name] = max(product(THRESHOLDS, (READY, 0.32)), key=score)
    settings["local"] = (ZERO, max(RESERVES, key=lambda reserve: mean(
        simulate(row[0], row[1], reserve=reserve).score for row in bank)))
    settings["value"] = (max((0.04, 0.12, 0.25, 0.50, 0.85), key=lambda scale: mean(
        simulate(row[0], row[3], action="value", threshold=scale, charge=row[-1]).score for row in bank)), READY)
    return settings


def tuned(world: World, cue: np.ndarray, settings: dict, name: str, **kwargs):
    threshold, reserve = settings[name]
    return simulate(world, cue, threshold=threshold, reserve=reserve, **kwargs)


def brier(world: World, belief: np.ndarray) -> float:
    block = slice(CUTOVER, None)
    valid = ~world.shortage[block]
    return float(((belief[block] - world.warning()[block]) ** 2)[valid].mean())


def exact_lead(seed: int, settings: dict) -> dict:
    world = make_world(seed)
    arms = {str(lead): metrics(simulate(world, world.warning(lead), threshold=0.5)) for lead in range(1, 9)}
    arms["local"] = metrics(tuned(world, world.inlet, settings, "local"))
    return {"arms": arms}


def ambiguity(seed: int, settings: dict) -> dict:
    root = make_world(seed, spread=1.0)
    onset = int(root.episode[4, 0])
    frontier = root.coords[:, 0] == root.coords[:, 0].min()
    downstream = root.coords[:, 0] == root.coords[:, 0].min() + 1
    decoy = root.inlet.copy()
    decoy[onset:onset + WINDOW - 7, ~frontier] = np.maximum(0.49, decoy[onset:onset + WINDOW - 7, ~frontier])
    stopped = replace(root, inlet=decoy)
    # Copy every healthy inlet sample verbatim so that only the shortage
    # extension is changed.
    stopped = replace(stopped, inlet=np.where(root.shortage, stopped.inlet, root.inlet))
    a, _, _ = signal_cues(root)
    b, _, _ = signal_cues(stopped)
    first_downstream = int(np.argwhere(root.starts[onset:, downstream])[0][0])
    gap = abs(a[onset:onset + 10, downstream] - b[onset:onset + 10, downstream]).max(axis=1)
    return {"first_downstream_onset": first_downstream, "max_difference_before_onset": float(max(gap[:first_downstream])),
            "trace_gap_by_tick": gap.tolist(), "paired_pre_onset_accuracy": 0.5 if not gap[:first_downstream].any() else None}


@lru_cache(maxsize=72)
def price_settings(carry: float, value: float, prevalence: float, tuning_seeds: int) -> tuple[float, float, float]:
    bank = []
    for seed in range(tuning_seeds):
        world = make_world(seed, spread=prevalence)
        cue, _, charge = signal_cues(world)
        bank.append((world, cue, charge))

    def utility(reserve, threshold, chemical):
        return mean(simulate(w, c, reserve=reserve, threshold=threshold, carrying=carry, optional_value=value,
                             charge=p if chemical else None).score for w, c, p in bank)
    local = max(RESERVES, key=lambda r: utility(r, ZERO, False))
    reserve, threshold = max(product(RESERVES, (0.12, 0.25, 0.40, 0.65, 1.01)),
                             key=lambda x: utility(*x, True))
    return local, reserve, threshold


def price(seed: int, tuning_seeds: int) -> dict:
    outcomes = {}
    for carry, value, prevalence in product((0.0, 0.07), (0.25, 0.65), (0.30, 0.75)):
        world = make_world(seed, spread=prevalence)
        cue, _, charge = signal_cues(world)
        local, reserve, threshold = price_settings(carry, value, prevalence, tuning_seeds)
        key = f"{carry:.2f}/{value:.2f}/{prevalence:.2f}"
        paired = {"local": simulate(world, cue, reserve=local, carrying=carry, optional_value=value),
                  "fixed": simulate(world, cue, reserve=reserve, threshold=threshold, charge=charge,
                                    carrying=carry, optional_value=value)}
        outcomes[key] = {k: metrics(v) for k, v in paired.items()}
    return {"conditions": outcomes}


def receiver_rate(seed: int, settings: dict) -> dict:
    world = make_world(seed)
    cue, _, charge = signal_cues(world)
    arms = {}
    for name in ("rate", "logistic"):
        belief = learned(world, cue, rule=name)
        arms[name] = {**metrics(tuned(world, belief, settings, name, charge=charge)), "brier": brier(world, belief)}
    valid = ~world.shortage[:CUTOVER]
    prior = float(world.warning()[:CUTOVER][valid].mean())
    return {"arms": arms, "training_prior": prior, "prior_only_brier": brier(world, np.full_like(cue, prior))}


def receiver_value(seed: int, settings: dict) -> dict:
    world = make_world(seed)
    cue, _, charge = signal_cues(world)
    belief = learned(world, cue, rule="rate")
    return {"arms": {name: metrics(tuned(world, belief, settings, name, charge=charge, **kwargs))
                     for name, kwargs in (("rate", {}), ("value", {"action": "value"}))}}


def pulse_shape(seed: int, settings: dict) -> dict:
    world = make_world(seed)
    cue, _, charge = signal_cues(world)
    arms = {}
    for name in ("logistic", "temporal"):
        belief = learned(world, cue, temporal=name == "temporal")
        arms[name] = {**metrics(tuned(world, belief, settings, name, charge=charge)), "brier": brier(world, belief)}
    return {"arms": arms}


def robustness(seed: int, settings: dict) -> dict:
    world = make_world(seed)
    arms = {}
    for mode in ("clean", "drop", "extra", "background", "burst"):
        cue, _, charge = signal_cues(world, mode, strength=0.25)
        arms[mode] = metrics(tuned(world, cue, settings, "fixed", charge=charge))
    return {"arms": arms}


def reversal(seed: int, settings: dict) -> dict:
    world = make_world(seed, reverse=True)
    cue, _, charge = signal_cues(world)
    arms = {}
    for name in ("online", "freeze", "reset"):
        result = tuned(world, learned(world, cue, carry=name, rule="rate"), settings, "rate", charge=charge)
        fractions = [float(result.service[t:t + WINDOW].sum()) / (WINDOW * world.n * ESSENTIAL)
                     for t in range(CUTOVER, TICKS, WINDOW)]
        arms[name] = {**metrics(result), "service_fraction_by_epoch": fractions,
                      "epochs_until_92pct_service": next((i + 1 for i, x in enumerate(fractions) if x >= 0.92), len(fractions) + 1)}
    return {"arms": arms}


def silence(seed: int, settings: dict) -> dict:
    original = make_world(seed)
    cut = isolate(original, CUTOVER, CUTOVER + 2 * WINDOW)
    expected = original.links[CUTOVER - 1]
    arms = {}
    for condition, world in (("connected", original), ("cut", cut)):
        cue, _, base_cost = signal_cues(world)
        eligible = expected.any(axis=1)[None] & (np.arange(TICKS)[:, None] >= CUTOVER)
        for arm in ("never", "always", "selective"):
            use = np.zeros_like(cue, dtype=bool)
            if arm == "always":
                use = eligible.copy()
            elif arm == "selective":
                use = eligible & (cue < 0.035)
            # Probe reads contact continuity only. A missing expected link
            # triggers a temporary reserve increase at that endpoint.
            known_cut = (expected[None] & ~world.links).any(axis=2) & use
            raised_reserve = np.where(known_cut, 2.0, cue)
            result = tuned(world, raised_reserve, settings, "fixed", charge=base_cost + use * 0.006)
            arms[f"{condition}_{arm}"] = {**metrics(result), "probes": int(use.sum()),
                                           "missing_contacts_detected": int(known_cut.sum())}
    return {"arms": arms}


def decode(world: World, encoding: str):
    main, extra, charge = signal_cues(world, encoding=encoding)
    delayed = np.vstack((np.zeros_like(main[:1]), main[:-1]))
    features = np.stack((main, delayed if encoding == "timing" else extra), axis=-1)
    supply, _ = fit_receivers(world, features, rule="logistic")
    drain, _ = fit_receivers(world, features, rule="logistic", drain=True)
    return supply, drain, charge


@lru_cache(maxsize=6)
def multiplex_thresholds(tuning_seeds: int) -> dict[str, float]:
    settings = {}
    for encoding in ("timing", "separate"):
        worlds = [make_world(seed, mixed=True) for seed in range(tuning_seeds)]
        bank = [(world, *decode(world, encoding)) for world in worlds]
        settings[encoding] = max(THRESHOLDS, key=lambda threshold: mean(
            simulate(world, supply, threshold=threshold, charge=charge, drain_cue=drain).score
            for world, supply, drain, charge in bank))
    return settings


def multiplex(seed: int, tuning_seeds: int) -> dict:
    world = make_world(seed, mixed=True)
    arms = {}
    for encoding, threshold in multiplex_thresholds(tuning_seeds).items():
        supply, drain, charge = decode(world, encoding)
        result = simulate(world, supply, threshold=threshold, charge=charge, drain_cue=drain)
        arms[encoding] = {**metrics(result), "threshold": threshold,
                         "drain_brier": float(((drain[CUTOVER:] - world.warning(drain=True)[CUTOVER:]) ** 2).mean())}
    return {"arms": arms}


def sentinels(seed: int, settings: dict) -> dict:
    world = make_world(seed, moving=True)
    base = plastic_medium(world)
    high, matched = select_pair(world, base)
    arms = {}
    for name, medium in (("intact", base),
                         ("mute_candidate", plastic_medium(world, intervention=Intervention("mute", (high,)))),
                         ("mute_matched", plastic_medium(world, intervention=Intervention("mute", (matched,))))):
        trial = simulate(world, medium.cue, threshold=0.22, charge=medium.charge)
        arms[name] = {**metrics(trial), "emitted": float(medium.emitted[CUTOVER:].sum())}
    return {"arms": arms, "candidate": high, "matched": matched,
            "training_exposure": [int(world.starts[:CUTOVER, i].sum()) for i in (high, matched)],
            "initial_degree": [int(world.links[0, i].sum()) for i in (high, matched)]}


def inhibition(seed: int, settings: dict) -> dict:
    world = make_world(seed)
    arms = {}
    for name, intervention in (("intact", Intervention()), ("block_negative", Intervention("block_negative"))):
        medium = plastic_medium(world, rule="suppress", intervention=intervention)
        result = simulate(world, medium.cue, threshold=0.22, charge=medium.charge)
        arms[name] = {**metrics(result), "negative_cell_ticks": int((medium.traits[CUTOVER:] < 0).sum())}
    return {"arms": arms}


def clearance(seed: int, settings: dict) -> dict:
    world = make_world(seed)
    local = plastic_medium(world, rule="clear")
    high, matched = select_pair(world, local, metric="clearance")
    uniform = plastic_medium(world, rule="clear", uniform_clearance=local.clearance.sum(axis=1))
    arms = {}
    for name, medium in (("local_clearance", local), ("uniform", uniform),
                         ("block_candidate", plastic_medium(world, rule="clear", intervention=Intervention("clear_block", (high,)))),
                         ("block_matched", plastic_medium(world, rule="clear", intervention=Intervention("clear_block", (matched,))))):
        result = simulate(world, medium.cue, threshold=0.22, charge=medium.charge)
        arms[name] = {**metrics(result), "clearance": float(medium.clearance[CUTOVER:].sum()),
                      "background_concentration": float(medium.cue[CUTOVER:][~world.warning()[CUTOVER:]].mean())}
    return {"arms": arms, "candidate": high, "matched": matched}


def relay(seed: int, settings: dict) -> dict:
    initial = make_world(seed, moving=True)
    world, expense, schedule = grow_links(initial)
    arms = {}
    for name, (trial, paid, routes) in (
        ("adaptive", (world, expense, schedule)), ("fixed", grow_links(initial, schedule=schedule)),
        ("random", grow_links(initial, schedule=schedule, randomize=True)),
        ("no_long_links", (initial, np.zeros_like(initial.inlet), [])),
    ):
        cue, _, charge = signal_cues(trial)
        result = simulate(trial, cue, threshold=0.22, charge=charge + paid)
        total = 0.0
        for start, end, a, b in routes:
            # Measure warning reaching a still healthy endpoint while the
            # other endpoint is currently short. This is exposure, not a
            # reconstruction of the source of each diffusing molecule.
            total += float((cue[start:end, a] * trial.shortage[start:end, b] * ~trial.shortage[start:end, a]).sum())
            total += float((cue[start:end, b] * trial.shortage[start:end, a] * ~trial.shortage[start:end, b]).sum())
        arms[name] = {**metrics(result), "installed": len(routes), "link_cost": float(paid.sum()),
                      "endpoint_warning_exposure": total, "routes": routes}
    return {"arms": arms}


def transplant(seed: int, settings: dict) -> dict:
    world = make_world(seed, moving=True)
    base = plastic_medium(world)
    # Select a contrast in the carried state, within the set of endpoints
    # with the same pre-intervention degree. Selection precedes evaluation.
    degree = world.links[CUTOVER - 1].sum(axis=1)
    trait = base.traits[CUTOVER - 1]
    eligible = [(i, j) for i in range(world.n) for j in range(i + 1, world.n) if degree[i] == degree[j]]
    a, b = max(eligible, key=lambda pair: abs(trait[pair[0]] - trait[pair[1]]))
    changed = plastic_medium(world, intervention=Intervention("swap", (a, b)))
    distance = abs(base.traits[CUTOVER - 1, a] - base.traits[CUTOVER - 1, b])
    output = {}
    for name, medium in (("swap", changed), ("sham", base)):
        result = simulate(world, medium.cue, threshold=0.22, charge=medium.charge)
        difference = medium.traits[CUTOVER:CUTOVER + WINDOW, a] - medium.traits[CUTOVER:CUTOVER + WINDOW, b]
        output[name] = {**metrics(result), "initial_trait_gap": float(difference[0]),
                        "late_trait_gap": float(difference[-1]), "first_window_release_a": float(medium.emitted[CUTOVER:CUTOVER+WINDOW, a].sum()),
                        "first_window_release_b": float(medium.emitted[CUTOVER:CUTOVER+WINDOW, b].sum())}
    return {"arms": output, "candidate": a, "matched": b, "pre_swap_separation": float(distance)}


def reflex(seed: int, settings: dict) -> dict:
    arms = {}
    for label, spread in (("local", 0.0), ("crossing", 1.0)):
        original = make_world(seed, spread=spread)
        # The front moves along coordinate 0, so split on that axis.
        disconnected = isolate(original, CUTOVER, CUTOVER + 2 * WINDOW, axis=0)
        near = original.coords[:, 0] < np.median(original.coords[:, 0])
        for name, signal_world, fuel_world in (
            ("intact", original, original), ("partition", disconnected, disconnected),
            ("signal_only", disconnected, original), ("fuel_only", original, disconnected),
        ):
            cue, _, charge = signal_cues(signal_world)
            result = simulate(fuel_world, cue, threshold=0.22, charge=charge)
            during = slice(CUTOVER, CUTOVER + 2 * WINDOW)
            after = slice(CUTOVER + 2 * WINDOW, None)
            arms[f"{label}_{name}"] = {**metrics(result),
                "near_during": float(result.service[during, near].sum()),
                "far_during": float(result.service[during, ~near].sum()),
                "far_after": float(result.service[after, ~near].sum())}
    return {"arms": arms}


def injury(seed: int, settings: dict) -> dict:
    world = make_world(seed)
    pre = plastic_medium(world)
    high, matched = select_pair(world, pre)
    arms = {}
    for name, removed in (("targeted", high), ("matched", matched)):
        killed = np.zeros_like(world.inlet, dtype=bool)
        killed[CUTOVER:, removed] = True
        medium = plastic_medium(world, intervention=Intervention("kill", (removed,)))
        trial = simulate(world, medium.cue, threshold=0.22, charge=medium.charge, killed=killed)
        neighbors = world.links[CUTOVER - 1, removed]
        epochs = [float(trial.service[t:t + WINDOW, neighbors].sum() / (WINDOW * int(neighbors.sum()) * ESSENTIAL))
                  for t in range(CUTOVER, TICKS, WINDOW)]
        arms[name] = {**metrics(trial), "neighbor_service": epochs,
                      "neighbor_release_change_vs_intact": float(
                          (medium.emitted[CUTOVER:, neighbors] - pre.emitted[CUTOVER:, neighbors]).sum()),
                      "first_epoch_at_92pct": next((i + 1 for i, value in enumerate(epochs) if value >= 0.92), len(epochs) + 1),
                      "neighbor_release": float(medium.emitted[CUTOVER:, neighbors].sum())}
    return {"arms": arms, "candidate": high, "matched": matched,
            "training_exposure": [int(world.starts[:CUTOVER, i].sum()) for i in (high, matched)],
            "initial_degree": [int(world.links[0, i].sum()) for i in (high, matched)]}


@lru_cache(maxsize=12)
def switching_baseline(reverse: bool, tuning_seeds: int) -> tuple[float, float]:
    worlds = [make_world(seed, reverse=reverse) for seed in range(tuning_seeds)]

    def score(pair):
        trait, threshold = pair
        observations = [plastic_medium(world, intervention=Intervention("uniform"), initial_trait=trait)
                        for world in worlds]
        return mean(simulate(world, medium.cue, threshold=threshold, charge=medium.charge).score
                    for world, medium in zip(worlds, observations, strict=True))

    return max(product((0.0, 0.25, 0.5, 0.75, 1.0), (0.12, 0.25, 0.4, ZERO)), key=score)


@lru_cache(maxsize=36)
def adaptive_switch_threshold(reverse: bool, cost: float, tuning_seeds: int) -> float:
    worlds = [make_world(seed, reverse=reverse) for seed in range(tuning_seeds)]
    bank = [(world, plastic_medium(world, switching_cost=cost)) for world in worlds]
    return max(THRESHOLDS, key=lambda threshold: mean(
        simulate(world, medium.cue, threshold=threshold, charge=medium.charge).score
        for world, medium in bank))


def switching(seed: int, tuning_seeds: int) -> dict:
    conditions = {}
    for reverse, cost in product((False, True), (0.0, 0.16, 0.48)):
        world = make_world(seed, reverse=reverse)
        arms = {}
        baseline_trait, baseline_threshold = switching_baseline(reverse, tuning_seeds)
        active = plastic_medium(world, switching_cost=cost)
        active_threshold = adaptive_switch_threshold(reverse, cost, tuning_seeds)
        uniform = plastic_medium(world, intervention=Intervention("uniform"), initial_trait=baseline_trait)
        for name, medium, trial in (
            ("adaptive", active, simulate(world, active.cue, threshold=active_threshold, charge=active.charge)),
            ("uniform", uniform, simulate(world, uniform.cue, threshold=baseline_threshold, charge=uniform.charge)),
        ):
            arms[name] = {**metrics(trial), "trait_spread": float(medium.traits[CUTOVER:].std(axis=1).mean())}
        conditions[f"{int(reverse)}/{cost:.2f}"] = arms
    return {"conditions": conditions}


def response_state(seed: int, settings: dict) -> dict:
    original = make_world(seed)
    first = int(original.episode[4, 0])
    node = int(np.flatnonzero(original.coords[:, 0] == 0)[0])
    cue = np.zeros_like(original.inlet)
    cue[first-2:first, node] = 0.75
    conditions = {}
    for name, factor in (("plentiful", 1.7), ("depleted", 0.35), ("committed_elsewhere", 1.7)):
        inlet = original.inlet.copy()
        inlet[first-8:first-2, node] *= factor
        world = replace(original, inlet=inlet)
        recipient = int(np.flatnonzero(world.links[first - 2, node])[0])
        commitment = (first - 2, node, recipient, 0.42) if name == "committed_elsewhere" else None
        arms = {}
        for arm, action in (("fixed", "threshold"), ("value", "value")):
            # An intervention check at the same explicit action price.
            result = simulate(world, cue, threshold=0.5, action=action, commitment=commitment)
            arms[arm] = {**metrics(result), "pre_cue_stock": float(result.stock[first-3, node]),
                        "replay_actions": int(result.actions[first-2:first, node].sum()),
                        "focal_service": float(result.service[first:first+WINDOW-5, node].sum())}
        conditions[name] = arms
    return {"conditions": conditions}


def transfer(seed: int, settings: dict) -> dict:
    world = make_world(seed, shape=(6, 4), unseen=True, moving=True)
    cue, _, charge = signal_cues(world)
    base = plastic_medium(world)
    a, b = select_pair(world, base)
    arms = {"local": metrics(tuned(world, cue, settings, "local")),
            "rate": metrics(tuned(world, learned(world, cue, rule="rate"), settings, "rate", charge=charge)),
            "fixed": metrics(tuned(world, cue, settings, "fixed", charge=charge))}
    for name, medium in (
        ("plastic", base), ("mute_candidate", plastic_medium(world, intervention=Intervention("mute", (a,)))),
        ("mute_matched", plastic_medium(world, intervention=Intervention("mute", (b,)))),
    ):
        arms[name] = metrics(simulate(world, medium.cue, threshold=0.22, charge=medium.charge))
    return {"arms": arms}


# Each primary effect is a paired difference, with identical seed order.
# Parameter sweeps and descriptive tests retain full per-seed measurements.
CASES = (
    (exact_lead, ("5", "local", "score")),
    (ambiguity, None),
    (price, None),
    (receiver_rate, ("rate", "logistic", "score")),
    (receiver_value, ("value", "rate", "score")),
    (pulse_shape, ("temporal", "logistic", "score")),
    (robustness, ("burst", "clean", "score")),
    (reversal, ("online", "freeze", "score")),
    (silence, ("cut_selective", "cut_never", "score")),
    (multiplex, ("separate", "timing", "score")),
    (sentinels, ("mute_matched", "mute_candidate", "hits")),
    (inhibition, ("block_negative", "intact", "false")),
    (clearance, ("local_clearance", "uniform", "score")),
    (relay, ("adaptive", "random", "score")),
    (transplant, None),
    (reflex, ("crossing_intact", "crossing_signal_only", "far_during")),
    (injury, ("matched", "targeted", "essential")),
    (switching, None),
    (response_state, None),
    (transfer, ("rate", "local", "score")),
)


def summarize(rows: list[dict], comparison: tuple[str, str, str] | None) -> dict:
    if "arms" in rows[0]:
        averages = {}
        for arm, values in rows[0]["arms"].items():
            averages[arm] = {metric: mean(row["arms"][arm][metric] for row in rows)
                             for metric, value in values.items() if isinstance(value, (int, float))}
        result = {"means": averages}
        for key in ("training_prior", "prior_only_brier", "pre_swap_separation"):
            if key in rows[0]:
                result[key] = mean(row[key] for row in rows)
        if comparison:
            a, b, metric = comparison
            deltas = [row["arms"][a][metric] - row["arms"][b][metric] for row in rows]
            result["primary"] = {"a": a, "b": b, "metric": metric, "mean": mean(deltas),
                                 "interval_95": cluster_interval(deltas)}
        return result
    if "conditions" in rows[0]:
        return {"conditions": {name: summarize([{"arms": row["conditions"][name]} for row in rows], None)
                               for name in rows[0]["conditions"]}}
    return {"means": {key: mean(row[key] for row in rows)
                      for key, value in rows[0].items()
                      if isinstance(value, (int, float)) and all(row[key] is not None for row in rows)}}


def run_battery(seeds: int = 16, tuning_seeds: int = 4, cases: tuple[int, ...] = tuple(range(1, 21))) -> dict:
    if min(seeds, tuning_seeds) < 2 or not cases or any(not 1 <= number <= len(CASES) for number in cases):
        raise ValueError("use at least two seeds per split and case numbers 1 through 20")
    settings = calibration(tuning_seeds)
    outputs = {}
    for number in cases:
        func, contrast = CASES[number - 1]
        argument = tuning_seeds if func in (price, multiplex, switching) else settings
        rows = [{"seed": seed, **func(seed, argument)} for seed in range(SEED_BASE, SEED_BASE + seeds)]
        outputs[str(number)] = {"name": func.__name__, **summarize(rows, contrast), "rows": rows}
    return {"study": "transmitter_battery", "seeds": seeds, "tuning_seeds": tuning_seeds,
            "settings": settings, "reference_score_margin": MARGIN, "cases": outputs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--tuning-seeds", type=int, default=4)
    parser.add_argument("--cases", nargs="+", type=int, default=tuple(range(1, 21)))
    args = parser.parse_args()
    print(json.dumps(run_battery(args.seeds, args.tuning_seeds, tuple(args.cases)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
