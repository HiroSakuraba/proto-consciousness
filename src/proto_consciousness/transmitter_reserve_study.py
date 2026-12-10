"""Evaluate early warning when stored fuel has a carrying cost."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import json
from random import Random
from statistics import mean

import numpy as np

from .split_evidence_study import cluster_interval
from .transmitter_study import DIFFUSION, ESSENTIAL, FLOW_LOSS, RELEASE_COST, RETENTION, SIZE, WIDTH, make_network

SLOT = 34
EPISODES = 11
EVALUATE = 6 * SLOT
TICKS = EPISODES * SLOT
HORIZON = 5
CAP = 0.90
OPTIONAL = 0.26
OPTIONAL_VALUE = 0.5
CARRY_COST = 0.07
MARGIN = 0.25
PROFILES = ("clean", "noisy", "reversed")
ARMS = ("local", "stress", "fixed", "learned", "reset", "shuffled", "oracle")
CHEMICAL_ARMS = frozenset(("fixed", "learned", "reset", "shuffled"))


@dataclass(frozen=True)
class Environment:
    inlet: np.ndarray
    starts: np.ndarray
    shortage: np.ndarray
    warning: np.ndarray
    contacts: np.ndarray
    noise: np.ndarray
    releases: np.ndarray


def make_environment(seed: int, profile: str) -> Environment:
    rng = Random(seed)
    direction = rng.choice((-1, 1))
    inlet = np.array([[rng.uniform(0.47, 0.51) for _ in range(SIZE)] for _ in range(TICKS)])
    graph = make_network()
    contacts = np.zeros((2, SIZE, SIZE))
    for phase, seam in enumerate(rng.sample((1, 2, 3), 2)):
        candidates = [link for link in sorted(graph.links) if link[0] % WIDTH == seam and link[1] - link[0] == 1]
        for link in rng.sample(candidates, 2):
            graph.remove(*link)
        for a, b in graph.links:
            contacts[phase, a, b] = contacts[phase, b, a] = 1.0

    for episode in range(EPISODES):
        start = episode * SLOT + rng.randrange(3, 7)
        pace = rng.choice((3, 4))
        duration = rng.choice((6, 7))
        current_direction = -direction if profile == "reversed" and episode * SLOT >= EVALUATE else direction
        boundary = 0 if current_direction == 1 else WIDTH - 1
        crosses = rng.random() < 0.55
        for node in range(SIZE):
            step = abs(node % WIDTH - boundary)
            if crosses or step == 0:
                onset = start + pace * step
                inlet[onset:onset + duration, node] *= 0.11

    shortage = inlet < ESSENTIAL
    starts = shortage & ~np.concatenate((np.zeros((1, SIZE), dtype=bool), shortage[:-1]))
    warning = np.zeros_like(starts)
    for offset in range(1, HORIZON + 1):
        warning[:-offset] |= starts[offset:]
    warning &= ~shortage
    noise = np.zeros_like(inlet)
    if profile == "noisy":
        noise_rng = np.random.default_rng(seed)
        noise = (noise_rng.random(inlet.shape) < 0.045) * noise_rng.uniform(0.04, 0.23, inlet.shape)
    # Pay directly from local inflow on onset. The detector releases the same
    # amount under all chemical readouts, including reset and shuffled.
    releases = 0.55 * starts
    return Environment(inlet, starts, shortage, warning, contacts, noise, releases)


@dataclass(frozen=True)
class Cues:
    chemical: np.ndarray
    shuffled: np.ndarray
    stress: np.ndarray


def calculate_cues(world: Environment) -> Cues:
    ligand = np.zeros(SIZE)
    stress = np.zeros(SIZE)
    chemical = np.zeros_like(world.inlet)
    direct = np.zeros_like(world.inlet)
    for tick in range(TICKS):
        contacts = world.contacts[int(tick >= EVALUATE)]
        degrees = contacts.sum(axis=1)
        divisors = np.maximum(degrees, 1.0)
        retained = np.where(degrees > 0.0, 1.0 - DIFFUSION, 1.0)
        ligand = RETENTION * (retained * ligand + DIFFUSION * (contacts @ (ligand / divisors)))
        ligand += world.noise[tick]
        chemical[tick] = ligand / (0.10 + ligand)
        ligand += world.releases[tick]
        neighbor = 0.5 * (contacts @ stress / divisors + (contacts * stress).max(axis=1))
        direct[tick] = neighbor
        stress = np.maximum(world.shortage[tick], 0.70 * neighbor)
    shuffled = chemical.copy()
    # Preserve temporal structure and the exposure histogram for each cell.
    shifted = np.roll(chemical[EVALUATE:], SLOT + 11, axis=0)
    shuffled[EVALUATE:] = shifted
    return Cues(chemical, shuffled, direct)


@dataclass(frozen=True)
class Setting:
    reserve: float
    threshold: float


def local_forecasts(world: Environment, chemical: np.ndarray) -> tuple[np.ndarray, float]:
    """Train each receiver on its own delayed shortage outcomes before evaluation."""
    bias = np.full(SIZE, -2.0)
    gain = np.zeros(SIZE)
    past = deque()
    probability = np.zeros_like(chemical)
    for tick in range(TICKS):
        if tick < EVALUATE and len(past) == HORIZON:
            cue, eligible, seen = past.popleft()
            error = (seen | world.starts[tick]) - predict(bias + gain * cue)
            bias += 0.24 * error * eligible
            gain = np.clip(gain + 0.55 * error * cue * eligible, -5.0, 5.0)
        probability[tick] = predict(bias + gain * chemical[tick])
        if tick < EVALUATE:
            for _, _, seen in past:
                seen |= world.starts[tick]
            past.append((chemical[tick], ~world.shortage[tick], np.zeros(SIZE, dtype=bool)))
    return probability, float(np.std(gain))


def predict(logit: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -12.0, 12.0)))


def run_trial(world: Environment, cues: Cues, arm: str, setting: Setting, *,
              forecasts: np.ndarray | None = None, carrying_cost: float = CARRY_COST) -> dict:
    if arm not in ARMS or not 0.0 <= carrying_cost < 1.0:
        raise ValueError("invalid arm or carrying cost")
    if arm in ("learned", "reset") and forecasts is None:
        forecasts, _ = local_forecasts(world, cues.chemical)
    if arm == "learned":
        cue = forecasts
    elif arm == "reset":
        cue = forecasts.copy()
        cue[EVALUATE:] = predict(np.full(SIZE, -2.0))
    else:
        cue = {"local": np.zeros_like(world.inlet), "stress": cues.stress,
               "fixed": cues.chemical, "shuffled": cues.shuffled, "oracle": world.warning}[arm]

    requested = (cue >= setting.threshold) & ~world.shortage
    if arm == "local":
        requested[:] = False
    reserve_target = np.where(requested | world.shortage, CAP, setting.reserve)

    stock = np.full(SIZE, 0.45)
    essential = optional = carrying = forwarding = spent_release = overflow = 0.0
    evaluated_essential = evaluated_optional = evaluated_carrying = evaluated_release = 0.0
    stock_at_evaluation = 0.0
    release_cost = world.releases * RELEASE_COST if arm in CHEMICAL_ARMS else np.zeros_like(world.inlet)
    for tick in range(TICKS):
        if tick == EVALUATE:
            stock_at_evaluation = float(stock.sum())
        stock += world.inlet[tick] - release_cost[tick]
        contacts = world.contacts[int(tick >= EVALUATE)]
        flow = contacts * 0.06 * np.maximum(stock[:, None] - stock[None, :], 0.0)
        stock += (1.0 - FLOW_LOSS) * flow.sum(axis=0) - flow.sum(axis=1)
        served = np.minimum(ESSENTIAL, stock)
        stock -= served
        work = np.minimum(OPTIONAL, np.maximum(stock - reserve_target[tick], 0.0))
        stock -= work
        leaked = carrying_cost * stock
        stock -= leaked

        essential += float(served.sum())
        optional += float(work.sum())
        carrying += float(leaked.sum())
        forwarding += FLOW_LOSS * float(flow.sum())
        spent_release += float(release_cost[tick].sum())
        overflow += float(np.maximum(stock - CAP, 0.0).sum())
        stock = np.minimum(stock, CAP)
        if tick >= EVALUATE:
            evaluated_essential += float(served.sum())
            evaluated_optional += float(work.sum())
            evaluated_carrying += float(leaked.sum())
            evaluated_release += float(release_cost[tick].sum())

    final = float(stock.sum())
    error = abs(world.inlet.sum() + 0.45 * SIZE - final - (
        essential + optional + carrying + forwarding + spent_release + overflow
    ))
    assess = slice(EVALUATE, None)
    hits = int((requested[assess] & world.warning[assess]).sum())
    false_alarms = int((requested[assess] & ~world.warning[assess]).sum())
    return {"score": evaluated_essential + OPTIONAL_VALUE * (evaluated_optional + final - stock_at_evaluation),
            "essential": evaluated_essential, "optional": evaluated_optional, "carry_cost": evaluated_carrying,
            "release_cost": evaluated_release, "timely_warnings": hits, "false_alarms": false_alarms,
            "warning_opportunities": int(world.warning[assess].sum()), "ledger_error": float(error)}


def evaluate(seed: int, profile: str) -> tuple[Environment, Cues, np.ndarray, float]:
    world = make_environment(seed, profile)
    cues = calculate_cues(world)
    forecasts, gain_spread = local_forecasts(world, cues.chemical)
    return world, cues, forecasts, gain_spread


def tune(settings: list[Setting], tuning: list, arm: str, carrying_cost: float = CARRY_COST) -> Setting:
    def score(setting: Setting) -> float:
        return mean(run_trial(world, cues, arm, setting, forecasts=forecasts, carrying_cost=carrying_cost)["score"]
                    for world, cues, forecasts, _ in tuning)
    return max(settings, key=score)


def run_study(seeds: int = 24, tuning_seeds: int = 4) -> dict:
    if min(seeds, tuning_seeds) < 2:
        raise ValueError("provide at least two seeds in each split")
    tuning = [evaluate(seed, profile) for seed in range(tuning_seeds) for profile in PROFILES]
    thresholds = {"local": (1.0,), "stress": (0.04, 0.12, 0.24, 0.48),
                  "fixed": (0.05, 0.15, 0.25, 0.40, 0.60),
                  "learned": (0.035, 0.075, 0.12, 0.20, 0.32), "oracle": (0.50,)}
    grids = {arm: [Setting(reserve, threshold) for reserve in (0.14, 0.32, 0.55, CAP)
                   for threshold in candidates] for arm, candidates in thresholds.items()}
    settings = {arm: tune(candidates, tuning, arm) for arm, candidates in grids.items()}
    no_cost_settings = {arm: tune(grids[arm], tuning, arm, carrying_cost=0.0) for arm in ("local", "oracle")}
    settings["shuffled"] = settings["fixed"]
    settings["reset"] = settings["learned"]
    rows = []
    for seed in range(20_000, 20_000 + seeds):
        for profile in PROFILES:
            world, cues, forecasts, spread = evaluate(seed, profile)
            rows.append({"seed": seed, "profile": profile, "learned_gain_sd": spread,
                         "arms": {arm: run_trial(world, cues, arm, settings[arm], forecasts=forecasts)
                                  for arm in ARMS},
                         "no_carry_cost": {arm: run_trial(world, cues, arm, setting, carrying_cost=0.0)
                                           for arm, setting in no_cost_settings.items()}})

    def paired_difference(arm: str, control: str, metric: str, results: str = "arms") -> dict:
        groups: dict[int, list[float]] = {}
        for row in rows:
            values = row[results]
            groups.setdefault(row["seed"], []).append(values[arm][metric] - values[control][metric])
        deltas = [mean(values) for values in groups.values()]
        return {"mean": mean(deltas), "interval_95": cluster_interval(deltas)}

    pairs = (("oracle", "local"), ("oracle", "stress"), ("fixed", "local"), ("fixed", "shuffled"),
             ("learned", "local"), ("learned", "stress"), ("learned", "fixed"), ("learned", "reset"))
    comparisons = {f"{arm}_vs_{control}": {metric: paired_difference(arm, control, metric)
                                             for metric in ("score", "essential")} for arm, control in pairs}
    no_cost_comparison = {metric: paired_difference("oracle", "local", metric, "no_carry_cost")
                          for metric in ("score", "essential")}
    info_gate = all(comparisons[f"oracle_vs_{control}"]["score"]["interval_95"][0] > MARGIN
                    for control in ("local", "stress"))
    learning_gate = info_gate and all(
        comparisons[f"learned_vs_{control}"]["score"]["interval_95"][0] > MARGIN
        for control in ("local", "stress", "fixed", "reset")
    )
    metrics = ("score", "essential", "optional", "carry_cost", "release_cost", "timely_warnings",
               "false_alarms", "warning_opportunities")
    return {"study": "costly_transmitter_reserves", "seeds": seeds, "tuning_seeds": tuning_seeds,
            "settings": {arm: asdict(value) for arm, value in settings.items()}, "profiles": PROFILES,
            "carrying_cost": CARRY_COST, "minimum_score_advantage": MARGIN,
            "information_gate": info_gate, "learning_gate": learning_gate, "comparisons": comparisons,
            "no_carry_cost_settings": {arm: asdict(value) for arm, value in no_cost_settings.items()},
            "no_carry_cost_oracle_vs_local": no_cost_comparison,
            "max_energy_error": max(r["ledger_error"] for row in rows
                                    for variant in ("arms", "no_carry_cost") for r in row[variant].values()),
            "summary": {arm: {metric: mean(row["arms"][arm][metric] for row in rows)
                              for metric in metrics} for arm in ARMS},
            "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--tuning-seeds", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run_study(args.seeds, args.tuning_seeds), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
