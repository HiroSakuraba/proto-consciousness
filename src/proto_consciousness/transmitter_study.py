"""Test whether one local chemical signal improves preparation after a lesion."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from random import Random
from statistics import mean, pstdev

from .adaptive_relay import Network, edge
from .split_evidence_study import cluster_interval

WIDTH, HEIGHT = 6, 4
SIZE = WIDTH * HEIGHT
FIRST, SECOND, TICKS = 14, 66, 112
ESSENTIAL, OPTIONAL = 0.22, 0.21
OPTIONAL_VALUE = 0.45
STOCK_CAP, START_STOCK, RESERVE = 0.95, 0.48, 0.28
RELEASE_COST, FLOW_LOSS = 0.014, 0.025
RETENTION, DIFFUSION = 0.60, 0.65
MIN_EFFECT = 0.25
PROFILES = ("clean", "noisy", "reversed", "low_supply")
ARMS = ("local", "stress", "fixed", "founder", "adaptive", "frozen", "reset", "blocked")


def bound(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))


@dataclass(frozen=True)
class World:
    inlet: tuple[tuple[float, ...], ...]
    contamination: tuple[tuple[float, ...], ...]
    lesions: tuple[tuple[tuple[int, int], ...], ...]
    onsets: tuple[tuple[int, ...], ...]

    @classmethod
    def make(cls, seed: int, profile: str) -> World:
        rng = Random(seed)
        first_direction = rng.choice((-1, 1))
        second_direction = -first_direction if profile == "reversed" else first_direction
        normal = 0.425 if profile != "low_supply" else 0.395
        inlet = [[normal + rng.uniform(-0.025, 0.025) for _ in range(SIZE)] for _ in range(TICKS)]
        contamination = [[0.0] * SIZE for _ in range(TICKS)]
        onsets = []
        for start, direction in ((FIRST, first_direction), (SECOND, second_direction)):
            pace = rng.choice((2, 3))
            row_offsets = [rng.randrange(4) for _ in range(HEIGHT)]
            event = []
            for node in range(SIZE):
                x, y = node % WIDTH, node // WIDTH
                step = x if direction > 0 else WIDTH - 1 - x
                onset = start + pace * step + row_offsets[y]
                event.append(onset)
                for tick in range(onset, onset + rng.randint(7, 10)):
                    inlet[tick][node] *= 0.14
            onsets.append(tuple(event))
        if profile == "noisy":
            noise_rng = Random(seed ^ 0xDD1)
            for tick in range(TICKS):
                for node in range(SIZE):
                    if noise_rng.random() < 0.055:
                        contamination[tick][node] = noise_rng.uniform(0.08, 0.38)

        # Move the damage at the second event. Some parallel contacts survive.
        seams = rng.sample(range(1, WIDTH - 2), k=2)
        lesions = tuple(tuple(edge(y * WIDTH + x, y * WIDTH + x + 1)
                              for y in rng.sample(range(HEIGHT), k=2))
                        for x in seams)
        return cls(tuple(map(tuple, inlet)), tuple(map(tuple, contamination)), lesions, tuple(onsets))


def make_network() -> Network:
    horizontal = {(i, i + 1) for i in range(SIZE) if i % WIDTH < WIDTH - 1}
    vertical = {(i, i + WIDTH) for i in range(SIZE - WIDTH)}
    return Network(SIZE, horizontal | vertical)


def spread(graph: Network, field: list[float]) -> list[float]:
    """Conserve surviving signal during diffusion, including at isolated cells."""
    received = [0.0] * SIZE
    for node, concentration in enumerate(field):
        contacts = graph.neighbors[node]
        surviving = RETENTION * concentration
        if not contacts:
            received[node] += surviving
            continue
        received[node] += (1.0 - DIFFUSION) * surviving
        share = DIFFUSION * surviving / len(contacts)
        for neighbor in sorted(contacts):
            received[neighbor] += share
    return received


@dataclass(frozen=True)
class Setting:
    gain: float
    emission: float
    reserve: float = RESERVE


@dataclass
class Receptor:
    gain: float
    emission: float
    previous_cue: float = 0.0
    previous_shortage: float = 0.0

    def learn(self, shortage: float) -> None:
        # Learn whether the prior tick's signal predicts a change beyond persistence.
        # No event labels, site identities, reward, or remote fuel inputs.
        error = shortage - self.previous_shortage - self.gain * self.previous_cue
        self.gain = bound(self.gain + 0.16 * self.previous_cue * error, -1.8, 1.8)
        self.emission = bound(self.emission + 0.08 * (
            max(0.0, shortage - self.previous_shortage) - 0.12 * (self.emission - 0.6)
        ), 0.25, 1.55)


def transfer_fuel(graph: Network, stock: list[float]) -> tuple[list[float], float]:
    # Each contact carries at most 6% of the stock difference. Max degree is
    # four, so simultaneous outgoing transfers cannot overdraw a sender.
    moved = stock.copy()
    loss = 0.0
    for a, b in sorted(graph.links):
        sender, receiver = (a, b) if stock[a] >= stock[b] else (b, a)
        amount = 0.06 * (stock[sender] - stock[receiver])
        moved[sender] -= amount
        moved[receiver] += amount * (1.0 - FLOW_LOSS)
        loss += amount * FLOW_LOSS
    return moved, loss


def run_trial(world: World, arm: str, setting: Setting, *, trace: bool = False) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    graph = make_network()
    stock = [START_STOCK] * SIZE
    receptors = [Receptor(setting.gain, setting.emission) for _ in stock]
    chemistry = arm in ("fixed", "founder", "adaptive", "frozen", "reset", "blocked")
    field = [0.0] * SIZE
    stress = [0.0] * SIZE
    totals = dict.fromkeys(("essential", "optional", "release_cost", "flow_loss", "overflow"), 0.0)
    inputs = sum(stock)
    phase_two_essential = 0.0
    advance_reserve = 0.0
    rows = []
    for tick, (inlet, contamination) in enumerate(zip(world.inlet, world.contamination, strict=True)):
        if tick in (FIRST, SECOND):
            for a, b in world.lesions[tick == SECOND]:
                graph.remove(a, b)
        if tick == SECOND and arm == "reset":
            for receptor in receptors:
                receptor.gain, receptor.emission = setting.gain, setting.emission
        if tick >= SECOND:
            advance_reserve += sum(stock[i] for i, onset in enumerate(world.onsets[1]) if onset == tick)

        stock = [stored + incoming for stored, incoming in zip(stock, inlet, strict=True)]
        inputs += sum(inlet)
        stock, loss = transfer_fuel(graph, stock)
        totals["flow_loss"] += loss
        shortage = [max(0.0, 1.0 - flow / ESSENTIAL) for flow in inlet]
        # Match the earlier stress assay's delayed neighbor mean/max coupling.
        # Signal contamination perturbs the chemical medium only.
        if arm == "stress":
            drive = [0.5 * (mean(stress[j] for j in ns) + max(stress[j] for j in ns)) if ns else 0.0
                     for ns in graph.neighbors]
            stress = [max(local, (1.0 - setting.gain) * local + setting.gain * neighbor)
                      for local, neighbor in zip(shortage, drive, strict=True)]
        if chemistry:
            field = [value + noise for value, noise in zip(spread(graph, field), contamination, strict=True)]
        before = totals.copy() if trace else None
        emitted = [0.0] * SIZE
        for i, receptor in enumerate(receptors):
            adapting = arm in ("adaptive", "reset") or (arm in ("frozen", "blocked") and tick < SECOND)
            if adapting:
                receptor.learn(shortage[i])
            cue = field[i] / (0.20 + field[i]) if chemistry else 0.0
            correction = receptor.gain * cue
            if arm == "stress":
                correction = stress[i] - shortage[i]
            if arm == "blocked" and tick >= SECOND:
                # Receptor response blocked while release machinery remains active.
                correction = 0.0
            target = bound(setting.reserve + 0.52 * shortage[i] + correction, 0.08, STOCK_CAP)
            served = min(ESSENTIAL, stock[i])
            stock[i] -= served
            totals["essential"] += served
            if tick >= SECOND:
                phase_two_essential += served
            if chemistry:
                activation = bound(shortage[i] + 0.35 * correction, 0.0, 1.0)
                emitted[i] = min(receptor.emission * activation, stock[i] / RELEASE_COST)
                cost = emitted[i] * RELEASE_COST
                stock[i] = max(0.0, stock[i] - cost)
                totals["release_cost"] += cost
            optional = min(OPTIONAL, max(0.0, stock[i] - target))
            totals["optional"] += optional
            stock[i] -= optional
            totals["overflow"] += max(0.0, stock[i] - STOCK_CAP)
            stock[i] = min(stock[i], STOCK_CAP)
            receptor.previous_cue, receptor.previous_shortage = cue, shortage[i]
        if chemistry:
            field = [value + pulse for value, pulse in zip(field, emitted, strict=True)]
        if before is not None:
            rows.append({"tick": tick, "stock": stock.copy(), "field": field.copy(),
                         "emitted": emitted, "gain": [r.gain for r in receptors],
                         "spent": {key: value - before[key] for key, value in totals.items()}})
    # Signal costs already reduce the fuel that can buy service. Subtracting
    # them again would double charge release.
    score = totals["essential"] + OPTIONAL_VALUE * (totals["optional"] + sum(stock))
    return {**totals, "score": score, "phase_two_essential": phase_two_essential,
            "reserve_at_second_onset": advance_reserve / SIZE, "retained": sum(stock),
            "max_energy_error": abs(inputs - sum(stock) - sum(totals.values())),
            "gain_sd": pstdev(r.gain for r in receptors),
            "emission_sd": pstdev(r.emission for r in receptors),
            "negative_gains": sum(r.gain < 0.0 for r in receptors),
            **({"trace": rows} if trace else {})}


def run_study(seeds: int = 24, tuning_seeds: int = 8) -> dict:
    if min(seeds, tuning_seeds) < 2:
        raise ValueError("provide at least two seeds in each split")
    tuning = [World.make(seed, profile) for seed in range(tuning_seeds) for profile in PROFILES]
    candidates = {
        "local": [Setting(0.0, 0.0, reserve) for reserve in (RESERVE, 0.5, 0.7, STOCK_CAP)],
        "stress": [Setting(gain, 0.0, reserve) for gain in (0.20, 0.45, 0.70, 0.90)
                   for reserve in (RESERVE, 0.5, 0.7, STOCK_CAP)],
        "fixed": [Setting(gain, release, reserve) for gain in (-0.50, 0.0, 0.4, 0.8, 1.2, 1.8)
                  for release in (0.35, 0.6, 1.1) for reserve in (RESERVE, 0.5, 0.7, STOCK_CAP)],
    }
    settings = {arm: max(options, key=lambda value: mean(run_trial(w, arm, value)["score"] for w in tuning))
                for arm, options in candidates.items()}
    for arm in ("founder", "adaptive", "frozen", "reset", "blocked"):
        settings[arm] = Setting(0.4, 0.6)

    rows = []
    for seed in range(10_000, 10_000 + seeds):
        for profile in PROFILES:
            world = World.make(seed, profile)
            rows.append({"seed": seed, "profile": profile,
                         "arms": {arm: run_trial(world, arm, settings[arm]) for arm in ARMS}})

    def compare(control: str, metric: str) -> dict:
        by_seed: dict[int, list[float]] = {}
        for row in rows:
            arms = row["arms"]
            by_seed.setdefault(row["seed"], []).append(arms["adaptive"][metric] - arms[control][metric])
        paired = [mean(deltas) for deltas in by_seed.values()]
        return {"delta": mean(paired), "interval_95": cluster_interval(paired)}

    metrics = ("score", "essential", "phase_two_essential", "release_cost",
               "reserve_at_second_onset", "gain_sd", "emission_sd", "negative_gains")
    comparisons = {control: {metric: compare(control, metric)
                             for metric in ("score", "phase_two_essential")}
                   for control in ARMS if control != "adaptive"}
    passed = all(comparisons[control]["score"]["interval_95"][0] > MIN_EFFECT
                 and comparisons[control]["phase_two_essential"]["interval_95"][0] > 0.0
                 for control in ("local", "stress", "fixed"))
    return {"study": "single_transmitter", "seeds": seeds, "tuning_seeds": tuning_seeds,
            "settings": {arm: asdict(value) for arm, value in settings.items()},
            "profiles": PROFILES, "minimum_score_advantage": MIN_EFFECT,
            "passed": passed, "comparisons": comparisons,
            "max_energy_error": max(row["arms"][arm]["max_energy_error"] for row in rows for arm in ARMS),
            "summary": {arm: {metric: mean(row["arms"][arm][metric] for row in rows)
                              for metric in metrics} for arm in ARMS},
            "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--tuning-seeds", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run_study(args.seeds, args.tuning_seeds), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
