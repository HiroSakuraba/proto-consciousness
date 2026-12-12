"""Test phase-coded transfer of reinstated spiking activity into uncued tissue."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .assembly_lag_study import DEVELOPMENT, HELD_OUT
from .two_organism_study import COLS, DT, Runner, T_PROBE, build_tissue

LANES = 16
SLOT_STEPS = round(1.0 / DT)
PERIOD_STEPS = LANES * SLOT_STEPS
WINDOW_STEPS = 2 * PERIOD_STEPS
STEPS = 2 * WINDOW_STEPS
JOINT_SHIFT = 5 * SLOT_STEPS
ARMS = ("aligned", "joint_shift", "receiver_shift", "phase_shuffle")
DEFAULT_HOPS = 2
DEFAULT_CONDUCTANCE = 0.12


def rank_pattern(scores, ties):
    """Give exactly half the lanes an early spike, with cue-independent tie breaks."""
    order = np.lexsort((ties, scores))
    bits = np.zeros(LANES, dtype=bool)
    bits[order[-LANES // 2:]] = True
    return bits


def encode(pattern, shift=0):
    """Multiplex lane identity in phase and lane activity in the early/late window."""
    phases = np.arange(LANES) * SLOT_STEPS + SLOT_STEPS // 2
    return np.sort(phases + (~pattern) * WINDOW_STEPS + shift)


def route(stream, phase_shift, phase_to_lane):
    """Route timestamps by coincidence with the receiver's local phase stencil."""
    phases = (stream - phase_shift) % PERIOD_STEPS
    slots = phases // SLOT_STEPS
    return phase_to_lane[slots]


class StreamInput:
    """Add the stream's conductance increments using the usual membrane synapses."""

    def __init__(self, pop, stream, lanes, recipients, conductance):
        self.immediate = pop.w_ampa
        self.step = 0
        self.no_arrival = np.zeros(pop.n)
        self.events = {}
        self.dose = np.zeros(pop.n)
        for time, lane in zip(stream, lanes, strict=True):
            cells = recipients[lane]
            arrival = np.zeros(pop.n)
            arrival[cells] = conductance
            self.events[int(time)] = arrival
            self.dose += arrival

    def schedule(self, sources, release):
        # Native connections remain instantaneous. Only the extra input is scheduled.
        pass

    def deliver(self):
        return self.events.get(self.step, self.no_arrival)

    def advance(self):
        self.step += 1


def receive(checkpoint, initial, arm, offset, shuffle, ties, conductance):
    """Run a fresh receiver from the same state and read only its emitted spikes."""
    runner = deepcopy(checkpoint)
    pop = runner.pop
    recipients = np.flatnonzero(pop.is_exc & (pop.column == 0)).reshape(LANES, -1)
    send_shift = JOINT_SHIFT if arm == "joint_shift" else 0
    shifts = {"joint_shift": JOINT_SHIFT, "receiver_shift": offset}
    reference = shifts.get(arm, 0)
    phase_to_lane = shuffle if arm == "phase_shuffle" else np.arange(LANES)
    stream = encode(initial, send_shift)
    targets = route(stream, reference, phase_to_lane)
    conduit = StreamInput(pop, stream, targets, recipients, conductance)
    if not np.array_equal(conduit.dose[recipients], np.full(recipients.shape, conductance)):
        raise RuntimeError("The phase intervention changed a receiver's conductance dose")
    pop.excitatory_delays = conduit

    counts = np.zeros((2, LANES), dtype=int)
    step = 0

    def record(spikes):
        nonlocal step
        counts[step // WINDOW_STEPS] += spikes[recipients].sum(axis=1)
        step += 1

    off = np.zeros(pop.n_patches, dtype=bool)
    runner.run(STEPS * DT, lambda _: 0.0, lambda _: off, record=False, on_spikes=record)
    scores = counts[0] - counts[1]
    pattern = rank_pattern(scores, ties)
    return pattern, scores, int(counts.sum())


def collect(job):
    seed, path, conductance, hops = job
    with np.load(path) as data:
        keys = data["keys"]
        excitatory = data["excitatory"]
        columns = data["columns"][excitatory]
        indices = np.concatenate([np.flatnonzero(columns == c) for c in range(COLS)])
        start, end = map(int, T_PROBE)
        spikes = data["spikes"][:, start:end, :][:, :, excitatory][:, :, indices]
    source_scores = spikes.sum(axis=1).reshape(len(keys), LANES, -1).sum(axis=2)

    rows = []
    for repeat in np.unique(keys[:, 1]):
        rng = np.random.default_rng([seed, int(repeat), 719])
        source_ties = rng.permutation(LANES)
        controls = []
        for _ in range(hops):
            # These bodies receive no task cue, distractor, beta signal, or source tissue state.
            receiver_seed = int(rng.integers(2**31))
            pop = build_tissue(receiver_seed)
            runner = Runner(pop, receiver_seed)
            off = np.zeros(pop.n_patches, dtype=bool)
            runner.run(60, lambda _: 0.0, lambda _: off, record=False)
            offset = int(rng.integers(1, LANES)) * SLOT_STEPS
            controls.append((runner, offset, rng.permutation(LANES), rng.permutation(LANES)))

        for i in np.flatnonzero(keys[:, 1] == repeat):
            source = rank_pattern(source_scores[i], source_ties)
            row = {"seed": seed, "repeat": int(repeat), "cue": int(keys[i, 2]),
                   "source": source.astype(int).tolist(), "arms": {}}
            for arm in ARMS:
                stream_pattern = source
                received_hops = []
                for runner, offset, shuffle, ties in controls:
                    received, scores, spike_count = receive(
                        runner, stream_pattern, arm, offset, shuffle, ties, conductance,
                    )
                    received_hops.append({"pattern": received.astype(int).tolist(),
                                          "scores": scores.tolist(), "spikes": spike_count})
                    stream_pattern = received
                row["arms"][arm] = received_hops
            rows.append(row)
    print(f"Seed {seed}: {len(rows)} trials with {hops} hops", flush=True)
    return rows


def classifier(development, outcomes):
    """Classify by nearest prototype, fitted to development rows only."""
    def classes(labels, x):
        labels = np.asarray(labels)
        return np.stack([x[labels == label].mean(axis=0) for label in np.unique(labels)])

    prototypes = classes(outcomes, np.asarray(development))
    return lambda x: np.argmin(((np.asarray(x)[:, None] - prototypes) ** 2).sum(axis=2), axis=1)


def decisions(arms, dev_cues, eval_cues, dev_vectors, eval_vectors):
    report = {}
    for name, rule in arms.items():
        expected = rule(eval_cues)
        readout = classifier(dev_vectors, rule(dev_cues))
        report[name] = (readout(eval_vectors) == expected).astype(float)
    return report


def summarize(rows):
    development = [row for row in rows if row["seed"] in DEVELOPMENT]
    held_out = [row for row in rows if row["seed"] in HELD_OUT]
    seeds = sorted({row["seed"] for row in held_out})
    if not development or not seeds:
        return {}
    eval_seeds = np.array([row["seed"] for row in held_out])
    dev_cues = np.array([row["cue"] for row in development])
    eval_cues = np.array([row["cue"] for row in held_out])
    source = np.array([row["source"] for row in held_out])
    rules = {"cue": lambda cue: cue, "region": lambda cue: cue // 2,
             "alternate_route": lambda cue: cue % 2}

    rng = np.random.default_rng(518)
    indices = rng.integers(len(seeds), size=(10000, len(seeds)))

    def estimate(values):
        means = np.array([values[eval_seeds == seed].mean() for seed in seeds])
        bounds = np.quantile(means[indices].mean(axis=1), [0.025, 0.975])
        return {"mean": float(means.mean()), "ci95": bounds.tolist(), "by_seed": means.tolist()}

    source_decisions = decisions(rules, dev_cues, eval_cues,
                                 [r["source"] for r in development], source)
    report = {"held_out_seeds": seeds, "trials": len(held_out),
              "source": {name: estimate(values) for name, values in source_decisions.items()},
              "hops": []}
    for hop in range(len(held_out[0]["arms"]["aligned"])):
        result, metrics = {}, {}
        for arm in ARMS:
            outcomes = [row["arms"][arm][hop] for row in held_out]
            received = np.asarray([item["pattern"] for item in outcomes])
            # Freeze the aligned-arm readout and apply it to every perturbation.
            dev_vectors = [row["arms"]["aligned"][hop]["scores"] for row in development]
            eval_vectors = [outcome["scores"] for outcome in outcomes]
            metrics[arm] = decisions(rules, dev_cues, eval_cues, dev_vectors, eval_vectors)
            metrics[arm]["copy"] = (received == source).mean(axis=1)
            previous = source if hop == 0 else np.array(
                [row["arms"][arm][hop - 1]["pattern"] for row in held_out],
            )
            metrics[arm]["local_copy"] = (received == previous).mean(axis=1)
            metrics[arm]["recipient_spikes"] = np.array([item["spikes"] for item in outcomes])
            result[arm] = {name: estimate(values) for name, values in metrics[arm].items()}
        for arm in ("joint_shift", "receiver_shift", "phase_shuffle"):
            key = f"aligned_minus_{arm}"
            result[key] = {name: estimate(values - metrics[arm][name])
                           for name, values in metrics["aligned"].items()}
        report["hops"].append(result)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, help="Directory created by assembly_timing_study")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEVELOPMENT + HELD_OUT)
    parser.add_argument("--conductance", type=float, default=DEFAULT_CONDUCTANCE)
    parser.add_argument("--hops", type=int, default=DEFAULT_HOPS)
    args = parser.parse_args()
    if args.hops < 1 or args.workers < 1:
        parser.error("Use at least one hop and one worker")
    if not np.isfinite(args.conductance) or args.conductance <= 0:
        parser.error("Conductance must be finite and positive")
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(DEVELOPMENT + HELD_OUT):
        parser.error("Use unique seeds from the defined development and held-out splits")
    jobs = [(seed, args.traces / f"seed-{seed}.npz", args.conductance, args.hops)
            for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for trial in pool.map(collect, jobs) for row in trial]
    result = {"conductance": args.conductance, "spikes_per_hop": LANES, "hops": args.hops,
              "slot_ms": SLOT_STEPS * DT, "development_seeds": list(DEVELOPMENT),
              "summary": summarize(rows), "trials": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
