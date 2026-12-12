"""Paired transmission delay and late-state interventions on the spiking tissue."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import argparse

import numpy as np

from .cell_model import ExcitatoryDelays
from . import two_organism_study as T
from .two_organism_study import (
    COLS, DT, Runner, T_CUE, T_DISTRACT, T_END, T_PROBE,
    beta_schedule, stim_item, train,
)

ARMS = ("instant", "fixed", "spread")
SWAPS = ("sham", "synaptic", "potassium", "both")
SNAPSHOT_MS = 1250
STATE_BIN_MS = 5
DEVELOPMENT = (40100, 40101, 40102, 40103)
HELD_OUT = tuple(range(40200, 40208))


def install_delays(pop, arm, seed):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "instant":
        return 0, 0
    cross = pop.plastic & (pop.column[:, None] != pop.column[None, :])
    if arm == "fixed":
        masks, times = [cross], [4.0]
    else:
        # Balanced counts and nearly balanced conductance, with a seeded tie-break.
        sites = np.flatnonzero(cross)
        rng = np.random.default_rng(seed + 481)
        rng.shuffle(sites)
        sites = sites[np.argsort(pop.w_ampa.ravel()[sites], kind="stable")]
        # Balance within each presynaptic neuron so equal mean delay does not rely on equal rates.
        short = np.zeros_like(cross)
        for pre in range(pop.n):
            outgoing = sites[sites % pop.n == pre]
            if rng.integers(2):
                short.flat[outgoing[::2]] = True
            else:
                short.flat[outgoing[1::2]] = True
        masks, times = [short, cross & ~short], [1.0, 7.0]
    pop.excitatory_delays = ExcitatoryDelays(pop.w_ampa, masks, [round(t / DT) for t in times])
    counts = [int(m.sum()) for m in masks]
    return int(cross.sum()), float(np.average(times, weights=counts)) if sum(counts) else 0


def transplant_state(recipient, donor, kind):
    if kind not in SWAPS:
        raise ValueError(kind)
    exc = recipient.is_exc
    if kind in ("sham", "synaptic", "both"):
        recipient.stp_u[exc] = donor.stp_u[exc]
        recipient.stp_x[exc] = donor.stp_x[exc]
    if kind in ("sham", "potassium", "both"):
        volume = recipient.ecs_volume_pl
        pattern = donor.k_o - np.average(donor.k_o, weights=volume)
        potassium = np.average(recipient.k_o, weights=volume) + pattern
        if np.any(potassium < 1) or np.any(potassium > 40):
            raise ValueError("A mean-preserving transplant exceeds physiological model limits")
        recipient.k_o[:] = potassium


class Recorder:
    def __init__(self, pop, duration):
        self.pop = pop
        self.neurons = np.flatnonzero(pop.is_neuron)
        self.accumulator = np.zeros(len(self.neurons), dtype=np.uint8)
        self.spikes = np.empty((duration, len(self.neurons)), dtype=np.uint8)
        self.states = []
        self.steps = 0
        self.steps_per_ms = round(1 / DT)

    def __call__(self, spikes):
        self.accumulator += spikes[self.neurons]
        self.steps += 1
        if self.steps % self.steps_per_ms == 0:
            ms = self.steps // self.steps_per_ms
            self.spikes[ms - 1] = self.accumulator
            self.accumulator.fill(0)
            if ms % STATE_BIN_MS == 0:
                p = self.pop
                self.states.append(np.concatenate([p.stp_u[p.is_exc], p.stp_x[p.is_exc],
                                                   p.k_o, p.glu_o, p.lac_o,
                                                   p.astro_ca[p.is_astro]]))


def probe_runner(trained, arm, cue, distractor, noise_seed):
    pop = deepcopy(trained)
    install_delays(pop, arm, noise_seed // 100)
    pop.t0 = pop.t
    runner = Runner(pop, noise_seed)
    # drives are read from the study module at call time, so ``configure`` can change them
    cue_current, distractor_current = stim_item(pop, cue, T.I_CUE), stim_item(pop, distractor, T.I_CUE)
    probe_current = np.where(pop.is_exc, T.I_PROBE, 0.0)

    def stim(t):
        x = t - pop.t0
        if T_CUE[0] <= x < T_CUE[1]:
            return cue_current
        if T_DISTRACT[0] <= x < T_DISTRACT[1]:
            return distractor_current
        if T_PROBE[0] <= x < T_PROBE[1]:
            return probe_current
        return 0.0

    spatial = beta_schedule("spatial_beta", cue, pop)
    off = np.zeros(pop.n_patches, dtype=bool)
    beta = lambda t: spatial(t) if t - pop.t0 < T_CUE[1] else off  # noqa: E731
    return runner, stim, beta


def tail(runner, stim, beta, original, donor):
    # The callback functions name only constants plus the saved epoch.
    branch = deepcopy(runner)
    recorder = Recorder(branch.pop, int(T_END) - SNAPSHOT_MS)
    branch.run(T_END - SNAPSHOT_MS, stim, beta, record=False, on_spikes=recorder)
    mask = branch.pop.is_exc[recorder.neurons]
    columns = branch.pop.column[recorder.neurons][mask]
    start = int(T_PROBE[0]) - SNAPSHOT_MS
    window = recorder.spikes[start:, mask]
    rates = [float(window[:, columns == c].mean() * 1000) for c in range(COLS)]
    return recorder, [int(original), int(donor), int(np.argmax(rates)), *rates]


def collect_seed(job):
    seed, output, reps, repeats, arms = job
    trained, learning = train(seed, reps=reps)
    traces, states, trial_keys, swap_rows, swap_keys = [], [], [], [], []
    for arm in arms:
        for rep in range(repeats):
            for first in range(2):
                cues = [first * 2, first * 2 + 1]
                distractor = (first * 2 + 2) % COLS
                noise_seed = seed * 100 + rep * 10 + first
                saved = []
                for cue in cues:
                    runner, stim, beta = probe_runner(trained, arm, cue, distractor, noise_seed)
                    record = Recorder(runner.pop, SNAPSHOT_MS)
                    runner.run(SNAPSHOT_MS, stim, beta, record=False, on_spikes=record)
                    saved.append((runner, stim, beta, record))
                for i, (runner, stim, beta, record) in enumerate(saved):
                    own, other = cues[i], cues[1 - i]
                    native_record, native_score = tail(runner, stim, beta, own, other)
                    traces.append(np.concatenate([record.spikes, native_record.spikes]))
                    states.append(np.asarray(record.states + native_record.states, dtype=np.float32))
                    trial_keys.append([ARMS.index(arm), rep, own, distractor])
                    if arm != "instant":
                        continue
                    swap_keys.append([rep, own, distractor, other, "native"])
                    swap_rows.append(native_score)
                    for kind in SWAPS:
                        fork = deepcopy(runner)
                        donor = runner if kind == "sham" else saved[1 - i][0]
                        transplant_state(fork.pop, donor.pop, kind)
                        after, score = tail(fork, stim, beta, own, other)
                        if kind == "sham" and (not np.array_equal(after.spikes, native_record.spikes)
                                               or not np.array_equal(after.states, native_record.states)):
                            raise RuntimeError("The sham failed to reproduce the intact trajectory")
                        swap_keys.append([rep, own, distractor, other, kind])
                        swap_rows.append(score)
    neurons = trained.is_neuron
    path = Path(output) / f"seed-{seed}.npz"
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, spikes=np.asarray(traces), states=np.asarray(states), keys=np.asarray(trial_keys),
                            swap_keys=np.asarray(swap_keys), swap_rows=np.asarray(swap_rows),
                            columns=trained.column[neurons], excitatory=trained.is_exc[neurons],
                            expression_keys=["u_exc", "x_exc", "extracellular_K", "extracellular_glu",
                                             "extracellular_lactate", "astro_Ca"],
                            learning=np.array([learning[k] for k in sorted(learning)]),
                            learning_keys=sorted(learning), reps=reps, repeats=repeats, dt=DT)
    temp.replace(path)
    print(f"Saved {seed} ({len(traces)} traces, {len(swap_rows)} probe interventions)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--training-reps", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEVELOPMENT + HELD_OUT)
    parser.add_argument("--cells", default="base", choices=("base", "atlas"))
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS,
                        help="delay arms to run (the state swaps use only 'instant')")
    args = parser.parse_args()
    if min(args.workers, args.training_reps) < 1 or args.repeats < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive worker and training counts, at least two repeats, and distinct seeds")
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(s, args.output, args.training_reps, args.repeats, tuple(args.arms)) for s in args.seeds]
    with ProcessPoolExecutor(args.workers, initializer=T.configure, initargs=(args.cells,)) as workers:
        list(workers.map(collect_seed, jobs))


if __name__ == "__main__":
    main()
