"""Paired, dose-matched timing intervention during quiet working-memory delay."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import argparse

import numpy as np

from .assembly_lag_study import DEVELOPMENT, HELD_OUT, Recorder, probe_runner
from .two_organism_study import COLS, DT, T_END, T_PROBE, train

START_MS = 950
STOP_MS = int(T_PROBE[0])
BLOCK_MS = 50
OFFSETS_MS = (0, 5, 10, 15)
CONDITIONS = ("live", "replay", "common_shift", "relative_shift")


class CrossColumnArrivals:
    """One-step delivery or replay of only cross-column E→E release events."""

    def __init__(self, pop, steps, *, replay=None):
        cross = pop.plastic & (pop.column[:, None] != pop.column[None, :])
        self.immediate = np.where(cross, 0, pop.w_ampa)
        self.column = pop.column
        self.cross = np.where(cross, pop.w_ampa, 0)
        self.step = 0
        self.replay = replay
        self.arrivals = np.zeros((steps, COLS, pop.n)) if replay is None else replay

    def schedule(self, sources, release):
        if self.replay is not None or self.step + 1 == len(self.arrivals):
            return
        for column in np.unique(self.column[sources]):
            source = self.column[sources] == column
            self.arrivals[self.step + 1, column] = self.cross[:, sources[source]] @ release[source]

    def deliver(self):
        return self.arrivals[self.step].sum(axis=0)

    def advance(self):
        self.step += 1


def shifted(arrivals, offsets, block_steps):
    """Rotate each source separately within blocks, conserving each recipient's input."""
    if len(arrivals) % block_steps or len(offsets) != arrivals.shape[1]:
        raise ValueError("Use complete blocks and one offset per source")
    output = np.empty_like(arrivals)
    for first in range(0, len(arrivals), block_steps):
        end = first + block_steps
        for source, lag in enumerate(offsets):
            output[first:end, source] = np.roll(arrivals[first:end, source], lag, axis=0)
    return output


def continue_trial(checkpoint, stim, beta, *, replay=None):
    runner = deepcopy(checkpoint)
    duration = STOP_MS - START_MS
    conduit = CrossColumnArrivals(runner.pop, round(duration / DT), replay=replay)
    runner.pop.excitatory_delays = conduit
    quiet = Recorder(runner.pop, duration)
    runner.run(duration, stim, beta, record=False, on_spikes=quiet)
    runner.pop.excitatory_delays = None
    probe = Recorder(runner.pop, int(T_END) - STOP_MS)
    runner.run(T_END - STOP_MS, stim, beta, record=False, on_spikes=probe)
    spikes = np.concatenate((quiet.spikes, probe.spikes))
    return spikes, conduit.arrivals


def collect_timing(job):
    seed, root, development = job
    trained, _ = train(seed, reps=2)
    tissue = trained.is_neuron
    keys, live_traces, interventions, dose_error = [], [], [], []
    for rep in range(2):
        for cue in range(COLS):
            pair = cue // 2
            distractor = (pair * 2 + 2) % COLS
            runner, stim, beta = probe_runner(trained, "instant", cue, distractor,
                                               seed * 100 + rep * 10 + pair)
            early = Recorder(runner.pop, START_MS)
            runner.run(START_MS, stim, beta, record=False, on_spikes=early)
            live, arrivals = continue_trial(runner, stim, beta)
            keys.append([0, rep, cue, distractor])
            live_traces.append(np.concatenate((early.spikes, live)))
            if development:
                continue
            rng = np.random.default_rng(seed * 100 + rep * 10 + cue + 342)
            offsets = rng.permutation(OFFSETS_MS)
            common = np.full(COLS, offsets[0])
            block = round(BLOCK_MS / DT)
            untouched, _ = continue_trial(runner, stim, beta, replay=arrivals)
            if not np.array_equal(untouched, live):
                raise RuntimeError("The unshifted replay failed to reproduce live spikes")
            traces = [live, untouched]
            totals = arrivals.reshape(-1, block, *arrivals.shape[1:]).sum(axis=1)
            for times in (common, offsets):
                altered = shifted(arrivals, np.round(times / DT).astype(int), block)
                sums = altered.reshape(-1, block, *altered.shape[1:]).sum(axis=1)
                dose_error.append(np.max(np.abs(totals - sums)))
                traces.append(continue_trial(runner, stim, beta, replay=altered)[0])
            interventions.append(np.array(traces))
        print(f"Seed {seed}: repeat {rep + 1}/2", flush=True)
    target = Path(root) / f"seed-{seed}.npz"
    build = target.with_suffix(".tmp")
    with build.open("wb") as f:
        np.savez_compressed(f, keys=np.array(keys), spikes=np.array(live_traces),
                            intervention=np.array(interventions), conditions=CONDITIONS,
                            columns=trained.column[tissue], excitatory=trained.is_exc[tissue],
                            max_input_error=max(dose_error, default=0.0))
    build.replace(target)
    print(f"Saved timing seed {seed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEVELOPMENT + HELD_OUT)
    args = parser.parse_args()
    args.traces.mkdir(parents=True, exist_ok=True)
    jobs = [(s, args.traces, s in DEVELOPMENT) for s in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        list(workers.map(collect_timing, jobs))


if __name__ == "__main__":
    main()
