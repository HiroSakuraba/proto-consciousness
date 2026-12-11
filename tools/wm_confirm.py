"""Confirm a candidate WM regime with real Hebbian training and the distractor task (calibration seeds)."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import wm_search as W


def run(args):
    c, seed = args
    cm, T = W.apply(c)
    pop, tr = T.train(seed)
    out = {"seed": seed, "train": tr, "arms": {}}
    for arm in ("no_beta", "global_beta", "spatial_beta"):
        P = np.zeros((4, 4)); dis = []
        for cue in range(4):
            r = T.wm_trial(pop, seed, arm, cue, (cue + 2) % 4, trial_seed=seed * 10 + cue)
            P[cue] = r["probe_rates"]; dis.append(r["distractor_evoked_Hz"])
        paired = float(np.mean([P[k, k] - np.mean([P[j, k] for j in range(4) if j != k]) for k in range(4)]))
        out["arms"][arm] = {"correct": float(np.mean(np.argmax(P, 1) == np.arange(4))), "probe_paired_Hz": paired,
                            "distractor_evoked_Hz": float(np.mean(dis)), "probe_mean": float(P.mean())}
    return out


if __name__ == "__main__":
    c = json.loads(sys.argv[1]); seeds = [int(s) for s in sys.argv[2].split(",")]
    with ProcessPoolExecutor(2) as pool:
        res = list(pool.map(run, [(c, s) for s in seeds]))
    print(json.dumps(res))
