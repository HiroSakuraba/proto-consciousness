"""Re-tune the two-organism working-memory regime for the atlas cells (IT, PV, SST) on calibration
seeds 0-3, the way tools/wm_search.py tuned it for the base cells.

Stages (run from the repo root with PYTHONPATH=src):
  proxy   <n> <seeds> <out.json> <rng>      untrained tissue with pre-wired assemblies (fast screen)
  trained <proxy.json> <top> <seeds> <out>  real Hebbian training for the best proxy configs
  local   <trained.json> <i,j> <n> <seeds> <out> <rng>
                                            trained runs near configs i and j of a trained stage:
                                            n perturbations of each (lognormal sd 0.25) plus two blends
  confirm <config.json> <seeds> <out>       training + distractor task, no / global / spatial beta

Only the drives and the E<->I weights are searched (``SPACE``); synaptic plasticity, STP and the
cells themselves are fixed. W_EE_FAR is kept at 0.19 x W_EE as in the base regime.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SPACE = {
    "W_EE": (0.012, 0.06, "log"), "W_EI": (0.015, 0.12, "log"), "W_IE": (0.015, 0.10, "log"),
    "I_BG": (0.15, 0.9, "lin"), "I_CUE": (1.5, 6.0, "lin"), "I_PROBE": (0.5, 3.0, "lin"),
    "I_TRAIN": (1.0, 5.0, "lin"), "BETA_AMP": (5.0, 25.0, "log"),
}
WORKERS = 4


def sample(rng):
    c = {}
    for k, (lo, hi, kind) in SPACE.items():
        c[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if kind == "log" else float(rng.uniform(lo, hi))
    return c


def configured(c):
    from proto_consciousness import two_organism_study as T
    T.configure("atlas", **c, W_EE_FAR=0.19 * c["W_EE"])
    return T


def _paired(M):
    return float(np.mean([M[k, k] - np.mean([M[j, k] for j in range(4) if j != k]) for k in range(4)]))


def _probe_task(T, pop, seed):
    """Cue each column, no distractor; probe rates and late-delay rates per column."""
    T.T_DISTRACT = (1e9, 1e9 + 1)
    P, D = np.zeros((4, 4)), np.zeros((4, 4))
    col = pop.column[pop.is_exc]
    maxr = 0.0
    for cue in range(4):
        out = T.wm_trial(pop, seed, "no_beta", cue, (cue + 2) % 4, trial_seed=seed * 10 + cue)
        P[cue] = out["probe_rates"]
        rt = out["rates"]
        a, b = int((T.T_CUE[1] + 150) / T.BIN), int(T.T_PROBE[0] / T.BIN)
        D[cue] = [rt[a:b, col == k].mean() for k in range(4)]
        maxr = max(maxr, float(rt[a:b].mean(axis=1).max()))
    return P, D, maxr


def proxy(args):
    ci, c, seed, gain = args
    T = configured(c)
    pop = T.build_tissue(seed)
    same = pop.column[:, None] == pop.column[None, :]
    pop.w_ampa = np.where(pop.plastic & same, pop.w_ampa * gain, pop.w_ampa)
    pop.w_ampa = np.where(pop.plastic & ~same, pop.w_ampa * 0.8, pop.w_ampa)
    r = T.Runner(pop, seed)
    off = lambda t: np.zeros(pop.n_patches, dtype=bool)  # noqa: E731
    rec = r.run(600.0, lambda t: 0.0, off)
    spont = float(rec["rates"][8:].mean())
    inh = np.flatnonzero(pop.is_inh)
    if spont > 25 or not np.isfinite(spont):
        return {"ci": ci, "seed": seed, "spont": spont, "runaway": True}
    P, D, maxr = _probe_task(T, pop, seed)
    return {"ci": ci, "seed": seed, "spont": spont, "runaway": bool(maxr > 40 or spont > 15),
            "probe_paired_Hz": _paired(P), "delay_paired_Hz": _paired(D), "probe_mean_Hz": float(P.mean()),
            "delay_mean_Hz": float(D.mean()), "correct": float(np.mean(np.argmax(P, axis=1) == np.arange(4))),
            "n_inh": int(len(inh))}


def trained(args):
    ci, c, seed = args
    T = configured(c)
    pop, tr = T.train(seed)
    P, D, maxr = _probe_task(T, pop, seed)
    dead = bool(P.mean() < 1.0)
    return {"ci": ci, "seed": seed, "train": tr, "runaway": bool(maxr > 40 or dead or tr["mean_rate_e"] > 15),
            "probe_paired_Hz": _paired(P), "delay_paired_Hz": _paired(D), "probe_mean_Hz": float(P.mean()),
            "delay_mean_Hz": float(D.mean()), "correct": float(np.mean(np.argmax(P, axis=1) == np.arange(4)))}


def confirm(args):
    c, seed = args
    T = configured(c)
    T.T_DISTRACT = (750.0, 900.0)
    pop, tr = T.train(seed)
    out = {"seed": seed, "train": tr, "arms": {}}
    for arm in ("no_beta", "global_beta", "spatial_beta"):
        P, dis = np.zeros((4, 4)), []
        for cue in range(4):
            r = T.wm_trial(pop, seed, arm, cue, (cue + 2) % 4, trial_seed=seed * 10 + cue)
            P[cue] = r["probe_rates"]
            dis.append(r["distractor_evoked_Hz"])
        out["arms"][arm] = {"correct": float(np.mean(np.argmax(P, 1) == np.arange(4))), "probe_paired_Hz": _paired(P),
                            "distractor_evoked_Hz": float(np.mean(dis)), "probe_mean": float(P.mean())}
    return out


def score(rows):
    """Mean over seeds; a config with any runaway or silent seed scores -inf."""
    if any(r.get("runaway", True) for r in rows):
        return -np.inf
    return float(np.mean([r["correct"] + 0.1 * r["probe_paired_Hz"] for r in rows]))


def _pool_map(fn, tasks, out, extra):
    res = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for r in pool.map(fn, tasks):
            res.append(r)
            with open(out, "w") as fh:
                json.dump({**extra, "results": res}, fh)
    return res


def main(argv):
    mode = argv[0]
    if mode == "proxy":
        n, seeds, out, rng_seed = int(argv[1]), [int(s) for s in argv[2].split(",")], argv[3], int(argv[4])
        rng = np.random.default_rng(rng_seed)
        configs = [sample(rng) for _ in range(n)]
        gains = [float(rng.uniform(1.0, 2.5)) for _ in range(n)]
        _pool_map(proxy, [(i, c, s, gains[i]) for i, c in enumerate(configs) for s in seeds], out,
                  {"configs": configs, "gains": gains})
    elif mode == "trained":
        src, top, seeds, out = argv[1], int(argv[2]), [int(s) for s in argv[3].split(",")], argv[4]
        d = json.load(open(src))
        by = {}
        for r in d["results"]:
            by.setdefault(r["ci"], []).append(r)
        ranked = sorted(by, key=lambda i: score(by[i]), reverse=True)[:top]
        configs = [d["configs"][i] for i in ranked]
        _pool_map(trained, [(i, c, s) for i, c in enumerate(configs) for s in seeds], out,
                  {"configs": configs, "from_proxy": ranked})
    elif mode == "local":
        src, pair, n, seeds, out, rng_seed = argv[1], argv[2], int(argv[3]), [int(s) for s in argv[4].split(",")], argv[5], int(argv[6])
        d = json.load(open(src))
        i, j = (int(k) for k in pair.split(","))
        a, b = d["configs"][i], d["configs"][j]
        rng = np.random.default_rng(rng_seed)

        def clip(c):
            return {k: float(np.clip(v, SPACE[k][0], SPACE[k][1])) for k, v in c.items()}

        configs = []
        for centre in (a, b):
            configs += [clip({k: v * rng.lognormal(0.0, 0.25) for k, v in centre.items()}) for _ in range(n)]
        configs += [{k: float(a[k] ** (1 - t) * b[k] ** t) for k in a} for t in (1 / 3, 2 / 3)]
        _pool_map(trained, [(ci, c, s) for ci, c in enumerate(configs) for s in seeds], out,
                  {"configs": configs, "centres": [i, j]})
    elif mode == "confirm":
        c, seeds, out = json.load(open(argv[1])), [int(s) for s in argv[2].split(",")], argv[3]
        _pool_map(confirm, [(c, s) for s in seeds], out, {"config": c})
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
