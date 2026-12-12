"""Search for a working-memory regime on calibration seeds 0-3 (used to set the two-organism defaults).

Modes: `<n> <seeds> <out>` pre-wired assemblies (fast proxy); `trained <n> <seeds> <out> <rng> [2|3]`
with real Hebbian training (space 3 = fixed synaptic budget); `local <center.json> <n> <seeds> <out> <rng>`.
Run from the repo root with PYTHONPATH=src:tools.
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np

SPACE = {
    "W_EE": (0.006, 0.03, "log"), "W_IE": (0.03, 0.15, "log"), "W_EI": (0.006, 0.03, "log"),
    "I_BG": (0.12, 0.30, "lin"), "I_PROBE": (0.4, 1.4, "lin"), "I_CUE": (1.2, 3.0, "lin"),
    "STP_U": (0.02, 0.2, "log"), "STP_TAU_F": (800.0, 3000.0, "log"), "km": (0.0, 0.6, "lin"),
    "gain": (1.0, 2.5, "lin"),
}
SPACE2 = {
    "W_EE": (0.008, 0.025, "log"), "W_IE": (0.03, 0.12, "log"), "W_EI": (0.008, 0.025, "log"),
    "I_BG": (0.15, 0.28, "lin"), "I_PROBE": (0.6, 1.3, "lin"), "I_CUE": (1.8, 3.0, "lin"),
    "STP_U": (0.015, 0.06, "log"), "STP_TAU_F": (1000.0, 3000.0, "log"), "km": (0.1, 0.6, "lin"),
    "W_MAX": (0.02, 0.06, "log"), "SCALE_RATE": (0.002, 0.03, "log"), "I_TRAIN": (1.2, 2.2, "lin"),
}
SPACE3 = {k: v for k, v in SPACE2.items() if k != "SCALE_RATE"}
SPACE3["W_EE"] = (0.008, 0.035, "log")


def sample(rng, space=None):
    space = space or SPACE
    c = {}
    for k, (lo, hi, kind) in space.items():
        c[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if kind == "log" else float(rng.uniform(lo, hi))
    return c


def apply(c):
    import proto_consciousness.cell_model as cm
    import proto_consciousness.two_organism_study as T
    for k in ("W_EE", "W_IE", "W_EI", "I_BG", "I_PROBE", "I_CUE", "W_MAX", "SCALE_RATE", "I_TRAIN"):
        if k in c:
            setattr(T, k, c[k])
    T.W_EE_FAR = c["W_EE"] * 0.19
    cm.STP_U, cm.STP_TAU_F = c["STP_U"], c["STP_TAU_F"]
    # resting efficacy at ~3 Hz for this U, tau_F so baseline coupling stays comparable
    d = np.exp(-333.0 / c["STP_TAU_F"])
    a = c["STP_U"] / (1 - d * (1 - c["STP_U"]))
    cm.STP_NORM = a + c["STP_U"] * (1 - a)
    cm.NEURON_E = replace(cm.NEURON_E, expr=dict(cm.NEURON_E.expr, km=c["km"]))
    cm.CELL_TYPES["neuron_E"] = cm.NEURON_E
    return cm, T


def evaluate(args):
    ci, c, seed, delay_ms = args
    cm, T = apply(c)
    T.T_CUE = (200.0, 450.0)
    T.T_DISTRACT = (1e9, 1e9 + 1)
    T.T_PROBE = (450.0 + delay_ms, 600.0 + delay_ms)
    T.T_END = T.T_PROBE[1] + 50.0
    pop = T.build_tissue(seed)
    same = pop.column[:, None] == pop.column[None, :]
    pop.w_ampa = np.where(pop.plastic & same, pop.w_ampa * c["gain"], pop.w_ampa)
    pop.w_ampa = np.where(pop.plastic & ~same, pop.w_ampa * 0.8, pop.w_ampa)
    r = T.Runner(pop, seed)
    off = lambda t: np.zeros(pop.n_patches, dtype=bool)  # noqa: E731
    rec0 = r.run(600.0, lambda t: 0.0, off)
    spont = float(rec0["rates"][8:].mean())
    if spont > 25 or not np.isfinite(spont):
        return {"ci": ci, "seed": seed, "spont": spont, "runaway": True}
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
    def paired(M):
        return float(np.mean([M[c, c] - np.mean([M[k, c] for k in range(4) if k != c]) for c in range(4)]))
    return {"ci": ci, "seed": seed, "spont": spont, "runaway": bool(maxr > 40 or spont > 15),
            "probe_paired_Hz": paired(P), "delay_paired_Hz": paired(D), "probe_mean_Hz": float(P.mean()),
            "delay_mean_Hz": float(D.mean()), "correct": float(np.mean(np.argmax(P, axis=1) == np.arange(4)))}


def evaluate_trained(args):
    ci, c, seed = args
    cm, T = apply(c)
    pop, tr = T.train(seed)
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
    def paired(M):
        return float(np.mean([M[c, c] - np.mean([M[k, c] for k in range(4) if k != c]) for c in range(4)]))
    dead = bool(P.mean() < 1.0)
    return {"ci": ci, "seed": seed, "train": tr, "runaway": bool(maxr > 40 or dead or tr["mean_rate_e"] > 15),
            "probe_paired_Hz": paired(P), "delay_paired_Hz": paired(D), "probe_mean_Hz": float(P.mean()),
            "delay_mean_Hz": float(D.mean()), "correct": float(np.mean(np.argmax(P, axis=1) == np.arange(4)))}


def main_trained(n, seeds, out, rng_seed, space="2"):
    rng = np.random.default_rng(rng_seed)
    configs = [sample(rng, SPACE2 if space == "2" else SPACE3) for _ in range(n)]
    if space == "3":
        for c in configs:
            c["SCALE_RATE"] = 0.0          # fixed budget: pure heterosynaptic normalisation
    tasks = [(i, c, s) for i, c in enumerate(configs) for s in seeds]
    res = []
    with ProcessPoolExecutor(2) as pool:
        for r in pool.map(evaluate_trained, tasks):
            res.append(r)
            with open(out, "w") as fh:
                json.dump({"configs": configs, "results": res}, fh)


if __name__ == "__main__" and sys.argv[1] == "trained":
    main_trained(int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")], sys.argv[4], int(sys.argv[5]), sys.argv[6] if len(sys.argv) > 6 else "2")
elif __name__ == "__main__" and sys.argv[1] not in ("local", "trained"):
    n = int(sys.argv[1]); seeds = [int(s) for s in sys.argv[2].split(",")]; out = sys.argv[3]
    rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
    configs = [sample(rng) for _ in range(n)]
    tasks = [(i, c, s, 600.0) for i, c in enumerate(configs) for s in seeds]
    t0 = time.perf_counter()
    res = []
    with ProcessPoolExecutor(2) as pool:
        for r in pool.map(evaluate, tasks):
            res.append(r)
            with open(out, "w") as fh:
                json.dump({"configs": configs, "results": res}, fh)
    print("done", time.perf_counter() - t0)



def main_local(center_path, n, seeds, out, rng_seed, sd=0.2):
    rng = np.random.default_rng(rng_seed)
    center = json.load(open(center_path))
    configs = [dict(center)]
    for _ in range(n - 1):
        c = {}
        for k, v in center.items():
            lo, hi, _ = SPACE2[k]
            c[k] = float(np.clip(v * rng.lognormal(0.0, sd), lo, hi))
        configs.append(c)
    tasks = [(i, c, s) for i, c in enumerate(configs) for s in seeds]
    res = []
    with ProcessPoolExecutor(2) as pool:
        for r in pool.map(evaluate_trained, tasks):
            res.append(r)
            with open(out, "w") as fh:
                json.dump({"configs": configs, "results": res}, fh)


if __name__ == "__main__" and sys.argv[1] == "local":
    main_local(sys.argv[2], int(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")], sys.argv[5], int(sys.argv[6]))
