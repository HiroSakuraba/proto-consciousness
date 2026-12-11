"""Experiment 2: geometry-preserving drift of the organism's internal map.

After Sylte, Kilias, Bartos & Sauer (Nat Commun 17:12243, 2026): CA1 place cells drift
over days while the population's internal geometry stays fixed; drift is a rotation plus
translation in state space, undoing it restores decoding, and rotation-like drift is the
kind a noisy downstream reader handles best.

The organism gets an internal map: a layer of N rate units that learns, from the
bioelectric sheet's voltage pattern, where along the body a disturbance (a graded
brownout) is. The map is a non-negative similarity-matching network (Hebbian
feedforward weights, anti-Hebbian lateral weights, homeostatic thresholds). Synaptic
turnover noise makes it drift. The arms compare coordinated drift (plasticity on),
random weight drift (plasticity frozen), a scrambled-tuning simulation, no drift, and a
novel input family. The analyses mirror the paper; a downstream reader then steers
rescue fuel to the decoded location.

Run ``python -m proto_consciousness.drift_geometry_study``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import bioelectric_study as bs

PLAN = bs.PLANS["sheet512"]
BINS = 16  # 2 columns each
PER_BIN = 8  # library positions per bin (every 0.25 column)
FAMILIES = ("brownout", "current")
TRIAL_NOISE_MV = 2.0
SD_FLOOR_MV = 2.0

N_UNITS = 200
ETA = 0.02  # learning rate while the map forms (pretraining)
TARGET_PV = 0.25  # session-20 PV correlation the post-pretraining learning rate is calibrated to
ETA_THETA = 0.02
TARGET_ACTIVE = 0.125  # homeostasis: each unit active on about 1 trial in 8
PRETRAIN_SESSIONS = 30
SESSIONS = 20
PLASTIC_TRIALS = 40
TEST_PER_BIN = 10
SIGMA_COORDINATED = 0.003  # design default; drift here is driven by learning itself
PCA_K = 6


# --------------------------------------------------------------------------------------
# inputs from the organism
# --------------------------------------------------------------------------------------
def input_library(seed: int = 0) -> dict:
    """Sheet voltage after a 3 h graded disturbance centred at each library position."""
    body = bs.new_body(PLAN, seed)
    cols = body.cols
    positions = np.arange(0, 2 * BINS, 2.0 / PER_BIN)
    lib = {}
    for family in FAMILIES:
        maps = []
        for c in positions:
            profile = np.exp(-((cols - c) / 3.0) ** 2)
            probe = body.copy()
            if family == "brownout":
                probe.fuel[:] = bs.NORMAL_FUEL * (1.0 - 0.98 * profile)
                probe.step(3)
            else:
                probe.step(3, extra=40.0 * profile)
            maps.append(probe.tissue.v.copy())
        maps = np.array(maps)
        lib[family] = {"maps": maps, "mu": maps.mean(0), "sd": np.maximum(maps.std(0), SD_FLOOR_MV)}
    return lib


# --------------------------------------------------------------------------------------
# the map layer
# --------------------------------------------------------------------------------------
@dataclass
class MapLayer:
    W: np.ndarray
    M: np.ndarray
    theta: np.ndarray

    @staticmethod
    def new(dim: int, rng: np.random.Generator) -> MapLayer:
        return MapLayer(rng.normal(0, 1 / np.sqrt(dim), (N_UNITS, dim)), np.eye(N_UNITS), np.zeros(N_UNITS))

    def respond(self, u: np.ndarray) -> np.ndarray:
        """Steady state of tau dy/dt = W u - theta - M y, with y >= 0 (projected gradient)."""
        h = self.W @ u - self.theta
        step = 1.0 / (np.abs(self.M).sum(1).max() + 1e-9)
        y = np.zeros(N_UNITS)
        for _ in range(60):
            y = np.maximum(y + step * (h - self.M @ y), 0.0)
        return y

    def learn(self, u: np.ndarray, y: np.ndarray, eta: float = ETA) -> None:
        self.W += eta * (np.outer(y, u) - self.W)
        self.M += 0.5 * eta * (np.outer(y, y) - self.M)
        self.theta += ETA_THETA * ((y > 0) - TARGET_ACTIVE)

    def jitter(self, sigma: float, rng: np.random.Generator) -> None:
        self.W += sigma * rng.normal(size=self.W.shape)
        noise = sigma * rng.normal(size=self.M.shape)
        self.M += 0.5 * (noise + noise.T)


def _trial(lib: dict, family: str, b: int, rng: np.random.Generator) -> np.ndarray:
    f = lib[family]
    i = rng.integers(PER_BIN * b, PER_BIN * (b + 1))
    return (f["maps"][i] + rng.normal(0, TRIAL_NOISE_MV, f["maps"].shape[1]) - f["mu"]) / f["sd"]


def _session(layer: MapLayer, lib: dict, family: str, rng: np.random.Generator, *, learn: bool,
             sigma: float, eta: float = ETA) -> tuple[np.ndarray, np.ndarray]:
    for _ in range(PLASTIC_TRIALS):
        u = _trial(lib, family, int(rng.integers(BINS)), rng)
        y = layer.respond(u)
        if learn:
            layer.learn(u, y, eta)
        if sigma > 0:
            layer.jitter(sigma, rng)
    labels = np.repeat(np.arange(BINS), TEST_PER_BIN)
    rng.shuffle(labels)
    X = np.array([layer.respond(_trial(lib, family, int(b), rng)) for b in labels])
    return X, labels


def simulate(arm: str, seed: int, lib: dict, sigma: float, eta: float = ETA) -> list[tuple[np.ndarray, np.ndarray]]:
    """Test responses (trials x units) and labels for each of the SESSIONS sessions."""
    rng = np.random.default_rng(seed)
    layer = MapLayer.new(lib["brownout"]["maps"].shape[1], rng)
    for _ in range(PRETRAIN_SESSIONS):
        _session(layer, lib, "brownout", rng, learn=True, sigma=0.0)
    family = "current" if arm == "novel" else "brownout"
    learn = arm in ("coordinated", "novel")
    noise = 0.0 if arm == "stable" else sigma
    return [_session(layer, lib, family, rng, learn=learn, sigma=noise, eta=eta) for _ in range(SESSIONS)]


def scrambled(base: list[tuple[np.ndarray, np.ndarray]], step_bins: float, seed: int) -> list:
    """The paper's random-drift simulation: each unit's session-1 tuning curve walks
    independently in place-field position and peak amplitude; trial noise is resampled
    from session-1 residuals."""
    rng = np.random.default_rng(seed + 777)
    X1, lab1 = base[0]
    T1 = tuning(X1, lab1)
    resid = X1 - T1[:, lab1].T
    n = T1.shape[0]
    shift = np.zeros(n)
    amp = np.zeros(n)
    grid = np.arange(BINS)
    out = []
    for k in range(SESSIONS):
        if k > 0:
            shift += rng.normal(0, step_bins, n)
            amp += rng.normal(0, 0.1, n)
        Tk = np.array([np.interp(grid - shift[i], grid, T1[i]) for i in range(n)]) * np.exp(amp)[:, None]
        labels = np.repeat(np.arange(BINS), TEST_PER_BIN)
        rng.shuffle(labels)
        rows = rng.integers(0, X1.shape[0], len(labels))
        out.append((np.maximum(Tk[:, labels].T + resid[rows], 0.0), labels))
    return out


# --------------------------------------------------------------------------------------
# analyses
# --------------------------------------------------------------------------------------
def tuning(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.array([X[labels == b].mean(0) for b in range(BINS)]).T  # units x bins


def pv_correlation(T1: np.ndarray, Tk: np.ndarray) -> float:
    vals = []
    for p in range(BINS):
        a, b = T1[:, p], Tk[:, p]
        if a.std() > 0 and b.std() > 0:
            vals.append(np.corrcoef(a, b)[0, 1])
    return float(np.mean(vals)) if vals else 0.0


def stable_fraction(T1: np.ndarray, Tk: np.ndarray) -> float:
    ok = (T1.std(1) > 0) & (Tk.std(1) > 0)
    r = [np.corrcoef(T1[i], Tk[i])[0, 1] for i in np.where(ok)[0]]
    return float(np.mean(np.array(r) >= 0.7)) if r else 0.0


class GaussianNB:
    def fit(self, X, y):
        self.mu = np.array([X[y == b].mean(0) for b in range(BINS)])
        self.var = np.array([X[y == b].var(0) for b in range(BINS)]).mean(0) + 1e-3
        return self

    def predict(self, X):
        ll = -(((X[:, None, :] - self.mu[None]) ** 2) / self.var).sum(2)
        return ll.argmax(1)


def mae(pred, y) -> float:
    return float(np.mean(np.abs(pred - y)))


def _edge_angles(T: np.ndarray) -> np.ndarray:
    E = np.diff(T, axis=1)
    E = E / np.maximum(np.linalg.norm(E, axis=0), 1e-12)
    A = np.arccos(np.clip(E.T @ E, -1, 1))
    return A[np.triu_indices(A.shape[0], 1)]


def _local_angles(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    bases = []
    for b in range(BINS):
        Z = X[labels == b] - X[labels == b].mean(0)
        u = np.linalg.svd(Z, full_matrices=False)[2][:2].T
        bases.append(u)
    out = []
    for b in range(BINS - 1):
        s = np.clip(np.linalg.svd(bases[b].T @ bases[b + 1], compute_uv=False), -1, 1)
        out.append(np.arccos(s).mean())
    return np.array(out)


def _lifetimes(X: np.ndarray) -> np.ndarray:
    from ripser import ripser

    dgms = ripser(X, maxdim=1)["dgms"]
    vecs = []
    for d, size in zip(dgms, (BINS * TEST_PER_BIN, 20)):
        life = np.sort(np.nan_to_num(d[:, 1] - d[:, 0], posinf=0.0))[::-1][:size]
        vecs.append(np.pad(life, (0, size - len(life))))
    return np.concatenate(vecs)


def _split_halves(X, labels):
    idx_a, idx_b = [], []
    for b in range(BINS):
        ii = np.where(labels == b)[0]
        idx_a += list(ii[::2])
        idx_b += list(ii[1::2])
    return (X[idx_a], labels[idx_a]), (X[idx_b], labels[idx_b])


def _shuffle_units(X, labels, rng):
    """Completely shuffled map: each unit independently gets a random assignment of its
    bin responses to bins (the k-th trial of bin b takes the k-th trial of bin perm[b])."""
    order = {b: np.where(labels == b)[0] for b in range(BINS)}
    rank = np.zeros(len(labels), dtype=int)
    for b in range(BINS):
        rank[order[b]] = np.arange(len(order[b]))
    Xs = np.empty_like(X)
    for i in range(X.shape[1]):
        perm = rng.permutation(BINS)
        src = np.array([order[perm[b]][rank[j] % len(order[perm[b]])] for j, b in enumerate(labels)])
        Xs[:, i] = X[src, i]
    return Xs


def _normalised(diff_k: float, diff_within: float, diff_shuffle: float) -> float:
    span = diff_shuffle - diff_within
    if span < 0.05 * max(diff_shuffle, 1e-12):
        return float("nan")  # shuffling does not change this measure: it cannot discriminate here
    return float((diff_k - diff_within) / span)


HAVE_RIPSER = importlib.util.find_spec("ripser") is not None  # optional: pip install .[geometry]


def geometry(sessions: list, seed: int, homology: bool = True) -> dict:
    """Edge-angle, local-subspace and persistence dissimilarity of each session to session 1,
    scaled 0 (within-session: odd versus even trials) to 1 (completely shuffled map).
    Every comparison uses half-sessions, so all terms carry the same trial noise."""
    warnings.filterwarnings("ignore", module="ripser")
    homology = homology and HAVE_RIPSER
    rng = np.random.default_rng(seed + 99)
    halves = [_split_halves(X, lab) for X, lab in sessions]
    (Xa1, la1), (Xb1, lb1) = halves[0]
    Xs, ls = _shuffle_units(Xa1, la1, rng), la1
    out = {"edge": [], "subspace": [], "homology": []}

    def edge(X, lab):
        return _edge_angles(tuning(X, lab))

    ref_e, ref_s = edge(Xb1, lb1), _local_angles(Xb1, lb1)
    e_within = np.abs(edge(Xa1, la1) - ref_e).mean()
    e_shuffle = np.abs(edge(Xs, ls) - ref_e).mean()
    s_within = np.abs(_local_angles(Xa1, la1) - ref_s).mean()
    s_shuffle = np.abs(_local_angles(Xs, ls) - ref_s).mean()
    if homology:
        ref_h = _lifetimes(Xb1)
        h_within = np.abs(_lifetimes(Xa1) - ref_h).sum()
        h_shuffle = np.abs(_lifetimes(Xs) - ref_h).sum()
    for (Xa, la), _ in halves:
        out["edge"].append(_normalised(np.abs(edge(Xa, la) - ref_e).mean(), e_within, e_shuffle))
        out["subspace"].append(_normalised(np.abs(_local_angles(Xa, la) - ref_s).mean(), s_within, s_shuffle))
        if homology:
            out["homology"].append(_normalised(np.abs(_lifetimes(Xa) - ref_h).sum(), h_within, h_shuffle))
    return out


def _pca(T: np.ndarray, k: int = PCA_K):
    """PCA of the bin means (rows = bins)."""
    mean = T.mean(1, keepdims=True)
    Z = (T - mean).T
    scale = np.linalg.norm(Z)
    Z = Z / max(scale, 1e-12)
    basis = np.linalg.svd(Z, full_matrices=False)[2][:k].T  # units x k
    return mean[:, 0], scale, basis


def align(sessions: list) -> list:
    """Translate, scale and rotate each session onto session 1 inside the top-k PCA
    subspace, then project back into session-1 unit space."""
    X1, l1 = sessions[0]
    m1, s1, B1 = _pca(tuning(X1, l1))
    T1p = ((tuning(X1, l1).T - m1) / s1) @ B1
    out = []
    for Xk, lk in sessions:
        mk, sk, Bk = _pca(tuning(Xk, lk))
        Tkp = ((tuning(Xk, lk).T - mk) / sk) @ Bk
        U, _, Vt = np.linalg.svd(Tkp.T @ T1p)
        R = U @ Vt
        aligned = (((Xk - mk) / sk) @ Bk @ R) @ B1.T * s1 + m1
        out.append((aligned, lk))
    return out


def decomposition(sessions: list) -> dict:
    X1, l1 = sessions[0]
    T1 = tuning(X1, l1)
    m1, s1, B1 = _pca(T1)
    rot, trans, scale = [], [], []
    for Xk, lk in sessions:
        Tk = tuning(Xk, lk)
        mk, sk, Bk = _pca(Tk)
        angles = np.arccos(np.clip(np.linalg.svd(B1.T @ Bk, compute_uv=False), -1, 1))
        rot.append(float(np.degrees(angles.mean())))
        trans.append(float(np.linalg.norm(mk - m1) / len(m1)))
        scale.append(float(sk / s1))
    return {"rotation_deg": rot, "translation": trans, "scaling": scale}


def null_potent(sessions: list) -> dict:
    """Share of drift in the session-1 decoder's null space, and the share of potent-space
    drift explained by the similarity transform (alignment)."""
    X1, l1 = sessions[0]
    Y = np.eye(BINS)[l1]
    Xc = X1 - X1.mean(0)
    Wd = np.linalg.solve(Xc.T @ Xc + 1e-1 * np.eye(Xc.shape[1]), Xc.T @ (Y - Y.mean(0))).T  # bins x units
    Q = np.linalg.svd(Wd, full_matrices=False)[2].T  # units x rank
    T1 = tuning(X1, l1)
    aligned = align(sessions)
    null_share, explained = [], []
    for (Xk, lk), (Ak, _) in zip(sessions[1:], aligned[1:]):
        D = tuning(Xk, lk) - T1
        pot = Q @ (Q.T @ D)
        null_share.append(float(1 - (pot ** 2).sum() / max((D ** 2).sum(), 1e-12)))
        res = Q @ (Q.T @ (tuning(Ak, lk) - T1))
        explained.append(float(1 - (res ** 2).sum() / max((pot ** 2).sum(), 1e-12)))
    return {"null_share": float(np.mean(null_share)), "potent_explained_by_similarity": float(np.mean(explained))}


# --------------------------------------------------------------------------------------
# reader and behaviour
# --------------------------------------------------------------------------------------
def delivered(pred: np.ndarray, y: np.ndarray) -> float:
    """Share of a rescue pulse, aimed at the decoded bin, that lands on the true bin."""
    return float(np.mean(np.exp(-(((pred - y) / 1.5) ** 2))))


def online_reader(sessions: list, feedback: float, seed: int) -> list[float]:
    """Normalised-LMS linear reader, initialised on session 1, updated on the trials where
    ground truth arrives (fraction ``feedback``). Returns delivered share per session."""
    rng = np.random.default_rng(seed + 5)
    X1, l1 = sessions[0]
    Y = np.eye(BINS)[l1]
    A = np.hstack([X1, np.ones((len(X1), 1))])
    Wr = np.linalg.solve(A.T @ A + 1e-1 * np.eye(A.shape[1]), A.T @ Y).T
    out = []
    for Xk, lk in sessions:
        hits = []
        for x, y in zip(Xk, lk):
            a = np.append(x, 1.0)
            pred = int(np.argmax(Wr @ a))
            hits.append(np.exp(-(((pred - y) / 1.5) ** 2)))
            if rng.random() < feedback:
                Wr += 0.5 * np.outer(np.eye(BINS)[y] - Wr @ a, a) / (a @ a + 1.0)
        out.append(float(np.mean(hits)))
    return out


def oracle_noise_test(sessions: list, seed: int) -> dict:
    """Paper Fig. 5: drift by a known matrix, compensated by its exact inverse, with input noise."""
    rng = np.random.default_rng(seed + 11)
    X, y = sessions[0]
    Xc = X - X.mean(0)
    n = X.shape[1]
    Y = np.eye(BINS)[y]
    Wd = np.linalg.solve(Xc.T @ Xc + 1e-1 * np.eye(n), Xc.T @ (Y - Y.mean(0)))
    sd = Xc.std()
    pcs = np.linalg.svd(Xc, full_matrices=False)[2][:2]

    def err(Minv, sigma):
        noise = rng.normal(0, sigma * sd, Xc.shape)
        pred = ((Xc + noise @ Minv.T) @ Wd).argmax(1)  # reader applies the inverse to noisy input
        return mae(pred, y)

    sigmas = (0.0, 0.25, 0.5, 0.75, 1.0)
    Q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    curves = {"rotation": [err(Q.T, s) for s in sigmas]}
    for k in (0.9, 1.0):
        S = np.eye(n) + k * np.outer(pcs[0], pcs[1])
        curves[f"shear_{k}"] = [err(np.linalg.inv(S), s) for s in sigmas]
    devs, errs = [], []
    for _ in range(200):
        kappa = rng.uniform(1.0, 10.0)
        U = np.linalg.qr(rng.normal(size=(n, n)))[0]
        V = np.linalg.qr(rng.normal(size=(n, n)))[0]
        s = np.exp(rng.uniform(-np.log(kappa), 0, n))
        s = s / np.sqrt(np.mean(s ** 2))
        M = U @ np.diag(s) @ V.T
        devs.append(float(np.linalg.norm(M.T @ M - np.eye(n)) / np.sqrt(n)))
        errs.append(err(V @ np.diag(1 / s) @ U.T, 1.0))
    beta = float(np.polyfit(devs, errs, 1)[0])
    return {"sigmas": list(sigmas), "curves": curves, "random_matrices": {"slope_error_per_deviation": beta,
            "corr": float(np.corrcoef(devs, errs)[0, 1])}}


# --------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = input_library(0)
    return _LIB


def analyse(arm: str, sessions: list, seed: int, homology: bool = True) -> dict:
    X1, l1 = sessions[0]
    T1 = tuning(X1, l1)
    nb = GaussianNB().fit(X1, l1)
    shuffled_mae = []
    rng = np.random.default_rng(seed + 3)
    aligned = align(sessions)
    res = {"arm": arm, "seed": seed, "pv": [], "stable": [], "mae": [], "mae_aligned": [], "pv_aligned": [],
           "active_units": int((T1.max(1) > 0).sum())}
    for (Xk, lk), (Ak, _) in zip(sessions, aligned):
        Tk = tuning(Xk, lk)
        res["pv"].append(pv_correlation(T1, Tk))
        res["stable"].append(stable_fraction(T1, Tk))
        res["mae"].append(mae(nb.predict(Xk), lk))
        res["mae_aligned"].append(mae(nb.predict(Ak), lk))
        res["pv_aligned"].append(pv_correlation(T1, tuning(Ak, lk)))
        shuffled_mae.append(mae(nb.predict(Xk), rng.permutation(lk)))
    res["mae_shuffle"] = float(np.mean(shuffled_mae))
    res["geometry"] = geometry(sessions, seed, homology)
    res["decomposition"] = decomposition(sessions)
    res["null_potent"] = null_potent(sessions)
    res["reader"] = {f"{f:g}": online_reader(sessions, f, seed) for f in (0.0, 0.02, 0.05, 0.1, 0.25)}
    return res


def _run_arm(args) -> dict:
    arm, seed, sigma, step, eta = args
    lib = _lib()
    if arm == "scrambled":
        sessions = scrambled(simulate("stable", seed, lib, 0.0), step, seed)
    else:
        sessions = simulate(arm, seed, lib, sigma, eta)
    out = analyse(arm, sessions, seed)
    if arm == "stable":
        out["oracle"] = oracle_noise_test(sessions, seed)
    if arm == "novel":
        # Reverse comparison: every session against the novel family's own last session.
        out["geometry_reverse"] = geometry(sessions[::-1], seed + 1)["edge"][::-1]
        fam = simulate("coordinated", seed, lib, sigma, eta)
        both = [fam[-1], sessions[-1]]
        out["familiar_vs_novel_edge"] = geometry(both, seed + 2, homology=False)["edge"][1]
    return out


def calibrate_eta(sigma: float, target_pv: float = TARGET_PV) -> float:
    """Post-pretraining learning rate giving the coordinated arm a session-20 PV
    correlation near ``target_pv`` on calibration seeds 0-3 (bisection on log eta)."""
    lib = _lib()
    lo, hi = np.log(0.0005), np.log(ETA)
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        pv = np.mean([pv_correlation(tuning(*s[0]), tuning(*s[-1]))
                      for s in (simulate("coordinated", seed, lib, sigma, float(np.exp(mid))) for seed in range(4))])
        lo, hi = (mid, hi) if pv > target_pv else (lo, mid)
    return float(np.exp(0.5 * (lo + hi)))


def calibrate_frozen(target_pv: float) -> float:
    """Synaptic noise for the frozen arm that matches the coordinated arm's session-20 PV
    decorrelation on calibration seeds 0-3 (bisection on log sigma)."""
    lib = _lib()
    lo, hi = np.log(0.005), np.log(2.0)
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        pv = np.mean([pv_correlation(tuning(*s[0]), tuning(*s[-1]))
                      for s in (simulate("frozen", seed, lib, float(np.exp(mid))) for seed in range(4))])
        lo, hi = (mid, hi) if pv > target_pv else (lo, mid)
    return float(np.exp(0.5 * (lo + hi)))


def calibrate_scramble(sigma: float, target_pv: float) -> float:
    lib = _lib()
    base = [simulate("stable", seed, lib, 0.0) for seed in range(4)]
    lo, hi = 0.0, 8.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        pv = np.mean([pv_correlation(tuning(*s[0]), tuning(*s[-1]))
                      for s in (scrambled(b, mid, seed) for seed, b in enumerate(base))])
        lo, hi = (mid, hi) if pv > target_pv else (lo, mid)
    return 0.5 * (lo + hi)


def rank_average(x: np.ndarray) -> np.ndarray:
    """Ranks with ties given their average rank (as Spearman's correlation requires)."""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x), dtype=float)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return np.bincount(inverse, ranks)[inverse] / counts[inverse]


def bio_turnover(seeds: int = 8, rates=(0.005, 0.01, 0.02, 0.05), days: int = 30) -> dict:
    """Section 3.7: does the bioelectric body plan survive cell replacement? Each day a
    fraction of trunk cells is replaced by a copy of a random neighbour (relational) or
    by a naive cell."""
    out = {}
    w, h = PLAN.width, PLAN.height
    nb = [[j for j, ok in ((i - 1, i % w > 0), (i + 1, i % w < w - 1), (i - w, i // w > 0), (i + w, i // w < h - 1)) if ok]
          for i in range(w * h)]
    for rule in ("neighbour_copy", "naive"):
        for rate in rates:
            rows = []
            for s in range(seeds):
                seed = 30_000 + s
                rng = np.random.default_rng(seed + 123)
                body = bs.new_body(PLAN, seed)
                t = body.tissue
                trunk = np.where(body.cols >= PLAN.head_cols)[0]
                for _ in range(days):
                    for cell in rng.choice(trunk, size=int(round(rate * len(trunk))), replace=False):
                        if rule == "neighbour_copy":
                            src = nb[cell][rng.integers(len(nb[cell]))]
                            for name in ("v", "x", "s", "r", "c"):
                                getattr(t, name)[cell] = getattr(t, name)[src]
                        else:
                            t.v[cell], t.x[cell], t.s[cell] = -40.0, 0.5, float(t.s[trunk].mean())
                    body.step(24)
                cols = body.cols
                trunk_cells = cols >= PLAN.head_cols
                ranks_c = rank_average(cols[trunk_cells])  # columns repeat, so ties need average ranks
                ranks_s = rank_average(t.s[trunk_cells])
                fidelity = float(np.corrcoef(ranks_c, ranks_s)[0, 1])  # Spearman rho, signal vs column
                grown = bs.regenerate(bs.cut(body, PLAN.cut))
                rows.append({"fidelity": fidelity, "intact": bs.morphology(body)["label"],
                             "regeneration": bs.morphology(grown)["label"]})
            out[f"{rule}/{rate}"] = {"fidelity": float(np.mean([r["fidelity"] for r in rows])),
                                     "intact_one_head": float(np.mean([r["intact"] == "one_head" for r in rows])),
                                     "regen_one_head": float(np.mean([r["regeneration"] == "one_head" for r in rows]))}
    return out


def summarise(rows: list[dict]) -> dict:
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        sub = [r for r in rows if r["arm"] == arm]

        def m(key):
            return [float(np.mean([r[key][k] for r in sub])) for k in range(SESSIONS)]

        geo = {g: [float(np.nanmean([r["geometry"][g][k] for r in sub])) for k in range(SESSIONS)]
               for g in ("edge", "subspace", "homology") if sub[0]["geometry"][g]}
        dec = {d: [float(np.mean([r["decomposition"][d][k] for r in sub])) for k in range(SESSIONS)]
               for d in ("rotation_deg", "translation", "scaling")}
        reader = {f: float(np.mean([np.mean(r["reader"][f][10:]) for r in sub])) for f in sub[0]["reader"]}
        out[arm] = {"seeds": len(sub), "active_units": float(np.mean([r["active_units"] for r in sub])),
                    "pv": m("pv"), "stable": m("stable"), "mae": m("mae"), "mae_aligned": m("mae_aligned"),
                    "pv_aligned": m("pv_aligned"), "mae_shuffle": float(np.mean([r["mae_shuffle"] for r in sub])),
                    "geometry": geo, "decomposition": dec,
                    "null_share": float(np.mean([r["null_potent"]["null_share"] for r in sub])),
                    "potent_explained": float(np.mean([r["null_potent"]["potent_explained_by_similarity"] for r in sub])),
                    "reader_late_delivered": reader,
                    "session20_pv_by_seed": [r["pv"][-1] for r in sub],
                    "session20_edge_by_seed": [r["geometry"]["edge"][-1] for r in sub],
                    "session20_mae_aligned_by_seed": [r["mae_aligned"][-1] for r in sub]}
        if arm == "novel":
            out[arm]["geometry_reverse"] = [float(np.nanmean([r["geometry_reverse"][k] for r in sub]))
                                            for k in range(SESSIONS)]
            out[arm]["familiar_vs_novel_edge"] = float(np.mean([r["familiar_vs_novel_edge"] for r in sub]))
        if arm == "stable":
            o = [r["oracle"] for r in sub]
            out[arm]["oracle"] = {"sigmas": o[0]["sigmas"],
                                  "curves": {k: [float(np.mean([x["curves"][k][i] for x in o]))
                                                 for i in range(len(o[0]["sigmas"]))] for k in o[0]["curves"]},
                                  "slope_error_per_deviation": float(np.mean([x["random_matrices"]["slope_error_per_deviation"] for x in o])),
                                  "corr": float(np.mean([x["random_matrices"]["corr"] for x in o]))}
    return out


def mixed_model(rows: list[dict]) -> dict:
    """PV correlation on standardised rotation, translation and scaling, with seed fixed
    effects (coordinated arm, sessions 2-20)."""
    sub = [r for r in rows if r["arm"] == "coordinated"]
    feats, target, groups = [], [], []
    for r in sub:
        d = r["decomposition"]
        for k in range(1, SESSIONS):
            feats.append([d["rotation_deg"][k], d["translation"][k], d["scaling"][k]])
            target.append(r["pv"][k])
            groups.append(r["seed"])
    F = np.array(feats)
    F = (F - F.mean(0)) / np.maximum(F.std(0), 1e-12)
    G = np.array(groups)
    dummies = (G[:, None] == np.unique(G)[None]).astype(float)
    A = np.hstack([F, dummies])
    coef = np.linalg.lstsq(A, np.array(target), rcond=None)[0]
    return {"beta_rotation": float(coef[0]), "beta_translation": float(coef[1]), "beta_scaling": float(coef[2])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-turnover", action="store_true")
    args = parser.parse_args()
    sigma = SIGMA_COORDINATED
    eta = calibrate_eta(sigma)
    target = float(np.mean([pv_correlation(tuning(*s[0]), tuning(*s[-1]))
                            for s in (simulate("coordinated", seed, _lib(), sigma, eta) for seed in range(4))]))
    sigma_frozen = calibrate_frozen(target)
    step = calibrate_scramble(sigma, target)
    cal = {"eta_after_pretraining": eta, "target_session20_pv": target, "sigma_coordinated": sigma, "sigma_frozen": sigma_frozen,
           "scramble_step_bins": step}
    jobs = [(arm, 30_000 + s, sigma_frozen if arm == "frozen" else sigma, step, eta)
            for arm in ("coordinated", "frozen", "scrambled", "stable", "novel") for s in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(_run_arm, jobs, chunksize=1))
    out = {"calibration": cal, "summary": summarise(rows), "mixed_model": mixed_model(rows),
           "rows": rows}
    if not args.no_turnover:
        out["bio_turnover"] = bio_turnover()
    out["predictions"] = score_predictions(out)
    print(json.dumps(out, default=float))



# --------------------------------------------------------------------------------------
# pre-registered predictions (design section 3.6), shared comparison format
# --------------------------------------------------------------------------------------
def _boot(values, samples: int = 2000, seed: int = 64249) -> list[float]:
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if len(v) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    means = np.sort([rng.choice(v, len(v)).mean() for _ in range(samples)])
    return [float(means[int(0.025 * samples)]), float(means[int(0.975 * samples)])]


def score_predictions(out: dict) -> dict:
    S, rows, mm = out["summary"], out["rows"], out["mixed_model"]
    A, B, C, D, E = (S[k] for k in ("coordinated", "frozen", "scrambled", "stable", "novel"))

    def last(arm, key):
        return [r[key][-1] for r in rows if r["arm"] == arm]

    def edge_last(arm):
        return [r["geometry"]["edge"][-1] for r in rows if r["arm"] == arm]

    def aligned_ratio(arm):
        return [r["mae_aligned"][-1] / max(r["mae_aligned"][0], 1e-9) for r in rows if r["arm"] == arm]

    pv_a, mae_a, edge_a = last("coordinated", "pv"), last("coordinated", "mae"), edge_last("coordinated")
    p21 = {"pv_below_0.4": bool(np.mean(pv_a) < 0.4), "decoder_near_chance": bool(np.mean(mae_a) >= 0.8 * A["mae_shuffle"]),
           "edge_below_0.3": bool(np.mean(edge_a) < 0.3)}
    p22 = {"frozen_edge_above_0.6": bool(np.nanmean(edge_last("frozen")) > 0.6),
           "scrambled_edge_above_0.6": bool(np.nanmean(edge_last("scrambled")) > 0.6)}
    p23 = {"coordinated_recovered": bool(np.mean(aligned_ratio("coordinated")) <= 1.25),
           "frozen_not_recovered": bool(np.mean(aligned_ratio("frozen")) > 1.25),
           "scrambled_not_recovered": bool(np.mean(aligned_ratio("scrambled")) > 1.25)}
    dec = A["decomposition"]
    p24 = {"rotation_grows": bool(dec["rotation_deg"][-1] > dec["rotation_deg"][1]),
           "translation_grows": bool(dec["translation"][-1] > dec["translation"][1]),
           "scaling_flat": bool(abs(dec["scaling"][-1] - 1.0) < 0.1),
           "rotation_strongest": bool(abs(mm["beta_rotation"]) >= max(abs(mm["beta_translation"]), abs(mm["beta_scaling"])))}
    early_novel = float(np.nanmean(E["geometry"]["edge"][1:4]))
    early_fam = float(np.nanmean(A["geometry"]["edge"][1:4]))
    p25 = {"novel_unstable_early": bool(early_novel > early_fam + 0.1),
           "novel_settles_late": bool(np.nanmean(E["geometry_reverse"][14:19]) < 0.2),
           "novel_differs_from_familiar": bool(E["familiar_vs_novel_edge"] > 0.5)}
    o = D["oracle"]
    rot, sh = np.array(o["curves"]["rotation"]), np.array(o["curves"]["shear_1.0"])
    p26 = {"rotation_beats_shear_under_noise": bool(np.mean(rot[2:]) < np.mean(sh[2:])),
           "error_rises_with_deviation": bool(o["slope_error_per_deviation"] > 0)}

    def needed(arm):
        ref = D["reader_late_delivered"]["0"]
        for f in ("0", "0.02", "0.05", "0.1", "0.25"):
            if S[arm]["reader_late_delivered"][f] >= 0.9 * ref:
                return float(f)
        return None

    need = {arm: needed(arm) for arm in ("coordinated", "frozen", "scrambled")}
    p27 = {"coordinated_reaches_within_10pct": need["coordinated"] is not None,
           "coordinated_needs_less": bool(need["coordinated"] is not None and all(
               need[a] is None or need[a] > need["coordinated"] for a in ("frozen", "scrambled"))),
           "coordinated_best_at_every_f": bool(all(
               A["reader_late_delivered"][f] > max(B["reader_late_delivered"][f], C["reader_late_delivered"][f])
               for f in A["reader_late_delivered"]))}
    return {
        "P2.1": {"estimate": {"pv_s20": float(np.mean(pv_a)), "mae_s20": float(np.mean(mae_a)),
                              "mae_chance": A["mae_shuffle"], "edge_s20": float(np.nanmean(edge_a))},
                 "interval_95": {"pv_s20": _boot(pv_a), "edge_s20": _boot(edge_a)}, "parts": p21, "pass": all(p21.values())},
        "P2.2": {"estimate": {"frozen_edge_s20": float(np.nanmean(edge_last("frozen"))),
                              "scrambled_edge_s20": float(np.nanmean(edge_last("scrambled")))},
                 "interval_95": {"frozen_edge_s20": _boot(edge_last("frozen")), "scrambled_edge_s20": _boot(edge_last("scrambled"))},
                 "parts": p22, "pass": all(p22.values())},
        "P2.3": {"estimate": {a: float(np.mean(aligned_ratio(a))) for a in ("coordinated", "frozen", "scrambled")},
                 "interval_95": {a: _boot(aligned_ratio(a)) for a in ("coordinated", "frozen", "scrambled")},
                 "note": "aligned decoder error at session 20 / aligned session 1", "parts": p23, "pass": all(p23.values())},
        "P2.4": {"estimate": {**{k: [dec[k][1], dec[k][-1]] for k in dec}, **mm}, "parts": p24, "pass": all(p24.values())},
        "P2.5": {"estimate": {"novel_edge_s2_4": early_novel, "familiar_edge_s2_4": early_fam,
                              "novel_reverse_s15_19": float(np.nanmean(E["geometry_reverse"][14:19])),
                              "familiar_vs_novel": E["familiar_vs_novel_edge"]}, "parts": p25, "pass": all(p25.values())},
        "P2.6": {"estimate": {"rotation": o["curves"]["rotation"], "shear_1.0": o["curves"]["shear_1.0"],
                              "slope": o["slope_error_per_deviation"]}, "parts": p26, "pass": all(p26.values())},
        "P2.7": {"estimate": {"feedback_needed": need, "late_delivered": {a: S[a]["reader_late_delivered"]
                                                                          for a in ("coordinated", "frozen", "scrambled", "stable")}},
                 "parts": p27, "pass": bool(p27["coordinated_reaches_within_10pct"] and p27["coordinated_needs_less"])},
    }


if __name__ == "__main__":
    main()
