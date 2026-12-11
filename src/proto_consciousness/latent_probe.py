"""One probe for a latent space, applied the same way to any level of the organism.

Given samples x features (neural population vectors, cell-type feature vectors, or glial
state vectors), the probe reports:
- ``participation_ratio``: (sum lambda)^2 / sum lambda^2 of the covariance spectrum, the
  effective number of dimensions the data spread over;
- ``dim90``: principal components needed for 90% of the variance;
- ``twonn``: intrinsic dimension from nearest-neighbour distance ratios (Facco et al. 2017),
  which, unlike PCA, also sees curved low-dimensional structure;
- ``decode``: cross-validated nearest-centroid accuracy for a task label, against chance;
- ``rsa_stability``: when several independent organisms (seeds) give condition means, the mean
  Spearman correlation of their representational dissimilarity matrices. A latent space that
  is a property of the organism (not of one instance's wiring) shows up as RDMs that agree
  across seeds even though the individual cells differ.

A level "has a latent space" in this sense when it is low-dimensional relative to its number
of features, carries the task variable, and its geometry repeats across organisms.
"""

from __future__ import annotations

import numpy as np


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return np.bincount(inv, r)[inv] / cnt[inv]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1])


def standardize(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0)
    keep = sd > 1e-12
    return (x[:, keep] - x[:, keep].mean(axis=0)) / sd[keep]


def spectrum(x: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=0)
    s = np.linalg.svd(xc, compute_uv=False)
    return s ** 2 / max(len(x) - 1, 1)


def participation_ratio(x: np.ndarray) -> float:
    lam = spectrum(x)
    return float(lam.sum() ** 2 / max((lam ** 2).sum(), 1e-300))


def dim90(x: np.ndarray) -> int:
    lam = spectrum(x)
    c = np.cumsum(lam) / max(lam.sum(), 1e-300)
    return int(np.searchsorted(c, 0.90) + 1)


def twonn(x: np.ndarray, discard: float = 0.1) -> float:
    """Facco et al. 2017 TWO-NN intrinsic dimension (duplicates removed)."""
    x = np.unique(np.round(x, 9), axis=0)
    if len(x) < 8:
        return float("nan")
    d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    part = np.sort(d2, axis=1)[:, :2]
    r1, r2 = np.sqrt(part[:, 0]), np.sqrt(part[:, 1])
    ok = r1 > 0
    mu = np.sort(r2[ok] / r1[ok])
    n = len(mu)
    keep = int(n * (1 - discard))
    if keep < 5:
        return float("nan")
    f = np.arange(1, n + 1) / n
    xs, ys = np.log(mu[:keep]), -np.log(1 - f[:keep])
    return float((xs * ys).sum() / max((xs * xs).sum(), 1e-300))


def decode(x: np.ndarray, labels: np.ndarray, groups: np.ndarray | None = None, folds: int = 5,
           seed: int = 0) -> dict:
    """Cross-validated nearest-centroid decoding (leave-one-group-out when groups are given)."""
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) < 2:
        return {"accuracy": float("nan"), "chance": float("nan")}
    if groups is None:
        rng = np.random.default_rng(seed)
        groups = rng.integers(0, folds, len(labels))
    correct = []
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        if not te.any() or len(np.unique(labels[tr])) < len(classes):
            continue
        mu = np.array([x[tr & (labels == c)].mean(axis=0) for c in classes])
        sd = x[tr].std(axis=0) + 1e-9
        d = (((x[te][:, None, :] - mu[None]) / sd) ** 2).sum(-1)
        correct.extend(classes[np.argmin(d, axis=1)] == labels[te])
    chance = float(max(np.mean(labels == c) for c in classes))
    return {"accuracy": float(np.mean(correct)) if correct else float("nan"), "chance": chance}


def rdm(means: np.ndarray) -> np.ndarray:
    z = standardize(means) if means.shape[0] > 2 else means
    d = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)
    iu = np.triu_indices(len(means), 1)
    return d[iu]


def rsa_stability(per_seed_means: list[np.ndarray]) -> float:
    """Mean pairwise Spearman correlation of condition RDMs across independent organisms."""
    rs = [rdm(m) for m in per_seed_means]
    vals = [spearman(rs[i], rs[j]) for i in range(len(rs)) for j in range(i + 1, len(rs))]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def probe(x: np.ndarray, labels: np.ndarray | None = None, groups: np.ndarray | None = None,
          per_seed_means: list[np.ndarray] | None = None) -> dict:
    z = standardize(np.asarray(x, dtype=float))
    out = {"samples": int(z.shape[0]), "features": int(z.shape[1]),
           "participation_ratio": participation_ratio(z), "dim90": dim90(z), "twonn": twonn(z)}
    out["pr_fraction"] = out["participation_ratio"] / max(out["features"], 1)
    if labels is not None:
        out["decode"] = decode(z, labels, groups)
    if per_seed_means is not None:
        out["rsa_stability"] = rsa_stability(per_seed_means)
    return out
