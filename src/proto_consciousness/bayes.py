"""Bayesian table for the known causes, and the residual monitor.

Known causes are obstruction, fatigue, and neither. A power sag is not in
the table. The monitor flags an observation when its marginal likelihood
under the known causes is below ``RESIDUAL_THRESHOLD``, including when the
posterior *among those causes* would look confident. Forced
misclassification is what the ungated table would have done; the monitor's
job is to refuse that commitment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contract import (
    PRIOR,
    RESIDUAL_THRESHOLD,
    RESOLVE_THRESHOLD,
)

CAUSE_OBSTRUCTION = 0
CAUSE_FATIGUE = 1
CAUSE_NEITHER = 2
CAUSE_NAMES = ("obstruction", "fatigue", "neither")
N_CAUSES = 3
NOVEL_CAUSE = "power_sag"

# Each row is P(observation | cause). Rows of a sensor sum to 1 per cause
# up to binary rounding; sampling renormalizes.
MOVE_LIKELIHOOD = {
    "move_fail": np.array([0.86, 0.86, 0.10]),
    "move_ok": np.array([0.06, 0.13, 0.89]),
    "anomalous": np.array([0.08, 0.01, 0.01]),
}
EXT_LIKELIHOOD = {
    "ext_pos": np.array([0.72, 0.28, 0.22]),
    "ext_neg": np.array([0.28, 0.72, 0.78]),
}
INT_LIKELIHOOD = {
    "int_weak": np.array([0.28, 0.72, 0.30]),
    "int_strong": np.array([0.72, 0.28, 0.70]),
}
# Expensive remote look. Sharper than the complementary external view, so a
# full reserve will buy it over the cheap internal probe, and a thin reserve
# will not. It is not used for the two-view ambiguity result: that result
# uses the weak external and internal tables, neither of which resolves alone.
PRECISE_LIKELIHOOD = {
    "ext_pos": np.array([0.90, 0.10, 0.08]),
    "ext_neg": np.array([0.10, 0.90, 0.92]),
}

PROBE_TABLES = {
    "move": MOVE_LIKELIHOOD,
    "probe_ext": EXT_LIKELIHOOD,
    "probe_int": INT_LIKELIHOOD,
    "probe_precise": PRECISE_LIKELIHOOD,
    "request_remote": PRECISE_LIKELIHOOD,
}

# Channel that carries each probe, for the modulatory weights.
PROBE_CHANNEL = {
    "move": 1,  # contact
    "probe_ext": 1,
    "probe_int": 0,  # interoception
    "request_remote": 2,  # arrived as a message
}


def table_for(probe: str) -> dict[str, np.ndarray]:
    if probe not in PROBE_TABLES:
        raise KeyError(probe)
    return PROBE_TABLES[probe]


def likelihood(probe: str, symbol: str) -> np.ndarray:
    return np.asarray(table_for(probe)[symbol], dtype=float)


def normalized_observation_matrix(probe: str) -> tuple[list[str], np.ndarray]:
    """Symbols and a ``(n_obs, n_causes)`` matrix, columns summing to 1."""
    table = table_for(probe)
    symbols = list(table)
    mat = np.vstack([np.asarray(table[s], dtype=float) for s in symbols])
    mat = mat / mat.sum(axis=0, keepdims=True)
    return symbols, mat


def bayes_update(prior: np.ndarray, like: np.ndarray, weight: float = 1.0) -> np.ndarray:
    """Posterior proportional to ``prior * likelihood ** weight``.

    ``weight`` is the modulatory channel weight. A weight of 0 leaves the
    prior unchanged. Weights above 1 are not produced by ``g``.
    """
    prior = np.asarray(prior, dtype=float)
    like = np.clip(np.asarray(like, dtype=float), 1e-300, None)
    w = float(weight)
    logp = np.log(np.clip(prior, 1e-300, None)) + w * np.log(like)
    logp -= logp.max()
    p = np.exp(logp)
    total = float(p.sum())
    if total <= 0.0:
        return prior.copy()
    return p / total


def marginal_likelihood(prior: np.ndarray, like: np.ndarray) -> float:
    return float(np.asarray(prior, dtype=float) @ np.asarray(like, dtype=float))


def residual_flag(
    prior: np.ndarray,
    like: np.ndarray,
    threshold: float = RESIDUAL_THRESHOLD,
) -> bool:
    return marginal_likelihood(prior, like) < threshold


def map_cause(posterior: np.ndarray) -> int:
    return int(np.argmax(np.asarray(posterior, dtype=float)))


def resolved(posterior: np.ndarray, threshold: float = RESOLVE_THRESHOLD) -> bool:
    return float(np.max(posterior)) >= threshold


def sample_symbol(probe: str, cause: str, rng: np.random.Generator, deterministic: bool = False) -> str:
    """Draw the observation a probe returns in the arena.

    Known causes use the agent's table, so the world and the table agree on
    the training mechanisms. ``power_sag`` is not in the table: a move returns
    ``anomalous`` almost always, which every known cause rates as rare, and
    the mode of the agent's anomalous row is obstruction. That is the trap
    the residual monitor is there to refuse.
    """
    if cause == NOVEL_CAUSE:
        if probe == "move":
            if deterministic or float(rng.random()) < 0.95:
                return "anomalous"
            return "move_fail"
        # A novel mechanism does not have to look like either known probe pattern.
        symbols, mat = normalized_observation_matrix(probe if probe != "request_remote" else "probe_ext")
        # Flat across the symbols of a two-symbol probe.
        if deterministic:
            return symbols[0]
        return str(rng.choice(symbols))

    index = CAUSE_NAMES.index(cause)
    symbols, mat = normalized_observation_matrix(probe)
    probs = mat[:, index]
    if deterministic:
        return symbols[int(np.argmax(probs))]
    return str(rng.choice(np.array(symbols), p=probs))


def flat_symbol_likelihood() -> np.ndarray:
    """A missing reading: every known cause predicted it equally."""
    return np.ones(N_CAUSES, dtype=float)


@dataclass(frozen=True)
class Evidence:
    probe: str
    symbol: str
    weight: float = 1.0
    source_id: int | None = None
    sequence_id: int | None = None
    channel: int | None = None

    def likelihood(self) -> np.ndarray:
        if self.symbol in ("no_signal", "none", ""):
            return flat_symbol_likelihood()
        return likelihood(self.probe, self.symbol)


def fold_evidence(prior: np.ndarray, evidence: Evidence) -> tuple[np.ndarray, bool, float]:
    """Update on one observation.

    Returns ``(posterior, flagged, marginal)``. A flagged observation does not
    move the posterior: the fit is marked inadequate instead of being pushed
    into the least-bad known cause.
    """
    like = evidence.likelihood()
    if evidence.symbol in ("no_signal", "none", ""):
        return np.asarray(prior, dtype=float).copy(), False, 1.0
    marg = marginal_likelihood(prior, like)
    if residual_flag(prior, like):
        return np.asarray(prior, dtype=float).copy(), True, marg
    weight = evidence.weight
    if evidence.channel is not None and evidence.weight == 1.0:
        weight = evidence.weight
    return bayes_update(prior, like, weight=weight), False, marg


def counterfactual_posterior(prior: np.ndarray, probe: str, symbol: str) -> np.ndarray:
    """The posterior the ungated table would commit to, residual or not."""
    return bayes_update(prior, likelihood(probe, symbol), weight=1.0)
