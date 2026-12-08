"""Bounded leaky update of the modulatory state g.

``g(t+1) = clip(g + κ (f(ΔD, corroboration, reliability, expected uncertainty,
unexpected uncertainty) - g), g_min, g_max)``.

Reference direction, chosen so the stage A clamp test has a directional
prediction and so the two uncertainties do different work. It is not a claim
that urgency must narrow attention:

- sustained deterioration in predicted risk raises plasticity and planning depth
- unexpected uncertainty lowers the offending channel's weight and raises
  policy temperature
- expected uncertainty (noise the unit already attributes to the sensor) does
  neither
- low measured reliability lowers that channel's weight
- corroboration blunts the weight drop and the temperature rise
"""

from __future__ import annotations

import numpy as np

from .contract import (
    DELTA_D_SCALE,
    DETERIORATION_KEEP,
    ETA,
    G_MAX,
    G_MIN,
    G_REST,
    H_GAIN,
    H_PLAN,
    KAPPA,
    N_CHANNELS,
    TAU,
    W_CONTACT,
    W_INTERO,
    W_MESSAGE,
)


def classify_uncertainty(error: float, sigma: float, sigma_ref: float = 1.0) -> tuple[float, float]:
    """Split a prediction error into expected and unexpected uncertainty.

    ``sigma`` is the noise the unit's model already allows. An error inside
    that band is expected uncertainty and produces no unexpected uncertainty.
    The same absolute error with a tighter ``sigma`` is unexpected.
    """
    sigma = max(0.0, float(sigma))
    ref = max(1e-9, float(sigma_ref))
    expected = float(np.clip(sigma / ref, 0.0, 1.0))
    excess = max(0.0, float(error) - sigma)
    unexpected = float(np.clip(excess / ref, 0.0, 1.0))
    return expected, unexpected


def modulation_target(
    deterioration: float,
    corroboration: float,
    reliability: np.ndarray,
    expected_unc: np.ndarray,
    unexpected_unc: np.ndarray,
) -> np.ndarray:
    """Target of ``f``. ``expected_unc`` is an input and is not a weight term."""
    del expected_unc  # contract input; reference f does not down-weight on it
    corr = float(np.clip(corroboration, 0.0, 1.0))
    rel = np.clip(np.asarray(reliability, dtype=float), 0.0, 1.0)
    uu = np.clip(np.asarray(unexpected_unc, dtype=float), 0.0, 1.0)
    if rel.shape != (N_CHANNELS,) or uu.shape != (N_CHANNELS,):
        raise ValueError("reliability and unexpected uncertainty must have one value per channel")
    blunt = 1.0 - 0.5 * corr
    weights = np.clip(rel * (1.0 - uu * blunt), G_MIN[W_INTERO], G_MAX[W_INTERO])
    mean_uu = float(np.mean(uu))
    det = float(np.clip(deterioration, 0.0, 1.0))
    eta = float(np.clip(G_REST[ETA] + 0.55 * det + 0.40 * mean_uu, G_MIN[ETA], G_MAX[ETA]))
    depth = float(np.clip(G_REST[H_PLAN] + H_GAIN * det, G_MIN[H_PLAN], G_MAX[H_PLAN]))
    tau = float(np.clip(G_REST[TAU] + 1.40 * mean_uu * blunt, G_MIN[TAU], G_MAX[TAU]))
    return np.array(
        [weights[W_INTERO], weights[W_CONTACT], weights[W_MESSAGE], eta, depth, tau],
        dtype=float,
    )


def update_g(g: np.ndarray, target: np.ndarray, kappa: float = KAPPA) -> np.ndarray:
    g = np.asarray(g, dtype=float)
    target = np.asarray(target, dtype=float)
    return np.clip(g + kappa * (target - g), G_MIN, G_MAX)


def advance_deterioration(deterioration: float, delta_d: float) -> float:
    """Accumulate positive revisions in predicted risk. Release them on improvement.

    A slower further worsening does not wipe a trace that is already high:
    the trace moves toward the larger of itself and the new positive revision.
    A negative revision decays it, so the state does not latch after the
    forecast recovers. A zero revision holds.
    """
    raw = float(np.clip(delta_d / DELTA_D_SCALE, -1.0, 1.0))
    if raw > 0.0:
        target = max(float(deterioration), raw)
        updated = DETERIORATION_KEEP * float(deterioration) + (1.0 - DETERIORATION_KEEP) * target
    elif raw < 0.0:
        updated = DETERIORATION_KEEP * float(deterioration)
    else:
        updated = float(deterioration)
    return float(np.clip(updated, 0.0, 1.0))


def blend_trace(trace: np.ndarray, posterior: np.ndarray, eta: float) -> np.ndarray:
    """Memory trace stepped toward the posterior at plasticity ``eta``."""
    mixed = (1.0 - float(eta)) * np.asarray(trace, dtype=float) + float(eta) * np.asarray(posterior, dtype=float)
    total = float(mixed.sum())
    if total <= 0.0:
        return np.asarray(posterior, dtype=float).copy()
    return mixed / total


def update_reliability(reliability: np.ndarray, channel: int, accurate: bool, eta: float) -> np.ndarray:
    out = np.asarray(reliability, dtype=float).copy()
    target = 1.0 if accurate else 0.0
    out[channel] = (1.0 - float(eta)) * out[channel] + float(eta) * target
    return np.clip(out, 0.0, 1.0)
