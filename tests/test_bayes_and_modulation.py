"""Table updates and the g contract, with the arithmetic written out in the test."""

import numpy as np

from proto_consciousness.bayes import (
    PRIOR,
    bayes_update,
    likelihood,
    marginal_likelihood,
    residual_flag,
)
from proto_consciousness.contract import G_MAX, G_MIN, G_REST, KAPPA, W_CONTACT
from proto_consciousness.modulation import (
    advance_deterioration,
    blend_trace,
    classify_uncertainty,
    modulation_target,
    update_g,
    update_reliability,
)


def test_one_external_observation_matches_hand_multiplication():
    like = likelihood("probe_ext", "ext_pos")
    # prior · likelihood, then normalize. Written out so this does not call the same helper twice.
    unnorm = np.array([0.45 * 0.72, 0.45 * 0.28, 0.10 * 0.22])
    expected = unnorm / unnorm.sum()
    got = bayes_update(PRIOR, like, weight=1.0)
    assert np.allclose(got, expected)
    assert float(got.max()) < 0.75


def test_a_channel_weight_downweights_the_misleading_observation():
    prior = np.array([0.5, 0.5, 0.0])
    like = np.array([0.9, 0.1, 0.1])
    full = bayes_update(prior, like, weight=1.0)
    half = bayes_update(prior, like, weight=0.0)
    assert float(full[0]) > 0.8
    assert np.allclose(half[:2], [0.5, 0.5])


def test_anomalous_move_is_rare_under_every_known_cause_but_peaks_on_obstruction():
    like = likelihood("move", "anomalous")
    marg = 0.45 * 0.08 + 0.45 * 0.01 + 0.10 * 0.01
    assert abs(marginal_likelihood(PRIOR, like) - marg) < 1e-12
    assert marg < 0.05
    assert residual_flag(PRIOR, like)
    post = bayes_update(PRIOR, like)
    assert int(np.argmax(post)) == 0
    assert float(post[0]) > 0.8


def test_expected_uncertainty_does_not_change_the_target_and_unexpected_does():
    reliability = np.ones(3)
    zeros = np.zeros(3)
    base = modulation_target(0.0, 0.0, reliability, zeros, zeros)
    expected_only = zeros.copy()
    expected_only[W_CONTACT] = 1.0
    with_expected = modulation_target(0.0, 0.0, reliability, expected_only, zeros)
    unexpected = zeros.copy()
    unexpected[W_CONTACT] = 0.8
    with_unexpected = modulation_target(0.0, 0.0, reliability, zeros, unexpected)
    corroborated = modulation_target(0.0, 1.0, reliability, zeros, unexpected)
    assert np.allclose(base, with_expected)
    assert with_unexpected[W_CONTACT] < base[W_CONTACT] - 0.5
    assert corroborated[W_CONTACT] > with_unexpected[W_CONTACT]


def test_same_error_is_unexpected_only_when_it_exceeds_the_known_noise():
    expected_wide, unexpected_wide = classify_uncertainty(1.0, sigma=1.2, sigma_ref=1.0)
    expected_tight, unexpected_tight = classify_uncertainty(1.0, sigma=0.15, sigma_ref=1.0)
    assert unexpected_wide == 0.0
    assert expected_wide == 1.0
    assert unexpected_tight > 0.8
    assert expected_tight < 0.2


def test_g_update_is_the_leaky_clip_and_does_not_latch_after_improvement():
    g = G_REST.copy()
    target = G_REST.copy()
    target[W_CONTACT] = 0.2
    updated = update_g(g, target, KAPPA)
    hand = g[W_CONTACT] + KAPPA * (0.2 - g[W_CONTACT])
    assert abs(float(updated[W_CONTACT]) - hand) < 1e-12
    # A target past the bound is clipped.
    wild = np.full(6, 100.0)
    assert np.allclose(update_g(G_REST, wild), G_MAX)
    # Deterioration holds while the forecast is still getting worse, and releases when it improves.
    trace = advance_deterioration(0.0, 0.2)
    assert trace > 0.5
    held = advance_deterioration(trace, 0.02)
    assert held >= trace - 1e-12
    released = advance_deterioration(held, -0.2)
    assert released < held


def test_plasticity_moves_the_trace_partway_and_reliability_tracks_eta():
    start = np.array([0.5, 0.5, 0.0])
    target = np.array([0.9, 0.1, 0.0])
    slow = blend_trace(start, target, eta=0.35)
    fast = blend_trace(start, target, eta=0.9)
    assert abs(float(slow[0]) - (0.65 * 0.5 + 0.35 * 0.9)) < 1e-12
    assert float(fast[0]) > float(slow[0])
    reliability = np.ones(3)
    once = update_reliability(reliability, channel=1, accurate=False, eta=0.2)
    assert abs(float(once[1]) - 0.8) < 1e-12
    assert once[0] == 1.0
