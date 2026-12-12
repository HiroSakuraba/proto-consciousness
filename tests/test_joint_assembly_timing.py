from types import SimpleNamespace

import numpy as np

from proto_consciousness.assembly_timing_study import CrossColumnArrivals, shifted
from proto_consciousness.joint_assembly_analysis import (
    ACTIVE_COUNT, PATTERN_COUNT, design, fit_patterns, pattern_loss, predictive_test,
)
from proto_consciousness.assembly_lag_analysis import repeat_match


def test_shifts_keep_every_source_recipient_block_dose():
    arrivals = np.random.default_rng(81).normal(size=(18, 4, 6))
    offsets = (0, 2, 1, 4)
    transformed = shifted(arrivals, offsets, 6)
    for start in (0, 6, 12):
        for source, shift in enumerate(offsets):
            before = arrivals[start:start + 6, source]
            after = transformed[start:start + 6, source]
            np.testing.assert_array_equal(after, np.roll(before, shift, axis=0))
            np.testing.assert_allclose(after.sum(axis=0), before.sum(axis=0), atol=1e-14)


def test_event_banks_keep_weights_and_replay_in_the_original_delivery_order():
    weights = np.ones((4, 4)) - np.eye(4)
    pop = SimpleNamespace(plastic=weights > 0, column=np.arange(4), w_ampa=weights, n=4)
    live = CrossColumnArrivals(pop, 4)
    before = []
    for step in range(4):
        before.append(live.deliver())
        live.schedule(np.array([0, 2]), np.array([step + 1, 10 + step]))
        live.advance()
    replay = CrossColumnArrivals(pop, 4, replay=live.arrivals)
    for step, received in enumerate(before):
        np.testing.assert_array_equal(replay.deliver(), received)
        replay.schedule(np.array([3]), np.array([999.0]))
        replay.advance()
    assert np.sum(before[0]) == 0
    np.testing.assert_array_equal(before[1], [10, 11, 1, 11])


def test_joint_and_repeat_features_have_the_same_pool_and_zero_mean_group_contrasts():
    rng = np.random.default_rng(4)
    residual = rng.normal(size=(4, 100, 4))
    keys = np.array([[0, 0, 0, 2], [0, 1, 0, 2], [0, 0, 1, 2], [0, 1, 1, 2]])
    pattern = rng.integers(PATTERN_COUNT, size=(4, 100))
    features, y = design((residual, residual, pattern, repeat_match(keys)), (0, 500), 5)
    np.testing.assert_array_equal(features[2][:, :8], features[3][:, :8])
    for matrix in features[2:4]:
        np.testing.assert_allclose(matrix[:, 8:].reshape(len(y), 4, 4).mean(axis=-1), 0, atol=1e-14)


def test_joint_log_loss_decomposes_into_count_and_identity_at_fixed_count():
    x = np.arange(-5.0, 5.0)[:, None]
    y = np.where(x[:, 0] > 0, 2, 1)
    assert np.all(ACTIVE_COUNT[y] == 1)
    loss, identity, count = pattern_loss(fit_patterns(x, y), x, y)
    np.testing.assert_allclose(loss, identity + count)
    assert identity < 1.0


def test_joint_decoder_recovers_same_count_patterns_with_identical_population_mean():
    rng = np.random.default_rng(27)
    keys = np.array([[0, 0, 0, 2], [0, 1, 0, 2], [0, 0, 1, 2], [0, 1, 1, 2]])
    networks = []
    for _ in range(5):
        choice = rng.integers(4, size=(4, 80))
        group = np.eye(4)[choice]
        y = 1 << np.roll(choice, 1, axis=1)
        networks.append((group, np.zeros_like(group), y, repeat_match(keys)))
    loss, _, shrunken, weights = predictive_test(networks[:3], networks[3:], (0, 400), 5)
    assert np.all(loss[:, 2, 1] + 0.2 < loss[:, 1, 1])
    assert np.all(loss[:, 2, 1] + 0.2 < loss[:, 3, 1])
    assert np.all(loss[:, 2, 1] + 0.2 < loss[:, 4, 1])
    assert weights[0] > 0
    assert np.all(shrunken[:, 2, 1] < shrunken[:, 1, 1])
