import numpy as np

from proto_consciousness.phase_handoff_study import (
    JOINT_SHIFT, LANES, WINDOW_STEPS, encode, rank_pattern, route,
)


def test_common_phase_shift_preserves_pattern_and_receiver_only_shift_rotates_it():
    pattern = np.arange(LANES) < LANES // 2
    lanes = np.arange(LANES)
    source = encode(pattern)

    def reconstruct(stream, shift, phase_to_lane, send_shift=0):
        targets = route(stream, shift, phase_to_lane)
        result = np.zeros(LANES, dtype=bool)
        result[targets] = stream - send_shift < WINDOW_STEPS
        np.testing.assert_array_equal(np.sort(targets), lanes)
        return result

    np.testing.assert_array_equal(reconstruct(source, 0, lanes), pattern)
    joint = encode(pattern, JOINT_SHIFT)
    np.testing.assert_array_equal(joint, source + JOINT_SHIFT)
    np.testing.assert_array_equal(reconstruct(joint, JOINT_SHIFT, lanes, JOINT_SHIFT), pattern)
    receiver_only = reconstruct(source, JOINT_SHIFT, lanes)
    assert not np.array_equal(receiver_only, pattern)
    np.testing.assert_array_equal(reconstruct(source, 0, lanes[::-1]), pattern[::-1])


def test_rank_pattern_has_fixed_window_counts_even_with_ties():
    ties = np.arange(LANES)
    bits = rank_pattern(np.zeros(LANES), ties)
    np.testing.assert_array_equal(bits, ties >= LANES // 2)
    stream = encode(bits)
    assert len(stream) == LANES
    assert (stream < WINDOW_STEPS).sum() == LANES // 2
