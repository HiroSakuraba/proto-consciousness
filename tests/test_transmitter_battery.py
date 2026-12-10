import numpy as np

from proto_consciousness.transmitter_battery import ambiguity, relay, response_state
from proto_consciousness.transmitter_battery_core import CUTOVER, make_world, signal_cues
from proto_consciousness.transmitter_battery_tissue import Intervention, plastic_medium


def test_ambiguity_control_has_identical_warning_history_until_arrival():
    result = ambiguity(31, {})
    assert result["first_downstream_onset"] >= 3
    assert result["max_difference_before_onset"] == 0
    assert result["paired_pre_onset_accuracy"] == 0.5


def test_two_encodings_pay_the_same_total_per_episode():
    world = make_world(43, mixed=True)
    _, _, single = signal_cues(world, encoding="timing")
    _, _, separate = signal_cues(world, encoding="separate")
    np.testing.assert_allclose(single.sum(axis=0), separate.sum(axis=0))
    assert float(single.sum()) > 0


def test_matched_relay_comparisons_pay_for_the_same_number_and_length_of_contacts():
    arms = relay(32000, {})["arms"]
    assert arms["adaptive"]["installed"] > 0
    for arm in ("fixed", "random"):
        assert arms[arm]["installed"] == arms["adaptive"]["installed"]
        assert abs(arms[arm]["link_cost"] - arms["adaptive"]["link_cost"]) < 1e-10


def test_interventions_preserve_history_and_commitment_changes_the_decision():
    world = make_world(101)
    normal = plastic_medium(world)
    muted = plastic_medium(world, intervention=Intervention("mute", (0,)))
    np.testing.assert_array_equal(normal.emitted[:CUTOVER], muted.emitted[:CUTOVER])
    assert np.count_nonzero(muted.emitted[CUTOVER:, 0]) == 0
    conditions = response_state(32000, {})["conditions"]
    assert conditions["plentiful"]["value"]["replay_actions"] == 0
    assert conditions["committed_elsewhere"]["value"]["replay_actions"] > 0
