import numpy as np
import pytest

from proto_consciousness.assembly_lag_analysis import prediction_errors, repeat_match
from proto_consciousness.assembly_lag_study import Recorder, install_delays, transplant_state
from proto_consciousness.cell_model import ExcitatoryDelays
from proto_consciousness.two_organism_study import DT, build_tissue


def test_delayed_release_arrives_once_on_the_configured_steps():
    weights = np.array([[0.0, 0.0], [0.5, 0.0], [0.25, 0.0]])
    fast = weights == 0.5
    slow = weights == 0.25
    delays = ExcitatoryDelays(weights, [fast, slow], [1, 3])
    np.testing.assert_array_equal(delays.immediate, np.zeros_like(weights))
    np.testing.assert_array_equal(delays.deliver(), [0, 0, 0])
    delays.schedule([0], [0.4])
    for arrival in ([0, 0.2, 0], [0, 0, 0], [0, 0, 0.1], [0, 0, 0]):
        delays.advance()
        np.testing.assert_array_equal(delays.deliver(), arrival)


def test_delay_arms_have_identical_cross_column_weights_and_similar_mean_delay():
    pop = build_tissue(21)
    before = pop.w_ampa.copy()
    count, average = install_delays(pop, "spread", 21)
    assert count > 0
    assert abs(average - 4) < 0.5
    delays = pop.excitatory_delays
    np.testing.assert_array_equal(before, delays.immediate + sum(w for _, w in delays.weights))
    immediate = ~pop.plastic | (pop.column[:, None] == pop.column[None, :])
    np.testing.assert_array_equal(delays.immediate[immediate], before[immediate])
    with pytest.raises(ValueError, match="after training"):
        pop.step(DT, np.zeros(pop.n), np.zeros(pop.n), learn=True)


def test_transplants_preserve_potassium_mass_and_keep_other_variables():
    recipient, donor = build_tissue(23), build_tissue(23)
    donor.k_o = np.linspace(3.0, 4.0, donor.n_patches)
    donor.stp_u[donor.is_exc] = 0.7
    donor.stp_x[donor.is_exc] = 0.9
    initial_k = recipient.k_o @ recipient.ecs_volume_pl
    original_v, original_u = recipient.v.copy(), recipient.stp_u.copy()
    transplant_state(recipient, donor, "potassium")
    assert recipient.k_o @ recipient.ecs_volume_pl == pytest.approx(initial_k)
    np.testing.assert_allclose(np.diff(recipient.k_o), np.diff(donor.k_o))
    np.testing.assert_array_equal(recipient.stp_u, original_u)
    kept_k = recipient.k_o.copy()
    transplant_state(recipient, donor, "synaptic")
    np.testing.assert_array_equal(recipient.k_o, kept_k)
    np.testing.assert_array_equal(recipient.v, original_v)
    np.testing.assert_array_equal(recipient.stp_u, donor.stp_u)
    np.testing.assert_array_equal(recipient.stp_x, donor.stp_x)


def test_recording_preserves_millisecond_bin_and_captures_state():
    pop = build_tissue(2)
    rec = Recorder(pop, 5)
    spikes = np.zeros(pop.n, dtype=bool)
    spikes[rec.neurons[0]] = True
    for t in range(round(5 / DT)):
        rec(spikes if t % round(1 / DT) == 0 else np.zeros_like(spikes))
    np.testing.assert_array_equal(rec.spikes.sum(axis=1), np.ones(5))
    assert len(rec.states) == 1


def test_prediction_detects_collective_drive_over_single_peer_and_matched_null():
    keys = np.array([[0, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 0], [0, 1, 1, 0]])
    np.testing.assert_array_equal(repeat_match(keys), [1, 0, 3, 2])
    with pytest.raises(ValueError):
        repeat_match(keys[:1])
    rng = np.random.default_rng(8)
    records = []
    for seed in range(6):
        x = rng.normal(size=(len(keys), 300, 4))
        x[:, 1:, 0] = x[:, :-1, 1:].mean(axis=-1)
        records.append((seed, keys, x, repeat_match(keys)))
    errors = prediction_errors(records[:3], records[3:], 0, (20, 1450), 5)
    assert all(live < null and live < single for _, live, null, single in errors.values())
