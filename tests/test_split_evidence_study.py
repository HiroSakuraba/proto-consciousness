from unittest.mock import patch

import pytest

from proto_consciousness.split_evidence_study import (
    EvidenceTrial, external_probability, run_trial, sensor_fixture,
)
from proto_consciousness.vesicles import VesicleChannel


def test_single_sensor_cannot_reveal_cause_in_counterbalanced_fixture():
    for seed in range(12):
        for axis in (0, 1):
            for external in (False, True):
                readings = [
                    sensor_fixture(EvidenceTrial(4, seed, external, direction))[axis]
                    for direction in (-1, 1)
                ]
                assert set(readings) == {-1, 1}
    assert external_probability(1, None) == external_probability(None, 1) == 0.5
    assert external_probability(1, 1) == pytest.approx(0.82)
    assert external_probability(1, -1) == pytest.approx(0.18)


def test_paid_retries_supply_one_observation_and_never_a_load_notice():
    sent = []
    release = VesicleChannel.release

    def capture(channel, body, source, recipient, signal, energy, *, notice=None):
        assert notice is None
        assert signal[0] == "sensor_direction"
        assert energy == 0
        sent.append(signal)
        return release(channel, body, source, recipient, signal, energy)

    with patch.object(VesicleChannel, "release", capture):
        with patch.object(VesicleChannel, "encounter_probability", return_value=1):
            row = run_trial(EvidenceTrial(4, 1, True, 1))
    early, late = row["readouts"]
    assert len(sent) == 4 and len(set(sent)) == 1
    assert late["packets_accepted"] == 4
    assert late["paired_probability"] == early["paired_probability"] != 0.5
    assert late["local_probability"] == late["remote_probability"] == 0.5
    assert late["communication_energy"] > 0
    assert late["energy_error"] < 1e-5
