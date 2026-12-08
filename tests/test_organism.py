"""Integration checks for independent interventions in the organism study."""

import pytest

from proto_consciousness.organism import run_reversal_under_anesthesia_study


def test_recall_and_extinction_interventions_are_independent() -> None:
    report = run_reversal_under_anesthesia_study(size=512, seeds=2, washout_ticks=36)
    assert report["hardware_weights_identical"]
    arms = report["arms"]
    assert max(arm["max_energy_error"] for arm in arms.values()) < 1e-5
    assert arms["awake_recall"]["ignition_rate"] > 0
    assert arms["silent_recall"]["ignition_rate"] == 0
    assert arms["workspace_suppressed_recall"]["ignition_rate"] == 0
    assert arms["workspace_suppressed_recall"]["mean_pre_probe_grn_x1"] == pytest.approx(
        arms["awake_recall"]["mean_pre_probe_grn_x1"]
    )
    assert arms["awake_extinction"]["mean_pre_probe_grn_x1"] < 0.1
    assert arms["slow_drive_extinction"]["mean_pre_probe_grn_x1"] < 0.1
    assert arms["suppressed_extinction_update"]["mean_pre_probe_grn_x1"] > 0.9
