"""Stage D pass conditions. Comparisons are against the baselines, not a fitted cutoff."""

from proto_consciousness.stage_d import (
    CAUSES,
    INITIAL_ERROR,
    correlated_brownout,
    consumer_uses_report,
    identification,
    learn_scripted,
    link_fault_needs_the_probe,
)


def test_scripted_cases_come_before_the_mixed_comparison():
    table = learn_scripted()
    link = link_fault_needs_the_probe(table)
    assert link["p_link_after_ping"] > 0.6
    assert link["p_link_after_reference"] < 0.5
    assert link["only_ping_identifies"] is True
    report = consumer_uses_report(table)
    assert report["hypothesis"] == "sensor_bias"
    assert report["choice"] == "recalibrate"
    assert report["choice_without_evidence"] == "wait"
    assert report["flipped"] is True
    assert report["mind_changing_probe"] == "reference"


def test_matching_initial_errors_diagnosis_beats_both_baselines():
    result = identification()
    d = result.details
    assert d["n"] == 16 * len(CAUSES)
    assert d["initial_errors_identical"] == 1.0
    assert d["active_accuracy"] > d["passive_accuracy"]
    assert d["active_accuracy"] > d["fixed_accuracy"]
    assert d["active_accuracy"] > d["reliability_accuracy"]
    assert d["active_accuracy"] > d["detector_accuracy"]
    assert d["active_repair"] > d["passive_repair"]
    assert d["active_repair"] > d["fixed_repair"]
    assert d["brier_active"] < d["brier_fixed"]
    assert d["binary_brier_active"] < d["binary_brier_passive"]
    assert d["passive_accuracy"] == 1.0 / len(CAUSES)
    assert d["fixed_accuracy"] == 1.0 / len(CAUSES)
    assert d["detector_accuracy"] == 0.0
    assert result.passed
    assert INITIAL_ERROR == 1.0


def test_brownout_is_internal_or_an_abstention():
    result = correlated_brownout()
    d = result.details
    assert d["clear_tick0"] == "abstain"
    assert d["clear_tick1"] == "abstain"
    assert d["clear_tick2"] == "internal"
    assert d["relay_delay"] == 2
    assert d["clear_final"] == "internal"
    assert d["ambiguous_final"] == "abstain"
    assert d["recovery_label"] == "internal"
    assert d["organism_world_reports"] == 0
    assert d["fixed_world_reports"] == 2
    assert d["brier_internal"] < 0.25
    assert result.passed
