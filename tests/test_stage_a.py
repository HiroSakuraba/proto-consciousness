"""Stage A pass conditions. Assertions name the measurements, not only Result.passed."""

from proto_consciousness.checks import (
    clamp_removes_processing_change,
    distress_log,
    energy_transfers,
    history_dependent_action,
    reserve_dependent_probes,
)
from proto_consciousness.contract import RESOLVE_THRESHOLD


def test_energy_transfers_balance_and_the_snapshot_differs_from_async():
    result = energy_transfers()
    d = result.details
    assert d["max_transfer_imbalance"] < 1e-9
    assert d["max_ledger_error"] < 1e-9
    assert d["scaled_amount"] == 7.5
    assert d["requested_over_stock"] == 100.0
    assert d["in_transit"] == 2.0
    assert abs(d["duplicate_paid_extra"]) < 1e-9
    assert d["async_recipient_forwarded"] > d["sync_recipient_forwarded"]
    assert d["drawn"] == 5.0
    assert result.passed


def test_history_changes_the_action_and_a_reset_removes_it():
    result = history_dependent_action()
    d = result.details
    assert d["packets_equal"] is True
    assert d["action_obstruction_history"] == "detour"
    assert d["action_fatigue_history"] == "repair"
    assert d["gap_vs_wrong_obstruction"] > 0.5
    assert d["gap_vs_wrong_fatigue"] > 0.5
    assert d["posterior_obstruction"] > 0.8
    assert d["posterior_fatigue"] > 0.8
    assert d["action_after_reset"] not in ("detour", "repair")
    assert d["margin_obstruction"] > 0.04
    assert result.passed


def test_reserve_changes_the_probe_and_imminent_cost_brings_it_back():
    result = reserve_dependent_probes()
    d = result.details
    assert abs(d["entropy_bits"] - d["entropy_bits"]) == 0.0
    assert d["entropy_bits"] > 1.0
    assert d["mild_poor_action"] == "rest"
    assert d["mild_rich_action"] == "probe_precise"
    assert d["imminent_poor_action"] == "probe_int"
    assert d["mild_poor_margin"] >= 0.05
    assert d["mild_rich_margin"] >= 0.05
    assert d["imminent_poor_margin"] > 1.0
    assert d["mild_poor_rest"] > d["mild_poor_probe_int"]
    assert d["mild_rich_precise"] > d["mild_rich_probe_int"]
    assert result.passed
    assert RESOLVE_THRESHOLD == 0.75


def test_clamping_g_removes_depth_and_the_weight_a_risk_cost_does_not_supply():
    result = clamp_removes_processing_change()
    d = result.details
    assert d["H_free"] >= 3.0
    assert d["H_clamp"] == 1.0
    assert d["H_risk"] == 1.0
    assert d["body_gap"] < 1e-9
    assert d["motor_free"] == "rest"
    assert d["motor_clamp"] == "move"
    assert d["motor_risk"] == "move"
    assert d["motor_depth_only"] == "rest"
    assert d["motor_free_depth"] >= 3
    assert d["weight_unexpected"] < 0.5
    assert d["weight_expected"] == 1.0
    assert d["weight_clamped"] == 1.0
    assert d["weight_risk"] == 1.0
    assert d["p_fatigue_free"] > d["p_fatigue_clamp"] + 0.15
    assert d["thin_normal"] == "move"
    assert d["thin_risk"] == "rest"
    assert d["distress_ticks"] >= 1
    assert d["eta_free"] > 0.35
    assert result.passed


def test_distress_time_is_logged_and_capped():
    log = distress_log()
    assert log["distress_time"] == log["high_urgency_records"]
    assert log["distress_time"] >= 3
    assert log["capped"] is True
    assert log["leak_after_cap"] == 0.0
    assert log["unresolved_when_no_reserve"] >= 1
