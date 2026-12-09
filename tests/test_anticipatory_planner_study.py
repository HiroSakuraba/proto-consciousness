import numpy as np
import pytest

from proto_consciousness.anticipatory_planner_study import (
    REPORT_LIMIT, Observation, choose_plan, deadline_probability, observation_value,
    report_margin, run_episode, scenario_belief,
)


def test_delivery_later_than_deadline_has_no_value():
    assert deadline_probability((5, 6, 7), 5, 0.9) == 0
    assert deadline_probability((5, 6, 7), 7, 0.9) == pytest.approx(0.6)
    assert report_margin(12, 3, 6, 6) < 0
    assert report_margin(3, 3, 6, 6) > 0
    observer = Observation(reserve=0.25)
    local = choose_plan(25, observer, None, ledger=True, can_sample=False,
                        remote_span=None, available=("wait", "prepare"))
    delayed = choose_plan(25, observer, None, ledger=True, can_sample=False,
                          remote_span=28, available=("wait", "prepare"))
    assert local == delayed


def test_probe_value_includes_reliability_and_cost():
    weights = np.array([0.5, 0.5])
    likelihood = np.array([1.0, 0.0])
    responses = {"first": np.array([1.0, 0.0]), "second": np.array([0.0, 1.0])}
    assert observation_value(weights, likelihood, responses, 1.0, 0.1) == pytest.approx(0.9)
    assert observation_value(weights, likelihood, responses, 0.0, 0.1) == pytest.approx(0.4)
    assert observation_value(weights, likelihood, responses, 0.5, 0.1) == pytest.approx(0.65)


def test_local_inlet_evidence_changes_belief_only_when_the_observer_reads_it():
    low = Observation(reserve=0.30, inlet_sample=(24, True))
    healthy = Observation(reserve=0.30, inlet_sample=(24, False))
    times, low_with_ledger = scenario_belief(25, None, low, ledger=True)
    _, healthy_with_ledger = scenario_belief(25, None, healthy, ledger=True)
    assert low_with_ledger[times <= 24].sum() > healthy_with_ledger[times <= 24].sum()
    _, low_with_reserve = scenario_belief(25, None, low, ledger=False)
    _, healthy_with_reserve = scenario_belief(25, None, healthy, ledger=False)
    assert low_with_reserve == pytest.approx(healthy_with_reserve)
    assert low_with_ledger.sum() == pytest.approx(1)


def test_selective_reporting_uses_paid_transport_and_respects_the_launch_budget():
    ordinary = run_episode((493, "speed", "ledger_planner", 27))
    selective = run_episode((493, "speed", "ledger_selective", 27))
    assert 0 < selective["spatial_reports_sent"] <= REPORT_LIMIT
    assert selective["spatial_reports_sent"] < ordinary["spatial_reports_sent"]
    assert selective["communication"] < ordinary["communication"]
    assert selective["energy_error"] < 1e-6
    assert ordinary["offered"] == selective["offered"]


def test_forced_query_physically_reaches_the_designated_witness_and_returns(monkeypatch):
    from proto_consciousness import anticipatory_planner_study as study

    def force_one_request(tick, *args, **kwargs):
        return study.Plan("query" if tick == 12 else "wait", 0.0, 1.0)

    monkeypatch.setattr(study, "choose_plan", force_one_request)
    monkeypatch.setattr(study.VesicleChannel, "encounter_probability", staticmethod(lambda span: 1.0))
    row = study.run_episode((493, "internal", "ledger_planner", 27))
    assert row["query_tick"] == 12
    assert row["reply_tick"] > row["query_tick"]
    assert row["spatial_reports_sent"] == 0
    assert row["communication"] >= 2 * study.packet_cost(6)
    assert row["energy_error"] < 1e-6
