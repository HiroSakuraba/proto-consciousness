"""Stage B pass conditions."""

import numpy as np

from proto_consciousness.bayes import PRIOR, bayes_update, likelihood
from proto_consciousness.checks import (
    movement_to_a_view,
    novel_cause_flagged,
    reserve_changes_which_information,
    two_views_and_message_cut,
)
from proto_consciousness.contract import MOVE_COST, BASAL_COST, RESOLVE_THRESHOLD
from proto_consciousness.messages import Message
from proto_consciousness.simulator import make_lattice


def test_two_weak_views_resolve_and_the_cut_removes_only_the_message():
    result = two_views_and_message_cut()
    d = result.details
    assert d["alone_internal_max"] < RESOLVE_THRESHOLD
    assert d["alone_external_max"] < RESOLVE_THRESHOLD
    assert d["joint_max"] >= 0.80
    assert d["joint_on_step_index"] == 3
    assert d["unchanged_through_step_index"] == 2
    assert d["cut_actor_max"] < RESOLVE_THRESHOLD
    assert abs(d["cut_actor_max"] - d["alone_internal_max"]) < 1e-9
    assert d["cut_sensor_max"] > float(np.max(PRIOR))
    assert d["cut_sensor_max"] < RESOLVE_THRESHOLD
    assert abs(d["comm_intact"] - 0.45) < 1e-9
    assert d["comm_cut"] == 0.0
    assert d["joint_correct_rate"] > 0.45
    assert abs(d["monte_carlo_rate"] - d["joint_correct_rate"]) < 0.12
    assert d["ledger_error"] < 1e-9
    # The joint figure is the table, not a number invented in the result flag.
    hand = bayes_update(bayes_update(PRIOR, likelihood("probe_int", "int_strong")), likelihood("probe_ext", "ext_pos"))
    assert abs(float(np.max(hand)) - d["joint_max"]) < 1e-9
    assert result.passed


def test_reserve_selects_different_information_and_the_remote_one_actually_arrives():
    result = reserve_changes_which_information()
    d = result.details
    assert d["poor_action"] == "probe_int"
    assert d["rich_action"] == "request_remote"
    assert d["entropy_bits"] > 1.0
    assert abs(d["remote_cost"] - 4.8) < 1e-9
    assert d["poor_margin"] >= 0.2
    assert d["rich_remote_score"] > d["rich_internal_score"] + 0.15
    assert d["poor_remote_score"] <= -30.0 + 1e-6
    assert d["rich_resolves_on_step"] == 6
    assert d["poor_max"] < RESOLVE_THRESHOLD
    assert d["rich_max"] >= RESOLVE_THRESHOLD
    assert result.passed


def test_novel_cause_is_flagged_instead_of_taking_the_map_action():
    result = novel_cause_flagged()
    d = result.details
    assert d["marginal"] < 0.05
    assert d["counterfactual_cause"] == "obstruction"
    assert d["counterfactual_max"] > 0.8
    assert d["naive_action"] == "detour"
    assert d["flagged_action"] == "diagnose"
    assert d["posterior_unchanged"] is True
    assert result.passed


def test_movement_is_charged_and_changes_the_view():
    measured = movement_to_a_view()
    assert measured["belief_unchanged_off_window"] is True
    assert measured["cell"] == 2
    assert abs(measured["energy_for_two_steps"] - 2.0 * (MOVE_COST + BASAL_COST)) < 1e-9
    assert measured["posterior_max_at_window"] > float(np.max(PRIOR))
    assert measured["posterior_max_at_window"] < RESOLVE_THRESHOLD
    assert measured["ledger_error"] < 1e-9


def test_a_repeated_message_id_does_not_count_twice():
    sim = make_lattice(seed=0)
    message = Message(
        origin=3,
        source=3,
        dest=0,
        sequence_id=4,
        send_tick=0,
        delivery_tick=0,
        probe="probe_ext",
        symbol="ext_pos",
        hop_target=0,
    )
    sim._route(message)
    once = sim.units[0].posterior.copy()
    sim._route(message)
    twice = sim.units[0].posterior.copy()
    assert np.allclose(once, twice)
    assert float(once.max()) > float(PRIOR.max())
