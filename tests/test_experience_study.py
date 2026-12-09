from dataclasses import replace

import pytest

from proto_consciousness.epistemic_tissue_study import (
    ACTIONS, CAUSES, ActionModel, HypothesisBuffer,
)
from proto_consciousness.local_repair_study import make_arena, run_trial as repair_trial
from proto_consciousness.phase_binding_study import ARMS, Trace, select_trace, run_trial as binding_trial
from proto_consciousness.split_evidence_study import summarize


def test_action_conditioned_information_is_computed_from_outcome_probabilities():
    rows = []
    for index, cause in enumerate(CAUSES):
        for action in ACTIONS:
            for _ in range(80):
                rows.append({
                    "cause": cause, "action": action, "cue": 1,
                    "outcome": index if action == "pause_work" else 0,
                    "probe_energy": 0.0, "paused_work": 0.0,
                })
    model = ActionModel.fit(rows)
    prior = model.prior(1)
    for cause in CAUSES:
        for action in ACTIONS:
            assert sum(model.likelihood(cause, action, 1, outcome)
                       for outcome in range(9)) == pytest.approx(1.0)
    assert model.information_gain(prior, "wait", 1) == pytest.approx(0.0)
    assert model.information_gain(prior, "pause_work", 1) > 1.7
    posterior = model.posterior(prior, "pause_work", 1, 1)
    board = HypothesisBuffer()
    board.revise(prior, "local_cue")
    assert board.incumbent.cause == "external"
    assert board.challenger.cause == "internal"
    board.revise(posterior, "local_and_remote")
    assert board.incumbent.cause == "internal"
    assert board.challenger.cause == "external"
    assert board.incumbent.evidence_source == "local_and_remote"
    assert board.revisions == 1


def test_phase_command_can_select_two_items_sharing_the_same_route():
    first = Trace(1, 2, 1.0, 0.0)
    second = replace(first, feature=3, location=4, offset=2.094)
    traces = [first, second]
    assert select_trace(traces, 0.0, 0.0, "phase_slots") == first
    assert select_trace(traces, -second.offset, 0.0, "phase_slots") == second
    assert select_trace(traces, -second.offset, 0.0, "shared_gradient") == first
    rows = [binding_trial(100, arm, 1) for arm in ARMS]
    assert all(row["paid_hops"] == 3 for row in rows)
    assert all(row["recall_energy"] == pytest.approx(0.024) for row in rows)


@pytest.mark.parametrize("world,ablation", [
    ("bridge", "scout"), ("production", "production"), ("detour", "transport"),
])
def test_each_repair_route_requires_its_supporting_mechanism(world, ablation):
    graph, medium, depot, demand = make_arena(100, world, True)
    assert graph.size == 2056
    assert depot not in graph.neighbors[demand]
    if world == "bridge":
        assert depot == medium[demand]
    intact = repair_trial(100, world, "intact", True)
    removed = repair_trial(100, world, ablation, True)
    assert intact["recovery_tick"] is not None
    assert removed["recovery_tick"] is None
    for row in (intact, removed):
        assert row["energy_error"] < 1e-6
    if world == "bridge":
        assert intact["bridges"] > 0 and intact["approvals"] >= intact["bridges"]
        assert intact["scout_cost"] > 0 and intact["build_cost"] > 0 and intact["upkeep_cost"] > 0
        assert removed["bridges"] == 0


def test_split_evidence_uncertainty_counts_clusters_not_condition_rows():
    rows = []
    for seed in (1, 2):
        for external in (True, False):
            for direction in (-1, 1):
                rows.append({
                    "seed": seed, "separation": 4, "external": external, "direction": direction,
                    "readouts": [
                        {"deadline": deadline, "paired_probability": float(external),
                         "local_probability": 0.5, "remote_probability": 0.5,
                         "communication_energy": 0.0, "energy_error": 0.0}
                        for deadline in (12, 24)
                    ],
                })
    for row in summarize(rows, (4,)):
        assert row["trials"] == 8
        assert row["independent_seeds"] == 2
        assert row["paired_brier_delta_95pct_seed_bootstrap"] == (-0.25, -0.25)


def test_work_pause_discriminates_optional_draw_from_restricted_inlet():
    from random import Random

    from proto_consciousness.epistemic_tissue_study import DECISION, SensorTissue, advance_world
    from proto_consciousness.long_range_study import Arm, Case, make_tissue

    readings = {}
    for cause in ("external", "internal"):
        for paused in (False, True):
            body, _ = make_tissue(Case(4, 48, 112), Arm(), tissue_type=SensorTissue)
            environment = Random(6165)
            for _ in range(DECISION):
                advance_world(body, cause, environment)
            work_done, curtailed, _ = advance_world(body, cause, environment, "curtail" if paused else "none")
            readings[cause, paused] = (
                body.intake_readings[body.site], body.node_reserves[body.site], curtailed,
            )
            assert work_done > 0
            assert body.energy_error < 1e-5
    assert readings["external", True] == readings["external", False]
    assert readings["external", True][0] < readings["internal", True][0]
    assert readings["internal", True][1] > readings["internal", False][1]
    assert readings["internal", True][2] > 0
