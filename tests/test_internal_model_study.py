import pytest

from proto_consciousness.epistemic_tissue_study import ACTIONS, CAUSES
from proto_consciousness.internal_model_study import (
    DEADLINE, FORK, SMALL, STOP, FactoredEvidence, Reply, fork, make_snapshot, sample_case,
)


def test_paired_worlds_fork_one_physical_history():
    snapshot = make_snapshot(SMALL, 2, 31, 0.64)
    initial = snapshot.body.node_reserves.copy()
    assert snapshot.body.initial_energy / SMALL == pytest.approx(0.38 * STOP + 1.5)
    external = fork(snapshot, "external", "pause_work", "ordinary")
    internal = fork(snapshot, "internal", "pause_work", "ordinary")
    internal_wait = fork(snapshot, "internal", "wait", "ordinary")
    assert snapshot.body.tick == FORK
    assert snapshot.body.node_reserves == initial
    assert external["cue"] == internal["cue"] == internal_wait["cue"]
    assert external["trajectory"][3][0] < internal["trajectory"][3][0]
    assert internal["trajectory"][3][1] > internal_wait["trajectory"][3][1]
    assert internal["paused_work"] > external["paused_work"] == 0
    for row in (external, internal, internal_wait):
        assert all(response["energy_error"] < 1e-5 for response in row["responses"].values())


def test_reply_reading_is_idempotent_and_late_payload_cannot_enter_belief():
    request = Reply(token=4)
    assert not request.accept(5, 2, DEADLINE)
    assert request.accept(4, 1, DEADLINE)
    assert not request.accept(4, 2, DEADLINE)
    assert request.reading == 1
    expired = Reply(token=4)
    assert not expired.accept(4, 2, DEADLINE + 1)
    assert expired.reading == 0 and expired.arrived is None
    assert expired.late == DEADLINE + 1


def test_transport_control_matches_the_paid_observations_it_delivers_in_common():
    case = sample_case((SMALL, 2, 31, 0.64))
    pairs = list(zip(case["ordinary"], case["guaranteed"], strict=True))
    common = [(a, b) for a, b in pairs if a["read_tick"] is not None and b["read_tick"] is not None]
    assert common
    for ordinary, guaranteed in pairs:
        if ordinary["action"] != "probe_remote":
            assert ordinary == guaranteed
        if ordinary["read_tick"] is not None:
            assert (ordinary["read_tick"], ordinary["outcome"]) == (
                guaranteed["read_tick"], guaranteed["outcome"]
            )
    model = FactoredEvidence.fit([case], "ordinary")
    for cause in CAUSES:
        for action in ACTIONS:
            assert sum(model.likelihood(cause, action, 1, o) for o in range(9)) == pytest.approx(1.0)
        assert model.likelihood(cause, "wait", 1, 1) == 0.0
    assert model.prior(1) == pytest.approx([0.25] * 4)


def test_learned_probe_choice_cannot_see_hidden_fork_label():
    from proto_consciousness.internal_model_study import (
        TRANSPORTS, ActionModel, estimated_utility, evaluate_case,
    )

    train = [sample_case((SMALL, 2, 31, 0.64))]
    held_out = sample_case((SMALL, 2, 33, 0.64))
    models = {}
    utilities = {}
    for arm in TRANSPORTS:
        observations = train[0][arm]
        models[arm] = ActionModel.fit(observations), FactoredEvidence.fit(train, arm)
        utilities[arm] = estimated_utility(observations)
    rows = evaluate_case(held_out, models, utilities)
    for model in ("lookup", "factored"):
        for arm in TRANSPORTS:
            comparisons = [row for row in rows if row["policy"] == model and row["transport"] == arm]
            assert {row["cause"] for row in comparisons} == set(CAUSES)
            assert len({row["action"] for row in comparisons}) == 1
