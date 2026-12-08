import numpy as np

from proto_consciousness.stage_d import CAUSES, learn_scripted
from proto_consciousness.two_organisms import (
    CHECKED,
    CORRECT,
    DECISION_TICK,
    LATE,
    NO_SHARING,
    ON_TIME,
    UNCHECKED,
    WRONG,
    Observation,
    Organism,
    Packet,
    compare,
)


def test_report_is_only_available_after_arrival_and_for_its_own_incident():
    receiver = Organism(7, learn_scripted())
    before = receiver.posterior.copy()
    own_incident = Packet((Observation(7, 1, "external", "obstacle"),), DECISION_TICK)
    other_incident = Packet((Observation(8, 1, "external", "obstacle"),), DECISION_TICK)

    receiver.receive(own_incident, DECISION_TICK - 1)
    receiver.receive(other_incident, DECISION_TICK)
    np.testing.assert_array_equal(receiver.posterior, before)
    assert not receiver.seen

    receiver.receive(own_incident, DECISION_TICK)
    assert receiver.posterior[CAUSES.index("world_change")] > before[CAUSES.index("world_change")]
    assert receiver.seen == {(7, 1, "external")}


def test_replayed_observation_counts_only_once():
    receiver = Organism(7, learn_scripted())
    report = Packet((Observation(7, 1, "external", "obstacle"),), DECISION_TICK)
    receiver.receive(report, DECISION_TICK)
    after_first_delivery = receiver.posterior.copy()

    receiver.receive(report, DECISION_TICK + 1)
    np.testing.assert_array_equal(receiver.posterior, after_first_delivery)
    assert len(receiver.seen) == 1


def test_matched_experiment_benefits_from_on_time_relevant_evidence():
    cases_per_cause = 128
    causes, decisions = compare(cases_per_cause=cases_per_cause, seed=20261208)
    assert all(causes.count(cause) == cases_per_cause for cause in CAUSES)
    alone = decisions[NO_SHARING]
    together = decisions[ON_TIME]
    unchecked = decisions[UNCHECKED]
    np.testing.assert_array_equal(decisions[LATE], alone)
    np.testing.assert_array_equal(decisions[CHECKED], alone)
    assert np.mean(together == CORRECT) > np.mean(alone == CORRECT)
    assert np.mean(together == WRONG) < np.mean(alone == WRONG)
    assert np.mean(unchecked == WRONG) > np.mean(alone == WRONG)

    # Both use the same evidence when they share. Agreement includes shared errors.
    np.testing.assert_array_equal(together[:, 0], together[:, 1])
    assert np.any(together[:, 0] == WRONG)
