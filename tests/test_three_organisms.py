import numpy as np

from proto_consciousness.stage_d import learn_scripted
from proto_consciousness.three_organisms import (
    CHAIN,
    CUT,
    ECHO,
    EXTRA_PROBE,
    ISOLATED,
    ONE_HOP,
    PAIR_BASELINE,
    TWO_HOPS,
    compare,
    relay,
)
from proto_consciousness.two_organisms import ABSTAIN, CORRECT, WRONG, Observation


def test_relay_needs_two_hops_and_retains_the_original_observation_identity():
    local = (
        (Observation(1, 0, "reference", "biased"),),
        (Observation(1, 1, "external", "clear"),),
        (Observation(1, 2, "link_ping", "echo"),),
    )
    tables = tuple(learn_scripted() for _ in local)
    one_hop = relay(local, tables, CHAIN, 1)
    two_hops = relay(local, tables, CHAIN, 2)

    identity_a = local[0][0].identity
    identity_c = local[2][0].identity
    assert identity_c not in one_hop.organisms[0].seen
    assert identity_a not in one_hop.organisms[2].seen
    assert len(one_hop.organisms[1].seen) == 3
    assert identity_c in two_hops.organisms[0].seen
    assert identity_a in two_hops.organisms[2].seen
    assert all(len(organism.seen) == 3 for organism in two_hops.organisms)
    assert one_hop.reports_sent == 4
    assert two_hops.reports_sent == 6


def test_letting_reports_echo_adds_traffic_without_changing_the_posterior():
    local = (
        (Observation(1, 0, "reference", "biased"),),
        (Observation(1, 1, "external", "clear"),),
        (Observation(1, 2, "link_ping", "echo"),),
    )
    tables = tuple(learn_scripted() for _ in local)
    direct_forwarding = relay(local, tables, CHAIN, 2)
    echoed = relay(local, tables, CHAIN, 2, replay=True)

    assert echoed.reports_sent > direct_forwarding.reports_sent
    for expected, actual in zip(direct_forwarding.organisms, echoed.organisms, strict=True):
        assert actual.seen == expected.seen
        np.testing.assert_array_equal(actual.posterior, expected.posterior)


def test_fixed_probe_budget_matches_pair_and_cut_isolates_the_far_end():
    conditions = compare(cases_per_cause=128, seed=20261208)
    pair = conditions[PAIR_BASELINE].outcomes
    one_hop = conditions[ONE_HOP].outcomes
    full = conditions[TWO_HOPS].outcomes
    cut = conditions[CUT].outcomes

    np.testing.assert_array_equal(full, np.repeat(pair[:, :1], 3, axis=1))
    np.testing.assert_array_equal(one_hop[:, 1], full[:, 1])
    np.testing.assert_array_equal(cut[:, 2], conditions[ISOLATED].outcomes[:, 2])
    assert np.mean(one_hop[:, (0, 2)] == CORRECT) < np.mean(full[:, (0, 2)] == CORRECT)
    assert conditions[TWO_HOPS].reports_sent == 2 * conditions[PAIR_BASELINE].reports_sent
    np.testing.assert_array_equal(conditions[ECHO].outcomes, full)


def test_extra_independent_probe_reduces_abstention_but_can_add_wrong_calls():
    conditions = compare(cases_per_cause=128, seed=20261208)
    base = conditions[TWO_HOPS].outcomes
    extra = conditions[EXTRA_PROBE].outcomes

    assert np.mean(extra == CORRECT) > np.mean(base == CORRECT)
    assert np.mean(extra == ABSTAIN) < np.mean(base == ABSTAIN)
    assert np.mean(extra == WRONG) > np.mean(base == WRONG)
