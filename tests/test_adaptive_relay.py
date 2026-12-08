from collections import Counter

from proto_consciousness.adaptive_relay import (
    Adaptation,
    Delivery,
    Network,
    distance,
    route_incident,
    seed_ring,
)
from proto_consciousness.adaptive_study import fixed_relays, randomized_links, workload
from proto_consciousness.regional_relay import SPLIT_RELAY, networks
from proto_consciousness.two_organisms import Observation


def test_shortcuts_require_referrals_from_distinct_acknowledged_incidents():
    learner = Adaptation(Network(8, seed_ring(8)), upkeep=0.25, allow_seed_expiry=False)
    path = (0, 1, 2)
    duplicate_in_one_incident = Delivery(acknowledged=[path, path])
    learner.update([duplicate_in_one_incident], epoch=0)
    assert (0, 2) not in learner.network.links

    learner.update([Delivery(acknowledged=[path]), Delivery(acknowledged=[path])], epoch=1)
    assert (0, 2) in learner.network.links
    assert learner.handshake_hops == 4
    assert learner.handshake_cost == 36
    assert learner.built_wire == 2

    learner.update([], epoch=2)
    assert (0, 2) in learner.network.links
    learner.update([], epoch=3)
    assert learner.network.links == seed_ring(8)
    assert learner.shortcuts_retired == 1


def test_seed_expiry_is_a_separate_condition():
    learner = Adaptation(Network(8, seed_ring(8)), upkeep=0.5, allow_seed_expiry=True)
    for epoch in range(2):
        learner.update([Delivery(acknowledged=[(1, 2)])], epoch)
    assert learner.network.links == {(1, 2)}
    assert learner.seed_links_retired == 7
    assert learner.maintenance_cost == 8


def test_timeout_and_repair_consume_the_same_traffic_budget():
    links = {(0, 1), (1, 2), (0, 7), (2, 7)}
    obs = Observation(0, 0, "reference", "clean")
    network = Network(8, links, failed=1)
    too_early = route_incident(network, 2, (obs,), deadline=2, hop_budget=10, cost_budget=100)
    assert too_early.observations == []
    assert too_early.traffic.failures == 1
    assert network.local_failures == {0: {1}}

    limited = route_incident(Network(8, links, failed=1), 2, (obs,), deadline=4, hop_budget=2, cost_budget=100)
    assert limited.observations == []
    assert limited.traffic.hops == 2

    repaired = route_incident(Network(8, links, failed=1), 2, (obs,), deadline=4, hop_budget=5, cost_budget=100)
    assert repaired.observations == [obs]
    assert repaired.repair_ticks == [3]
    assert repaired.acknowledged == [(0, 7, 2)]
    assert repaired.traffic.failures == 1
    assert repaired.traffic.forwards == repaired.traffic.acknowledgments == 2
    assert repaired.traffic.hops == 5
    assert repaired.traffic.cost == 49

    energy_limited = route_incident(
        Network(8, links, failed=1), 2, (obs,), deadline=4, hop_budget=5, cost_budget=28
    )
    assert energy_limited.observations == []
    assert energy_limited.traffic.cost == 18


def test_control_matches_shortcut_length_multiset_and_keeps_surviving_seed_links():
    links = {(0, 1), (13, 14), (0, 3), (4, 7), (2, 7), (3, 10)}
    matched = randomized_links(16, links, seed=43)
    assert matched != links
    assert matched & seed_ring(16) == links & seed_ring(16)
    assert Counter(distance(16, *e) for e in matched) == Counter(distance(16, *e) for e in links)
    assert fixed_relays(128) == networks()[SPLIT_RELAY]


def test_shift_changes_receivers_and_gives_them_more_distant_sources():
    normal = workload(128, per_cause=5, seed=42, shifted=False)
    shifted = workload(128, per_cause=5, seed=42, shifted=True)
    assert [row.cause for row in normal] == [row.cause for row in shifted]
    assert all(row.destination < 64 for row in normal)
    assert all(row.destination >= 64 for row in shifted)
    assert sum(distance(128, row.destination, obs.origin) for row in shifted for obs in row.observations) > sum(
        distance(128, row.destination, obs.origin) for row in normal for obs in row.observations
    )
