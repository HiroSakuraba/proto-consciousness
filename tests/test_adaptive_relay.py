from collections import Counter
from random import Random

from proto_consciousness.adaptive_relay import (
    Adaptation,
    Delivery,
    Network,
    QUIET_EPOCHS,
    ROUTE_MEMORY_LIFETIME,
    distance,
    route_incident,
    seed_ring,
)
from proto_consciousness.adaptive_study import build_layouts, fixed_relays, randomized_links, workload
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


def test_scout_can_open_paid_trial_links_without_any_acknowledged_reports():
    initial = seed_ring(32)
    learner = Adaptation(
        Network(32, initial), upkeep=0.5, allow_seed_expiry=False,
        explore=True, exploration_rng=Random(7),
    )
    learner.update([], epoch=0)
    added = learner.network.links - initial
    assert added
    assert len(added) == learner.scout_trials
    assert learner.handshake_hops == 0
    assert learner.beacon_hops >= 2 * len(added)
    assert learner.beacon_cost >= 16 * len(added) + 2 * learner.built_wire
    assert learner.beacon_hops <= 2 * learner.network.size

    learner.explore = False
    for epoch in range(1, QUIET_EPOCHS + 1):
        learner.update([], epoch)
    assert learner.network.links == initial
    assert learner.shortcuts_retired == len(added)


def test_guarded_retirement_pays_for_a_fresh_detour_before_each_removal():
    links = {(0, 1), (0, 2), (1, 2), (2, 3)}
    learner = Adaptation(
        Network(8, links), upkeep=1.0, allow_seed_expiry=True, guard_retirement=True
    )
    learner.quiet.update({(0, 2): QUIET_EPOCHS - 1, (1, 2): QUIET_EPOCHS - 1})
    learner.update([], epoch=0)

    # Each of these links is dispensable alone. Removing both would split the
    # graph, so the second check must see the effect of the first retirement.
    assert learner.network.links == links - {(0, 2)}
    assert learner.shortcuts_retired == 1
    assert learner.seed_links_retired == 0
    assert learner.retirements_deferred == 1
    assert 4 <= learner.audit_hops <= learner.network.size
    assert learner.audit_cost > 0


def test_route_memory_comes_from_a_paid_acknowledgment_on_the_same_wiring():
    links = {(0, 1), (0, 7), (3, 7)}
    report = (Observation(0, 0, "reference", "clean"),)
    network = Network(8, links, use_route_memory=True)

    cold = route_incident(network, 3, report, deadline=2, hop_budget=12, cost_budget=200)
    assert cold.observations == []
    assert not network.remembered[0]

    learned = route_incident(network, 3, report, deadline=4, hop_budget=12, cost_budget=200)
    assert learned.acknowledged == [(0, 7, 3)]
    assert learned.traffic.acknowledgments == 2
    assert network.recall(0, 3) == 7

    warm = route_incident(network, 3, report, deadline=2, hop_budget=12, cost_budget=200)
    assert warm.observations == list(report)
    assert warm.traffic.forwards == 2
    assert network.links == links

    for _ in range(ROUTE_MEMORY_LIFETIME):
        route_incident(network, 3, (), deadline=2, hop_budget=12, cost_budget=200)
    stale = route_incident(network, 3, report, deadline=2, hop_budget=12, cost_budget=200)
    assert stale.observations == []
    assert network.recall(0, 3) is None


def test_mutation_suite_isolates_memory_and_gives_each_wiring_a_matched_control():
    layouts = build_layouts(size=32, seed=42, epochs=2, mutation_options=True)
    for name, layout in layouts.items():
        if layout.memory_reference:
            assert layout.links == layouts[layout.memory_reference].links
        elif layout.adaptation:
            matched = layouts[f"{name} / random wiring"].links
            assert Counter(distance(32, *link) for link in layout.links) == Counter(
                distance(32, *link) for link in matched
            )
            trained = layout.adaptation
            assert trained.beacon_hops + trained.audit_hops + trained.handshake_hops <= 2 * 2 * 32
