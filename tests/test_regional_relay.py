from collections import Counter

from proto_consciousness.regional_relay import (
    LOCAL,
    REGULAR,
    REGION_SIZE,
    SINGLE_RELAY,
    SIZE,
    SPLIT_RELAY,
    compare,
    deliver,
    networks,
    next_hops,
    regional_links,
    sample_workload,
)
from proto_consciousness.two_organisms import Observation


def test_matched_layouts_have_the_same_link_budget_and_regional_shortcuts():
    layouts = networks()
    assert all(len(links) == 2 * SIZE for links in layouts.values())
    for name, links in layouts.items():
        degree = Counter(node for edge in links for node in edge)
        assert len(degree) == SIZE
        assert all(0 <= left < right < SIZE for left, right in links)
        if name in (LOCAL, REGULAR):
            assert set(degree.values()) == {4}
        else:
            assert min(degree.values()) == 3
            assert max(degree.values()) == (7 if name == SINGLE_RELAY else 5)

        if name != LOCAL:
            shortcuts = Counter(
                (left // REGION_SIZE, right // REGION_SIZE)
                for left, right in links
                if left // REGION_SIZE != right // REGION_SIZE
            )
            assert shortcuts == Counter(regional_links())


def test_relay_consumes_a_tick_and_budget_unit_for_each_traversed_link():
    route = [1, 2, 2]
    first = Observation(0, 0, "reference", "clean")
    second = Observation(0, 0, "actuator", "strong")
    reports = (first, second)

    too_early = deliver(reports, 2, route, deadline=1, budget=4)
    assert too_early.observations == ()
    assert too_early.report_hops == 1
    one_on_time = deliver(reports, 2, route, deadline=2, budget=4)
    assert one_on_time.observations == (first,)
    assert one_on_time.report_hops == 3
    too_expensive = deliver(reports, 2, route, deadline=3, budget=3)
    assert too_expensive == one_on_time
    complete = deliver(reports, 2, route, deadline=3, budget=4)
    assert complete.observations == reports
    assert complete.report_hops == 4


def test_second_relay_leaves_a_route_after_the_first_relay_fails():
    layouts = networks()
    far_destination = 4 * REGION_SIZE + 2
    from_affected_region = 2

    healthy = next_hops(layouts[SINGLE_RELAY])
    assert healthy[far_destination][from_affected_region] is not None
    single_failed = next_hops(layouts[SINGLE_RELAY], failed_node=0)
    split_failed = next_hops(layouts[SPLIT_RELAY], failed_node=0)
    assert single_failed[far_destination][from_affected_region] is None
    assert split_failed[far_destination][from_affected_region] is not None


def test_matched_long_distance_trials_gain_deliveries_under_the_same_budget():
    incidents = sample_workload(cases_per_cause=48, seed=20261208)
    healthy = compare(incidents, deadline=8, budget=24)
    failed = compare(incidents, deadline=8, budget=24, failed_node=0)
    touched = [i for i, incident in enumerate(incidents) if incident.touches_region(0)]

    assert touched
    assert all(len(rows) == len(incidents) for rows in healthy.values())
    assert all(row.report_hops <= 24 for run in (healthy, failed) for rows in run.values() for row in rows)
    assert sum(row.complete for row in healthy[SPLIT_RELAY]) > sum(
        row.complete for row in healthy[REGULAR]
    )
    assert not any(failed[SINGLE_RELAY][i].complete for i in touched)
    assert any(failed[SPLIT_RELAY][i].complete for i in touched)
