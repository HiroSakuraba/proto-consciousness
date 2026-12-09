
from proto_consciousness.front_transfer_study import (
    BLANK, TARGETS, Event, arrival, delayed_query, infer, make_body, node_at,
    scene_for, swap_case, swap_summary, timeline, trace_scene,
)


def test_front_forecast_requires_distinct_stations_and_handles_novel_locations():
    # T(x,y) = 34 + x + 2y. The query location was never supplied as a sensor.
    samples = [Event(i, p, 34 + p[0] + 2 * p[1], 24 + i)
               for i, p in enumerate(((-5, -10), (4, -10), (-1, -8), (2, -7)))]
    assert infer([samples[0], samples[0]], "plane", (1.4, 2.0)) is None
    lookup = infer(samples, "lookup", (1.4, 2.0))
    plane = infer(samples, "plane", (1.4, 2.0))
    assert lookup.eta(0) == lookup.eta(1)
    assert abs(plane.eta(0) - 34) <= 1
    assert abs(plane.eta(1) - 39) <= 1
    assert abs(delayed_query(plane, point=(-3, 2), deadline=42)["eta"] - 35) <= 1


def test_timeline_excludes_future_receipts_and_lesion_changes_the_body():
    scene = scene_for(401, "lesion", "loss_free")
    assert scene.sensors != scene_for(401, "development", "loss_free").sensors
    trace = trace_scene(scene, until=31)
    body = make_body(scene)
    assert body.network.failed == node_at(scene.center, scene.sensors[scene.seed % len(scene.sensors)])
    assert len(body.network.links) < len(make_body(scene_for(401, "layout", "loss_free")).network.links)
    beliefs = timeline(trace, "plane", (1.4, 2.0))
    assert body.network.failed not in {event.node for event in trace.events}
    assert len(trace.events) >= 2
    assert all(belief is None for belief in beliefs[:trace.events[1].received])
    assert beliefs[trace.events[1].received] is not None
    assert all(arrival(scene_for(401, name, "ordinary"), target) is None
               for name in ("away", "sham") for target in TARGETS)


def test_shared_belief_swap_moves_delayed_query_and_preparation():
    trial = swap_case(401, (1.4, 2.0))
    summary = swap_summary([trial])
    assert trial["eligible"]
    assert trial["query_site"] not in TARGETS
    assert summary["query_follows_donor"] == summary["query_changes"] == 2
    assert summary["sham_matches"] == summary["erase_suppresses_both"] == 2
    assert summary["preparation_follows_swap_direction"] == summary["sensing_and_hop_preserved"] == 2
    for world in trial["worlds"].values():
        for arm in world["arms"].values():
            assert arm["energy_error"] < 1e-6
            assert arm["prepared_tick"] is None or arm["prepared_tick"] >= BLANK
