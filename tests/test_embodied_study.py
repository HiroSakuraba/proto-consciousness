import numpy as np
import pytest

from proto_consciousness.adaptive_relay import Network, edge, seed_ring
from proto_consciousness.embodied_study import (
    CAUSES,
    INITIAL_RESERVE,
    SIZE,
    Body,
    Incident,
    World,
    base_model,
    choose_probe,
    experiment,
    matrices,
    take_reading,
)


def test_remote_probe_requires_powered_route_and_debits_both_regions():
    links = seed_ring(SIZE) | {edge(0, 20)}
    incident = Incident(179, 0, 20, 0, False)
    world = World(True, False, False)
    body = Body(Network(SIZE, links), 0, False)
    take_reading(body, incident, world, 0, 1, training=False)
    assert body.tick == 3
    assert body.traffic_cost == 40
    assert body.active_energy == pytest.approx(6.8)
    assert body.reserves[0] < INITIAL_RESERVE
    assert body.reserves[1] < INITIAL_RESERVE
    assert body.energy_error < 1e-10

    severed = Body(Network(SIZE, links, failed=20), 0, False)
    assert take_reading(severed, incident, world, 0, 1, training=False) is None
    assert severed.deliveries[0].traffic.failures >= 1
    assert severed.active_energy > 0
    assert severed.energy_error < 1e-10


def test_clamp_erases_trend_influence_at_equal_reserve():
    # A low reserve and credible remote probe create a genuine policy choice.
    links = seed_ring(SIZE)
    warming = Body(Network(SIZE, links), 0, False)
    declining = Body(Network(SIZE, links), 0, True)
    assert warming.reserves == declining.reserves
    assert warming.sensed_trend > 0 > declining.sensed_trend
    for body in (warming, declining):
        body.reserves[0] = 16.25
    model = matrices(base_model())
    prob = np.full(len(CAUSES), 1 / len(CAUSES))

    def choice(body, *, clamp):
        return choose_probe(body, 0, 10, prob, model, [0, 0, 2], clamp=clamp)

    assert choice(warming, clamp=True) == choice(declining, clamp=True) == 2
    assert choice(warming, clamp=False) == choice(warming, clamp=True)
    assert choice(declining, clamp=False) is None


@pytest.mark.parametrize("cause", range(len(CAUSES)))
def test_corrective_action_needs_to_restore_physical_motion(cause):
    world = World(*(i == cause for i in range(len(CAUSES))))
    assert not world.can_move()
    world.repair((cause + 1) % len(CAUSES))
    assert not world.can_move()
    world.repair(cause)
    assert world.can_move()


def test_small_experiment_pairs_ablations_and_conserves_energy():
    report = experiment(seeds=1, pairs=8, epochs=2)
    assert report["training"][0]["learned_wire"] == report["training"][0]["matched_wire"]
    for condition in report["conditions"].values():
        assert condition["clamp_trend"]["first_action_switches"] == 0
        for arm in condition.values():
            assert arm["pairs"] == 8
            assert arm["pooled"]["max_energy_error"] < 1e-10
            assert arm["pooled"]["correct"] + arm["pooled"]["wrong"] <= 1
            assert arm["pooled"]["recovered_by_deadline"] <= arm["pooled"]["correct"]
