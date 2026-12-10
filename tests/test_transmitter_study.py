from math import isclose

from proto_consciousness.transmitter_study import (
    ARMS, RETENTION, SECOND, SIZE, Setting, World, make_network, run_trial, spread,
)


def test_signal_diffuses_one_hop_and_only_decay_removes_it():
    graph = make_network()
    field = [0.0] * SIZE
    field[0] = 1.0
    graph.remove(0, 1)
    received = spread(graph, field)
    assert isclose(sum(received), RETENTION)
    assert received[1] == 0.0
    assert {i for i, value in enumerate(received) if value} == {0, *graph.neighbors[0]}


def test_interventions_share_first_episode_and_keep_counting_fuel():
    world = World.make(41, "noisy")
    setting = Setting(0.4, 0.6)
    adaptive = run_trial(world, "adaptive", setting, trace=True)
    for arm in ARMS:
        row = run_trial(world, arm, setting, trace=True)
        assert row["max_energy_error"] < 1e-8
        assert min(stock for tick in row["trace"] for stock in tick["stock"]) >= 0.0
        if arm in ("frozen", "reset", "blocked"):
            assert row["trace"][:SECOND] == adaptive["trace"][:SECOND]
            assert row["trace"][SECOND:] != adaptive["trace"][SECOND:]
        if arm in ("frozen", "blocked"):
            assert all(tick["gain"] == row["trace"][SECOND - 1]["gain"]
                       for tick in row["trace"][SECOND:])
    assert adaptive["gain_sd"] > 0.0
    assert adaptive["release_cost"] > 0.0
