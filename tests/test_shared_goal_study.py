import pytest

from proto_consciousness.reserve_goal_study import acquire
from proto_consciousness.shared_goal_study import PORT, Request, episode, grants


def test_protected_allocator_funds_an_urgent_floor_before_the_larger_bid():
    requests = (Request(0, 0.26, 2.0), Request(0, 0.26, 0.3, 0.2))
    assert grants(PORT, requests, "priority") == (PORT, 0.0)
    assert grants(PORT, requests, "protected") == pytest.approx((0.06, 0.2))
    assert grants(0.1, requests, "protected") == pytest.approx((0.0, 0.1))


def test_memory_transplant_changes_paid_delayed_allocation_under_equal_physics():
    seed = 2600
    history = acquire(seed)
    steady = episode(seed, "overlap", history["steady"]["trace"], "protected", keep=True)
    interruption = episode(seed, "overlap", history["interrupted"]["trace"], "protected", keep=True)
    assert [r["inlet"] for r in steady["rows"]] == [r["inlet"] for r in interruption["rows"]]
    assert interruption["early_a"] > steady["early_a"]
    assert interruption["early_b"] < steady["early_b"]
    for result in (steady, interruption):
        assert result["bridge_survived"]
        assert result["energy_error"] < 1e-9
        assert result["rows"][0]["allocated"] == (0.0, 0.0)
        assert result["rows"][1]["received"] == (0.0, 0.0)
        assert max(sum(r["allocated"]) for r in result["rows"]) <= PORT + 1e-12
