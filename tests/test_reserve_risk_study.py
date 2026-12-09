import pytest

from proto_consciousness.reserve_goal_study import DEMAND, FLOOR, RENEWAL_COST, ReserveTissue
from proto_consciousness.reserve_risk_study import PHASES, PROFILES, QUIET_TICKS, RevisingTissue, episode


def test_larger_shortages_raise_the_target_more_and_quiet_time_lowers_it():
    risk = RevisingTissue(FLOOR)
    mean = RevisingTissue(FLOOR, risk_sensitive=False)
    original = ReserveTissue(FLOOR)
    for tissue in (risk, mean, original):
        for fuel in (0.0, 0.0, 0.65):
            tissue.advance(fuel)
    assert risk.target > mean.target == original.target
    initial_target = risk.target
    for _ in range(QUIET_TICKS):
        risk.advance(DEMAND + 0.12)
    assert risk.target == initial_target
    row = risk.advance(DEMAND + 0.12)
    assert row["target"] < initial_target
    assert row["maintenance"] == pytest.approx(RENEWAL_COST)
    assert original.target > FLOOR


@pytest.mark.parametrize("profile", PROFILES)
def test_same_body_releases_reserve_after_a_matched_risk_episode(profile):
    risk = episode(2300, profile, "risk_revising", 3.20, 64, keep_trace=True)
    original = episode(2300, profile, "original", 3.20, 64, keep_trace=True)
    for phase in PHASES:
        assert [r["inlet"] for r in risk["traces"][phase]] == [r["inlet"] for r in original["traces"][phase]]
        assert risk["phases"][phase]["energy_error"] < 1e-9
    for before, after in zip(PHASES, PHASES[1:]):
        assert risk["phases"][before]["final_reserve"] == risk["phases"][after]["initial_reserve"]
    assert risk["adapted_both_ways"]
    assert risk["phases"]["steady_after"]["released"] > 0.25
    assert original["phases"]["steady_after"]["released"] == 0.0
