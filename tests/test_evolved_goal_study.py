import pytest

from proto_consciousness.evolved_goal_study import EvolvedTissue, Genome, environment, select, transplant
from proto_consciousness.reserve_goal_study import DEMAND, FLOOR


def test_renewal_strength_couples_memory_repair_to_fuel_cost():
    strong = Genome(0.05, 0.5, 1.0, 1.0, 68.0, 1.0)
    weak = Genome(0.05, 0.5, 1.0, 0.15, 68.0, 1.0)
    restored = EvolvedTissue(FLOOR, (0.0, 1.0, 1.0), genome=strong).advance(DEMAND + 0.1)
    partial = EvolvedTissue(FLOOR, (0.0, 1.0, 1.0), genome=weak).advance(DEMAND + 0.1)
    exhausted = EvolvedTissue(0.0, (0.0, 1.0, 1.0), genome=strong).advance(0.0)
    assert restored["trace"] == (1.0, 1.0, 1.0)
    assert partial["trace"][0] < restored["trace"][0]
    assert partial["maintenance"] < restored["maintenance"]
    assert exhausted["maintenance"] == 0.0
    assert exhausted["trace"] == (0.0, 0.96, 0.96)


def test_selected_rules_have_elitist_fitness_and_pass_the_state_intervention():
    result = select(2, 2, [environment(0, "regular")])
    scores = [row["selected"] for row in result["history"]]
    assert scores == sorted(scores)
    test = transplant(2900, result["evolved"])
    assert test["energy_error"] < 1e-9
    assert 0.0 <= test["residual_erasure_fraction"] < 1.0
    for key, intact in test["gaps"]["intact"].items():
        assert test["gaps"]["swapped"][key] == pytest.approx(-intact)
        assert test["gaps"]["total_erasure"][key] == 0.0
