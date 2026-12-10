import pytest

from proto_consciousness.mitochondrial_brownout_study import (
    CAUSES,
    FUSION_COST,
    NORMAL_FUEL,
    OBSERVATION_TICK,
    Body,
    Cell,
    Controller,
    defend_capacity,
    disturbance,
    episode,
    learn_capacity_goal,
    study,
)


@pytest.mark.parametrize("pools", [2, 3, 4])
def test_fusion_is_paid_and_conserves_mass_and_working_material(pools):
    cell = Cell.make(pools)
    pooled = Cell.make(1)
    assert cell.mass == pytest.approx(pooled.mass)
    assert cell.capacity == pytest.approx(pooled.capacity)
    assert cell.output(NORMAL_FUEL) == pytest.approx(pooled.output(NORMAL_FUEL))

    body = Body([cell])
    assert not body.fuse(0, NORMAL_FUEL)
    body.damage_cell(0, 0.58)
    mass, working = body.total_mass, body.total_working
    assert not body.fuse(0, 0.40)
    assert body.fuse(0, NORMAL_FUEL)
    assert len(cell.pools) == pools - 1
    assert cell.capacity > 0.58
    assert body.total_mass == pytest.approx(mass)
    assert body.total_working == pytest.approx(working)
    assert body.spent["fusion"] == pytest.approx(FUSION_COST)
    assert max(body.errors().values()) < 1e-9


def test_unaffordable_fusion_does_not_change_structure():
    body = Body([Cell.make(3)], fuel=FUSION_COST / 2)
    body.damage_cell(0, 0.58)
    pools = list(body.cells[0].pools)
    assert not body.fuse(0, NORMAL_FUEL)
    assert body.cells[0].pools == pools
    assert not body.spent


def test_matching_brownouts_diverge_only_after_the_paid_test():
    runs = {}
    for cause in CAUSES:
        # The message arrives after the pulse. It must not overwrite the result.
        scene = disturbance(3, cause, 0, 4, 2)
        body = Body([Cell.make(3)])
        run = episode(body, scene, Controller("reactive"), record=True)
        runs[cause] = run
        assert run["action_tick"] == OBSERVATION_TICK + 1
        assert body.spent["probe"] > 0
        assert max(body.errors().values()) < 1e-9

    first = OBSERVATION_TICK
    assert runs["substrate"]["trace"][first]["service"] == pytest.approx(
        runs["damage"]["trace"][first]["service"]
    )
    assert runs["substrate"]["context"] == "pulse_gain"
    assert runs["substrate"]["action"] == "redirect"
    assert runs["damage"]["context"] == "pulse_flat"
    assert runs["damage"]["action"] == "repair"
    assert runs["damage"]["fused"]
    assert runs["damage"]["routed_fuel"] == 0.0
    assert runs["substrate"]["donor_draw"] == 0.0


def test_capacity_goal_history_is_transferred_by_the_carrier():
    mild, mild_ledger = learn_capacity_goal(42, False, 3)
    severe, severe_ledger = learn_capacity_goal(42, True, 3)
    original = defend_capacity(3, mild)
    swapped = defend_capacity(3, severe)
    erased = defend_capacity(3, (0.0, 0.0, 0.0))
    assert swapped["capacity"] > original["capacity"] > erased["capacity"]
    assert swapped["donor_draw"] > original["donor_draw"] > erased["donor_draw"]
    assert max(*mild_ledger.values(), *severe_ledger.values(), *swapped["ledger"].values()) < 1e-9


def test_two_lesion_study_checks_crossover_and_erases_only_forecast():
    result = study(seeds=2, development=12)
    assert result["gate"]["passed"]
    assert len(result["trials"]) == 36
    assert len(result["light_cone"]) == 9
    assert max(result["max_ledger_error"].values()) < 1e-9
    for row in result["trials"]:
        assert row["targets"][0] != row["targets"][1]
        assert row["causes"][0] != row["causes"][1]
        arms = row["arms"]
        assert arms["forecast_erased"]["midpoint"] == arms["learned"]["midpoint"]
        assert arms["forecast_erased"]["first"] == arms["learned"]["first"]
        assert not arms["one_pool"]["second"]["fused"]
        assert not arms["no_fusion"]["second"]["fused"]
