import pytest

from proto_consciousness.mitochondrial_brownout_study import (
    CAUSES,
    NORMAL_FUEL,
    OBSERVATION_TICK,
    Body,
    Controller,
    defend_capacity,
    disturbance,
    episode,
    essential_service,
    learn_capacity_history,
    make_cell,
    matched_insult,
)


@pytest.mark.parametrize("severity", [0.51, 0.60, 0.68])
def test_both_causes_produce_the_same_initial_deficit(severity):
    fuel, hit = matched_insult(severity)
    starved = essential_service(make_cell(), fuel)
    damaged = make_cell()
    damaged.net.d = 1.0 - (1.0 - damaged.net.d) * (1.0 - hit)
    assert starved == pytest.approx(severity, abs=2e-3)
    assert essential_service(damaged, NORMAL_FUEL) == pytest.approx(severity, abs=2e-3)


def test_resting_cell_raises_no_alarm_and_ledgers_close():
    scene = disturbance(5, "sham", 0, 2, 4)
    body = Body([make_cell()])
    run = episode(body, scene, Controller("wait"))
    assert run["action"] == "wait" and run["action_tick"] is None
    assert run["essential"] == pytest.approx(19.0, abs=1e-6)
    assert max(body.errors().values()) < 1e-9


def test_matched_brownouts_diverge_only_after_the_paid_test():
    runs = {}
    for cause in CAUSES:
        scene = disturbance(3, cause, 0, 4, 2)
        body = Body([make_cell()])
        runs[cause] = episode(body, scene, Controller("reactive"), record=True)
        assert body.spent["probe"] > 0
        assert max(body.errors().values()) < 1e-9
    first = OBSERVATION_TICK
    assert runs["substrate"]["trace"][first]["service"] == pytest.approx(
        runs["damage"]["trace"][first]["service"], abs=2e-3)
    assert runs["substrate"]["action"] == "redirect"
    assert runs["damage"]["action"] == "repair"
    assert runs["damage"]["routed_fuel"] == 0.0
    assert runs["substrate"]["donor_draw"] == 0.0


def test_free_redox_reading_separates_the_causes_without_a_probe():
    readings = {}
    for cause in CAUSES:
        scene = disturbance(11, cause, 0, 1, 2)
        body = Body([make_cell()])
        run = episode(body, scene, Controller("redox_rule"))
        readings[cause] = run
        assert run["pulse_response"] is None
        assert "probe" not in body.spent
    assert readings["substrate"]["context"] == "redox_oxidized"
    assert readings["damage"]["context"] == "redox_reduced"
    assert readings["substrate"]["redox_reading"] < readings["damage"]["redox_reading"]


def test_memory_transplant_can_change_the_defended_reserve():
    severe = learn_capacity_history(4, True)
    mild = learn_capacity_history(4, False)
    assert severe.memory > mild.memory
    own = defend_capacity(severe, severe.memory)
    erased = defend_capacity(severe, 0.0)
    assert own["mass_error"] < 1e-9 and erased["mass_error"] < 1e-9
    assert own["mass"] > erased["mass"]
