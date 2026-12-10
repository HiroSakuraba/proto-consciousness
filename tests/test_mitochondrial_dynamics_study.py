from proto_consciousness.cellular_mechanisms_study import simulate_ei_myelin
from proto_consciousness.mitochondrial_dynamics_study import (
    LOCKED_SETTING,
    run_mitochondrial_trial,
)
from proto_consciousness.option5_two_tier_study import make_partitioned_large_environment


def test_mitochondrial_dynamics_conserves_both_fuel_and_organelles():
    world = make_partitioned_large_environment(17, "burst")
    trace = simulate_ei_myelin(world, mode="adaptive_1hop", seed=17)

    static = run_mitochondrial_trial(world, LOCKED_SETTING, trace, use_miro=False, use_tnt=False, seed=17)
    miro = run_mitochondrial_trial(world, LOCKED_SETTING, trace, use_miro=True, use_tnt=False, seed=17)
    full = run_mitochondrial_trial(world, LOCKED_SETTING, trace, use_miro=True, use_tnt=True, seed=17)
    yoked = run_mitochondrial_trial(
        world, LOCKED_SETTING, trace, use_miro=True, use_tnt=True, yoked_routing=True, seed=17
    )

    for res in (static, miro, full, yoked):
        assert res["fuel_error"] < 1e-9
        assert res["mito_error"] < 1e-9

    assert static["miro_moved"] == 0.0 and static["tnt_moved"] == 0.0
    assert miro["miro_moved"] > 0.0 and miro["tnt_moved"] == 0.0
    assert full["miro_moved"] > 0.0 and full["tnt_moved"] > 0.0
    assert full["score"] > static["score"]
