from proto_consciousness.cellular_mechanisms_study import (
    make_large_environment,
    simulate_ei_myelin,
)
from proto_consciousness.trilogy_validation_battery import (
    LOCKED_SETTING,
    _make_custom_sheet,
    _run_epistemic_episode,
    _run_kuramoto_phase_slot_trial,
    run_adaptive_two_tier,
)
from proto_consciousness.unified_trilogy_study import make_mixed_brownout_environment


def test_adaptive_two_tier_conserves_fuel_across_paces():
    for pace in (1, 2, 3):
        world = _make_custom_sheet(17, "noisy", width=12, height=4, pace=pace)
        trace = simulate_ei_myelin(world, mode="adaptive_1hop", seed=17)
        res = run_adaptive_two_tier(world, LOCKED_SETTING, trace, width=12, height=4, use_adrenal=True)
        assert res["ledger_error"] < 1e-9
        assert res["ignitions"] > 0.0
        assert res["circ_mobilized"] > 0.0


def test_kuramoto_dual_slot_phase_multiplexing_decodes_cleanly_and_conserves_fuel():
    world, brownout = make_mixed_brownout_environment(23, "noisy")
    trace = simulate_ei_myelin(world, mode="adaptive_1hop", seed=23)

    slotted = _run_kuramoto_phase_slot_trial(world, brownout, trace, "phase_slots", seed=23)
    open_c = _run_kuramoto_phase_slot_trial(world, brownout, trace, "open_collision", seed=23)
    shuf = _run_kuramoto_phase_slot_trial(world, brownout, trace, "shuffled_slots", seed=23)

    assert all(r["ledger_error"] < 1e-9 for r in (slotted, open_c, shuf))
    assert slotted["decode_acc"] > 0.90
    assert open_c["decode_acc"] < 0.75
    assert shuf["decode_acc"] < 0.75


def test_active_epistemic_probing_conserves_fuel_and_probes_selectively():
    world, brownout = make_mixed_brownout_environment(29, "burst")
    trace = simulate_ei_myelin(world, mode="adaptive_1hop", seed=29)

    active = _run_epistemic_episode(world, brownout, trace, "active_epistemic", seed=29)
    always = _run_epistemic_episode(world, brownout, trace, "always_probe", seed=29)
    wait = _run_epistemic_episode(world, brownout, trace, "wait", seed=29)

    assert all(r["ledger_error"] < 1e-9 for r in (active, always, wait))
    assert 0.0 < active["probes"] < always["probes"]
    assert wait["probes"] == 0.0
