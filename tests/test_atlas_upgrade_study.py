from proto_consciousness.cellular_mechanisms_study import (
    make_large_environment,
    simulate_ei_myelin,
)
from proto_consciousness.atlas_upgrade_study import (
    LOCKED_SETTING,
    _make_custom_sheet,
    run_dual_adrenal_trial,
    run_opc_microglia_trial,
    run_trn_ach_lcne_trial,
)
from proto_consciousness.unified_trilogy_study import (
    make_lesioned_environment,
    make_mixed_brownout_environment,
)


def test_dual_adrenal_conserves_fuel_and_activates_cortex_on_slow_fronts():
    for pace in (1, 2, 3):
        world = _make_custom_sheet(17, "noisy", width=12, height=4, pace=pace)
        trace = simulate_ei_myelin(world, mode="adaptive_1hop", seed=17)
        res = run_dual_adrenal_trial(world, LOCKED_SETTING, trace, width=12, height=4, use_cortex=True)
        assert res["ledger_error"] < 1e-9
        assert res["circ_mobilized"] > 0.0
        assert (res["medulla_ign"] + res["cortex_ign"]) > 0.0


def test_opc_microglia_conserves_fuel_and_prunes_on_healthy_sheet():
    healthy = make_large_environment(23, "clean")
    tr_h = simulate_ei_myelin(healthy, mode="adaptive_1hop", seed=23)
    res_h = run_opc_microglia_trial(healthy, LOCKED_SETTING, tr_h, use_opc_gate=True)

    lesioned = make_lesioned_environment(23, "clean")
    tr_l = simulate_ei_myelin(lesioned, mode="adaptive_1hop", seed=23)
    res_l = run_opc_microglia_trial(lesioned, LOCKED_SETTING, tr_l, use_opc_gate=True)

    assert res_h["ledger_error"] < 1e-9
    assert res_l["ledger_error"] < 1e-9
    assert res_l["gap_flow"] > res_h["gap_flow"]


def test_trn_ach_lcne_conserves_fuel_and_separates_probe_ablation():
    world, brownout = make_mixed_brownout_environment(29, "burst")
    trace = simulate_ei_myelin(world, mode="adaptive_1hop", seed=29)

    full = run_trn_ach_lcne_trial(world, brownout, trace, use_trn_l6=True, use_ach_probe=True, seed=29)
    no_ach = run_trn_ach_lcne_trial(world, brownout, trace, use_trn_l6=True, use_ach_probe=False, seed=29)

    assert full["ledger_error"] < 1e-9
    assert no_ach["ledger_error"] < 1e-9
    assert full["probes"] > 0.0
    assert no_ach["probes"] == 0.0
    assert full["d2_nogo"] > no_ach["d2_nogo"]
