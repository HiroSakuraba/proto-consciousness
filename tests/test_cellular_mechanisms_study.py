from dataclasses import replace

import numpy as np

from proto_consciousness.cellular_mechanisms_study import (
    CircuitTrace,
    make_extended_environment,
    make_large_environment,
    make_unseen_geometry_environment,
    run_conserved_trial,
    run_neurovascular_trial,
    simulate_ei_myelin,
    simulate_eligibility_eta,
)
from proto_consciousness.transmitter_reserve_study import EVALUATE, Setting


def test_ei_myelin_conserves_fuel_and_is_causal():
    world = make_extended_environment(17, "burst")
    setting = Setting(0.14, 0.10)
    for mode in ("diffusive", "uniform_1hop", "adaptive_1hop", "yoked_random_1hop"):
        trace = simulate_ei_myelin(world, mode=mode, seed=17)
        res = run_conserved_trial(world, mode, setting, trace)
        assert res["ledger_error"] < 1e-9

    # Causality: altering future starts after cutoff cannot change pre-cutoff drive or upkeep.
    cutoff = 90
    altered = world.starts.copy()
    altered[cutoff:] = ~altered[cutoff:]
    base_tr = simulate_ei_myelin(world, mode="adaptive_1hop", seed=17)
    alt_tr = simulate_ei_myelin(replace(world, starts=altered), mode="adaptive_1hop", seed=17)
    np.testing.assert_array_equal(base_tr.drive[:cutoff], alt_tr.drive[:cutoff])
    np.testing.assert_array_equal(base_tr.upkeep[:cutoff], alt_tr.upkeep[:cutoff])


def test_neurovascular_layer_conserves_fuel_and_timing_control():
    world = make_large_environment(23, "noisy")
    trace = simulate_ei_myelin(world, mode="adaptive_1hop", seed=23)
    setting = Setting(0.14, 0.10)
    z = np.zeros_like(world.inlet)
    arms = [
        run_neurovascular_trial(world, "local", Setting(0.14, 1.0), CircuitTrace(z, z), use_glia=False, use_coupling=False),
        run_neurovascular_trial(world, "local", Setting(0.14, 1.0), CircuitTrace(z, z), use_glia=True, use_coupling=False),
        run_neurovascular_trial(world, "nv_coupled", setting, trace, use_glia=True, use_coupling=True, shift_coupling=False),
        run_neurovascular_trial(world, "nv_yoked_shift", setting, trace, use_glia=True, use_coupling=True, shift_coupling=True),
        run_neurovascular_trial(world, "oracle", Setting(0.14, 0.5), CircuitTrace(world.warning.astype(float), z), use_glia=True, use_coupling=True),
    ]
    assert all(r["ledger_error"] < 1e-9 for r in arms)
    # Coupled arm delivers fuel through the glial depot.
    assert arms[2]["glial_delivered"] > 0.0


def test_presynaptic_eligibility_gate_protects_silent_bin_and_conserves_fuel():
    world = make_unseen_geometry_environment(31)
    tr_el, p_el, mc_el, bin0_el = simulate_eligibility_eta(world, eligibility_gate=True, online_eta=True, seed=31)
    tr_fr, p_fr, mc_fr, bin0_fr = simulate_eligibility_eta(world, eligibility_gate=True, online_eta=False, seed=31)
    tr_un, p_un, mc_un, bin0_un = simulate_eligibility_eta(world, eligibility_gate=False, online_eta=True, seed=31)

    # Silent bin (bin 0) must remain identical to frozen when presynaptic eligibility gate is enabled.
    np.testing.assert_array_equal(bin0_el, bin0_fr)
    # Without the gate, unwarned shortages corrupt bin 0 during evaluation.
    assert not np.array_equal(bin0_un, bin0_fr)
    # Pre-evaluation trajectories are identical across all three arms.
    np.testing.assert_array_equal(p_el[:EVALUATE], p_fr[:EVALUATE])
    np.testing.assert_array_equal(p_el[:EVALUATE], p_un[:EVALUATE])

    setting = Setting(0.14, 0.20)
    for probs, tr, mc in ((p_el, tr_el, mc_el), (p_fr, tr_fr, mc_fr), (p_un, tr_un, mc_un)):
        res = run_conserved_trial(world, "ei_rate", setting, CircuitTrace(probs, tr.upkeep), extra_cost=mc)
        assert res["ledger_error"] < 1e-9
