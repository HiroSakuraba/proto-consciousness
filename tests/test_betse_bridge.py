import importlib.util

import pytest

from proto_consciousness import betse_bridge as bb

needs_betse = pytest.mark.skipif(importlib.util.find_spec("betse") is None,
                                 reason="live co-simulation needs BETSE 1.5 installed")


def test_bio_betse_surrogate_closes_betse_disagreements():
    res = bb.verify_surrogate_vs_betse()
    c = res["checks"]
    assert c["pump_jump_error_reduced"]
    assert c["insular_spread_zero_in_BIO"]
    assert c["insular_spread_present_in_BIO_BETSE"]


@needs_betse
def test_live_betse_cosim_focal_brownout_and_rescue():
    ctrl = bb.run_live_betse_cosim("control")
    brown = bb.run_live_betse_cosim("focal_brownout")
    rescue = bb.run_live_betse_cosim("brownout_with_fuel_rescue")
    assert rescue["max_ledger_error"] < 1e-11
    assert brown["final"]["lesion_vm_mV"] - ctrl["final"]["lesion_vm_mV"] > 15.0
    assert brown["final"]["lesion_vm_mV"] - rescue["final"]["lesion_vm_mV"] > 15.0


@needs_betse
def test_live_betse_plastic_gj_compartments():
    res = bb.run_plastic_gj_betse_study()
    c = res["checks"]
    assert c["max_ledger_error"] < 1e-11
    assert c["plastic_beats_none_ess"]
    assert c["plastic_beats_uniform_ess"]
    assert c["plastic_more_polarized_than_none_mV"] > 20.0
    assert c["plastic_more_polarized_than_uniform_mV"] > 5.0


@needs_betse
def test_paracrine_ion_channel_relay_surrogate_and_betse():
    res = bb.run_paracrine_betse_study()
    c = res["checks"]
    assert c["surrogate_excitatory_works"]
    assert c["surrogate_inhibitory_works"]
    assert c["betse_excitatory_depolarizes_neighbors"]
    assert c["betse_inhibitory_hyperpolarizes_neighbors"]
