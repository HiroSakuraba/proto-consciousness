import numpy as np

from proto_consciousness import atlas_cells as ac
from proto_consciousness import cell_atlas as ca
from proto_consciousness import cell_model as cm
from proto_consciousness import two_organism_study as T


def test_atlas_profiles_reproduce_the_refit_cells():
    # features of the stage 2 refit's best cells (docs/experiments/cell-atlas-stage0-2.md). The fit
    # simulated 72 cells per batch sharing one (very large) extracellular patch, so spike-shape
    # features differ by a few tenths of a mV when the cells are run alone
    it, pv, sst = ca.evaluate(["IT", "Pvalb", "Sst"], [ac.STAGE2_REFIT_X[f] for f in ("IT", "Pvalb", "Sst")])
    assert abs(it["rest_mV"] - (-64.72)) < 0.05 and abs(it["input_resistance_MOhm"] - 83.71) < 0.05
    assert it["rheobase_pA"] == 250.0 and abs(it["ahp_mV"] - (-13.69)) < 0.5
    assert abs(pv["ap_width_ms"] - 0.40) < 0.01 and pv["max_aps_600ms"] == 129.0
    assert abs(sst["rest_mV"] - (-62.39)) < 0.05 and sst["rheobase_pA"] == 60.0
    assert ac.IT.transmitter == "glutamate" and ac.PV.transmitter == "gaba" and ac.SST.transmitter == "gaba"


def test_configure_switches_cells_and_restores_the_base_tissue_exactly():
    base = T.build_tissue(7)
    try:
        T.configure("atlas", I_BG=0.5)
        atlas = T.build_tissue(7)
        assert T.I_BG == 0.5
        assert set(atlas.type_name[atlas.is_exc]) == {"IT"}
        assert set(atlas.type_name[atlas.is_inh]) == {"Pvalb", "Sst"}
        per_patch = [np.sum((atlas.patch == p) & (atlas.type_name == "Pvalb")) for p in range(atlas.n_patches)]
        assert per_patch == [T.N_I // 2] * atlas.n_patches
    finally:
        T.configure("base")
    again = T.build_tissue(7)
    assert T.I_BG == T.BASE_PARAMS["I_BG"]
    np.testing.assert_array_equal(base.expr, again.expr)
    np.testing.assert_array_equal(base.w_ampa, again.w_ampa)
    assert set(again.type_name[again.is_exc]) == {"neuron_E"}


def test_block_checks_catch_the_refit_it_cell_but_pass_the_base_neuron():
    base, it = ca.block_checks([cm.NEURON_E, ac.IT], [150.0, 203.6])
    assert not any(base[k] for k in ca.BLOCK_CHECKS)
    n_fail = sum(it[k] for k in ca.BLOCK_CHECKS)
    assert it["fails_abs700_k3.5"] and it["fails_rheo1.5_k9"] and n_fail >= 3
    feat = {k: 0.0 for k in ca.FIT_FEATURES}
    scales = {k: (0.0, 1.0) for k in ca.FIT_FEATURES}
    x = np.zeros(len(ca.FIT_PARTS) + len(ca.FIT_EXTRA))
    prior = np.zeros(len(ca.FIT_PARTS))
    assert ca.fit_loss({**feat, **it}, scales, x, prior) == ca.fit_loss(feat, scales, x, prior) + n_fail * ca.BLOCK_PENALTY
