from dataclasses import replace

import numpy as np

from proto_consciousness import cell_model as cm
from proto_consciousness import compartments as C

IT_FEATURES = {"soma radius": 10.3, "dendrite total length": 4404.0, '"apical" total length': 2313.0,
               "dendrite mean neurite radius": 0.42, "stems": 7.0, "dendrite max path distance to soma": 484.0,
               "mean initial segment radius": float("nan")}
PV_FEATURES = {"soma radius": 10.7, "dendrite total length": 1537.0, '"apical" total length': float("nan"),
               "dendrite mean neurite radius": 0.40, "stems": 6.0, "dendrite max path distance to soma": 238.0,
               "mean initial segment radius": 0.30}


def test_geometry_is_physical_and_the_tree_is_right():
    py = C.morphology_from_features(IT_FEATURES, pyramidal=True)
    iv = C.morphology_from_features(PV_FEATURES, pyramidal=False)
    for m in (py, iv):
        assert all(a > 0 for a in m.area_cm2) and all(g > 0 for g in m.coupling_uS[1:])
        assert 1e-5 < sum(m.area_cm2) < 1e-3          # 0.01 to 1 mm2 of membrane
    assert py.parent == (-1, C.SOMA, C.SOMA, C.SOMA)       # basal and apical both on the soma
    assert iv.parent == (-1, C.SOMA, C.SOMA, C.DEND_A)     # distal dendrite hangs off the proximal
    assert C.morphology_from_features(IT_FEATURES, True, coupling=2.0).coupling_uS[2] == 2 * py.coupling_uS[2]


def test_soma_only_cell_matches_the_single_compartment_model():
    a = cm.ephys_batch([(cm.NEURON_E, None)], step_ms=600.0, settle_ms=1000.0)[0]
    b = C.ephys_batch([(cm.NEURON_E, C.soma_only(cm.NEURON_E), 1.0)])[0]
    # resting ion drift is absent here (fixed concentrations), so rest may differ by a mV or two
    assert abs(a["rest_mV"] - b["rest_mV"]) < 3.0
    assert abs(a["input_resistance_MOhm"] / b["input_resistance_MOhm"] - 1.0) < 0.05
    assert abs(a["ap_halfwidth_ms"] - b["ap_halfwidth_ms"]) < 0.1
    assert a["max_rate_Hz"] == b["max_rate_Hz"]


def test_tree_solver_gives_the_analytic_input_resistance_of_a_passive_cell():
    passive = replace(cm.NEURON_I, name="passive", expr={"k2p": 1.0})
    morph = C.morphology_from_features(PV_FEATURES, pyramidal=False)
    f = C.ephys_batch([(passive, morph, 1.0)], step_ms=600.0, settle_ms=300.0)[0]
    g_leak = cm.PARTS["k2p"][1] * 1e3                     # uS per cm2 of membrane
    G = [a * g_leak for a in morph.area_cm2]
    gc = morph.coupling_uS
    series = lambda a, b: 1.0 / (1.0 / a + 1.0 / b)
    y_b = series(gc[3], G[3])
    y_a = series(gc[2], G[2] + y_b)
    y_ais = series(gc[1], G[1])
    r_in = 1.0 / (G[0] + y_a + y_ais)                     # MOhm (1/uS)
    assert abs(f["input_resistance_MOhm"] / r_in - 1.0) < 0.01


def test_compartment_fit_runs_one_generation():
    import pandas as pd
    from proto_consciousness import cell_atlas as A
    tgt = pd.DataFrame([{"family": "Pvalb", "feature": k, "median": 1.0, "q25": 0.0, "q75": 1.35}
                        for k in A.FIT_FEATURES])
    allen = pd.DataFrame(100.0, index=["Pvalb"], columns=list(A.FIT_PARTS))
    st = A.fit_families(tgt, allen, families=("Pvalb",), generations=1, lam=2, mu=1, log=None,
                        spec=A.COMPARTMENTS, ctx={"Pvalb": PV_FEATURES})
    loss, x, feat, z = st["Pvalb"]["best"]
    assert np.isfinite(loss) and len(x) == len(A.FIT_PARTS) + len(A.MC_EXTRA)
