import numpy as np
import pandas as pd

from proto_consciousness import cell_atlas as A
from proto_consciousness import cell_model as cm


def test_allen_labels_map_to_cortical_subclasses_and_drop_hippocampus():
    assert A.allen_subclass("108_Pvalb") == "Pvalb"
    assert A.allen_subclass("229_L6 IT CTX") == "IT"
    assert A.allen_subclass("374_Oligo") == "Oligo"
    assert A.allen_subclass("12_L5 PT CTX") == "ET"
    assert A.allen_subclass("301_CA1-ProS") is None


def test_every_model_part_with_genes_is_a_model_part():
    assert set(A.PART_GENES) <= set(cm.PART_NAMES)
    assert set(A.FIT_PARTS) <= set(A.PART_GENES)
    assert not set(A.MISSING_GENES) & set(cm.PART_NAMES)


def test_to_scala_converts_sag_and_counts_spikes_in_600_ms():
    f = {"rest_mV": -70.0, "input_resistance_MOhm": 100.0, "tau_ms": 10.0, "sag_ratio": 0.2,
         "rheobase_pA": 80.0, "max_rate_Hz": 50.0, "ap_threshold_mV": -40.0, "ap_halfwidth_ms": 0.5,
         "ahp_mV": -15.0, "adaptation_index": 0.1}
    s = A.to_scala(f)
    assert abs(s["sag"] - 1.25) < 1e-12           # peak / steady = 1 / (1 - fractional sag)
    assert s["max_aps_600ms"] == 30.0


def _toy_targets():
    rows = []
    for fam, n_phys in (("IT", 40), ("ET", 12), ("Pvalb", 10), ("Sst", 100), ("Vip", 0), ("Lamp5", 0)):
        for feat in A.SCALA_FEATURES.values():
            rows.append({"family": fam, "temperature": "room", "feature": feat, "n": 50,
                         "median": -60.0 if feat in A.VOLTAGE_FEATURES else 100.0, "q25": 0.0, "q75": 1.0})
            if n_phys:
                rows.append({"family": fam, "temperature": "physiological", "feature": feat, "n": n_phys,
                             "median": -58.0 if feat in A.VOLTAGE_FEATURES else 50.0, "q25": 0.0, "q75": 1.0})
    return pd.DataFrame(rows)


def test_room_only_families_are_shifted_by_the_shared_families_change():
    tg = A.fit_targets(_toy_targets())
    vip = tg[tg.family == "Vip"].set_index("feature")
    assert vip.loc["rest_mV", "median"] == -58.0              # +2 mV, additive
    assert vip.loc["input_resistance_MOhm", "median"] == 50.0  # x0.5, multiplicative
    assert (vip.source == "room, shifted").all()
    assert (tg[tg.family == "IT"].source == "physiological").all()


def test_make_profile_scales_parts_area_and_threshold():
    x = np.zeros(len(A.FIT_PARTS) + len(A.FIT_EXTRA))
    x[A.FIT_PARTS.index("kv3")] = 1.0
    n = len(A.FIT_PARTS)
    x[n], x[n + 2], x[n + 3] = 1.0, 5.0, -3.0
    p = A.make_profile("Pvalb", x)
    assert abs(p.level("kv3") - 2 * cm.NEURON_I.level("kv3")) < 1e-12
    assert abs(p.area_cm2 - 2 * cm.NEURON_I.area_cm2) < 1e-18
    assert p.vt == cm.NEURON_I.vt + 5.0
    assert p.vt_k == cm.NEURON_I.vt + 2.0
    assert p.level("kv1") == A.ABSENT_START        # absent in the base cell: starts at ABSENT_START
    assert p.transmitter == "gaba"
    assert A.make_profile("IT", np.zeros_like(x)).transmitter == "glutamate"


def test_loss_is_zero_at_the_target_and_prior_centre():
    tgt = pd.DataFrame([{"family": "IT", "feature": k, "median": 1.0, "q25": 0.0, "q75": 1.35}
                        for k in A.FIT_FEATURES])
    scales = A.target_scales(tgt, "IT")
    feat = {k: 1.0 for k in A.FIT_FEATURES}
    prior = np.zeros(len(A.FIT_PARTS))
    assert A.fit_loss(feat, scales, np.zeros(len(A.FIT_PARTS) + len(A.FIT_EXTRA)), prior) == 0.0
    feat["rest_mV"] = float("nan")
    assert A.fit_loss(feat, scales, np.zeros(len(A.FIT_PARTS) + len(A.FIT_EXTRA)), prior) == 100.0


def test_fit_families_runs_and_keeps_the_best_candidate():
    tgt = A.fit_targets(_toy_targets(), families=("IT",))
    allen = pd.DataFrame(100.0, index=["IT", "ET"], columns=list(A.FIT_PARTS))
    st = A.fit_families(tgt, allen, families=("IT",), generations=1, lam=2, mu=1, log=None)
    loss, x, feat, z = st["IT"]["best"]
    assert np.isfinite(loss) and len(x) == len(A.FIT_PARTS) + len(A.FIT_EXTRA)
    assert set(z) == set(A.FIT_FEATURES)
    assert st["IT"]["history"] == [loss]


def test_new_parts_kv1_and_bk_act_in_the_expected_direction():
    from dataclasses import replace
    base = replace(cm.NEURON_I, expr=dict(cm.NEURON_I.expr))
    kv1 = replace(base, expr=dict(base.expr, kv1=3.0))
    bk = replace(cm.NEURON_E, expr=dict(cm.NEURON_E.expr, bk=4.0))
    f0, f1, e0, e1 = cm.ephys_batch([(base, None), (kv1, None), (cm.NEURON_E, None), (bk, None)], step_ms=600.0)
    assert f1["rheobase_pA"] > f0["rheobase_pA"]          # D-type current holds the cell below threshold
    assert e1["ap_halfwidth_ms"] < e0["ap_halfwidth_ms"]  # BK speeds repolarization
