from dataclasses import replace
import numpy as np

from proto_consciousness import bioelectric as be
from proto_consciousness import neural_layer as nl


def test_somatic_glial_k_ext_siphoning_and_ek_shift():
    edges = be.grid_edges(4, 2)
    t_open = be.BioelectricTissue(8, edges, p=be.BIO_SOMATIC)
    t_blk = be.BioelectricTissue(8, edges, p=be.BIO_SOMATIC)
    t_blk.junction[:] = 0.0

    k_load = np.array([2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0])
    atp = np.ones(8)
    t_open.step_k_ext(k_load, atp, dt_s=1.0)
    t_blk.step_k_ext(k_load, atp, dt_s=1.0)
    # Open glial gap junctions siphon K+ away from the hot column to neighbors
    assert t_open.k_ext[0] < t_blk.k_ext[0]
    assert t_open.k_ext[1] > t_blk.k_ext[1]


def test_non_autocrine_paracrine_avoids_self_inhibition():
    edges = be.grid_edges(4, 2)
    p_auto = replace(be.BIO_SOMATIC, g_lig=1.5, e_lig=-90.0, d_m=0.25, paracrine_autocrine=True)
    p_non = replace(be.BIO_SOMATIC, g_lig=1.5, e_lig=-90.0, d_m=0.25, paracrine_autocrine=False)
    t_auto = be.BioelectricTissue(8, edges, p=p_auto)
    t_non = be.BioelectricTissue(8, edges, p=p_non)
    extra = np.zeros(8)
    extra[0] = 65.0
    for t in (t_auto, t_non):
        t.junction[:] = 0.0
        t.x[0] = 0.0
        t.v[0] = -15.0  # active depolarized source cell
        t.relax(atp=1.0, extra=extra, steps=250)
    # Non-autocrine source cell avoids self-inhibition and laterally inhibits neighbors more strongly
    assert t_non.v[0] > t_auto.v[0] + 5.0
    assert t_non.v[1] < t_auto.v[1]


def test_coupled_neuro_glial_spiking_and_plastic_rescue():
    res = nl.run_neuro_glial_study(seed=30000)
    c = res["checks"]
    assert c["max_ledger_error"] < 1e-11
    assert c["healthy_clean_spikes_and_reset"]
    assert c["disinhibition_raises_firing_and_k_ext"]
    assert c["plastic_glia_rescues_neural_atp"]
    assert c["plastic_glia_lowers_k_ext"]


def test_wm_beta_gamma_gating_and_focal_glial_failure():
    res = nl.run_wm_beta_gamma_study(seeds=(30000, 30001, 30002))
    c = res["checks"]
    assert c["max_ledger_error"] < 1e-11
    assert c["beta_gates_gamma_bursts_pac_gt_1_3"]
    assert c["beta_gated_retains_2afc_wm"]
    assert c["beta_saves_spiking_and_k_ext_vs_unmodulated"]
    assert c["glial_failure_breaks_2afc_wm"]
    assert c["baseline_spiking_survives_glial_failure"]
    assert c["plastic_glia_rescues_2afc_wm"]


def test_distractor_resistance_miller_vs_hebbian_and_glia():
    res = nl.run_distractor_resistance_study(seeds=(30000, 30001, 30002))
    c = res["checks"]
    assert c["max_ledger_error"] < 1e-11
    assert c["miller_beta_suppresses_distractor_firing"]
    assert c["miller_beta_beats_unmodulated_2afc"]
    assert c["blocked_glia_degrades_post_distractor_2afc"]
    assert c["plastic_glia_rescues_post_distractor_2afc"]
