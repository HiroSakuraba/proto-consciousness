import numpy as np

from proto_consciousness import bioelectric_study as bs
from proto_consciousness import percolation_study as ps

TINY = bs.Plan("tiny", 6, 3, 1, (1, 5))


def test_placement_spares_the_head_cap_and_hits_the_requested_fraction():
    plan = ps.PLANS["sheet512"]
    for placement in ("random", "clustered"):
        mute = ps.place_mute(plan, 0.6, 1, placement)
        cols = np.arange(len(mute)) % plan.width
        assert not mute[cols < plan.head_cols].any()
        eligible = (cols >= plan.head_cols).sum()
        assert abs(mute.sum() - round(0.4 * eligible)) <= 1


def test_spanning_detects_a_connected_path_from_head_to_tail():
    healthy = np.ones(18, dtype=bool)
    assert ps.healthy_clusters(TINY, healthy) == (True, 1.0)
    healthy[[3, 9, 15]] = False  # a full column of mute cells cuts the sheet
    spans, largest = ps.healthy_clusters(TINY, healthy)
    assert not spans and abs(largest - 0.6) < 1e-9


def test_insulators_block_junctions_and_shunts_drain_the_signal():
    body = bs.new_body(TINY, 0)
    mute = np.zeros(18, dtype=bool)
    mute[8] = True
    t = body.tissue.copy()
    ps.apply_mute(t, mute, "insulator")
    touching = (t.edges[:, 0] == 8) | (t.edges[:, 1] == 8)
    assert np.all(t.junction[touching] == 0) and np.all(t.junction[~touching] == 1)
    assert t.source_scale[8] == 0 and t.x_clamp[8] == t.p.x_hi
    t = body.tissue.copy()
    ps.apply_mute(t, mute, "shunt")
    assert np.all(t.junction == 1) and t.sink_rate[8] > 0 and t.g_leak_scale[8] == ps.SHUNT_LEAK


def test_full_sheet_reads_its_gradient_and_a_cut_sheet_does_not():
    whole = ps.run_trial(ps.Trial("sheet512", 1.0, "random", "insulator", 30_000))
    assert whole["spans"] and whole["fidelity"] > 0.95 and whole["regeneration"] == "one_head"
    broken = ps.run_trial(ps.Trial("sheet512", 0.45, "random", "insulator", 30_000))
    assert not broken["spans"] and broken["fidelity"] < 0.8 and broken["regeneration"] != "one_head"


def test_threshold_fit_recovers_a_known_midpoint():
    rng = np.random.default_rng(0)
    phis = np.repeat(np.linspace(0.4, 1.0, 13), 20)
    ok = rng.random(len(phis)) < 1 / (1 + np.exp(-(phis - 0.7) / 0.03))
    fit = ps.fit_threshold(phis, ok, boot=50)
    assert abs(fit["midpoint"] - 0.7) < 0.03


def test_spearman_gives_tied_values_their_average_rank():
    assert np.allclose(ps.rank_average(np.array([3.0, 1.0, 3.0, 2.0, 1.0])), [3.5, 0.5, 3.5, 2.0, 0.5])
    cols = np.repeat(np.arange(8), 4).astype(float)  # columns repeat, as on a sheet
    assert abs(ps._spearman(cols, cols * 2.0 + 1.0) - 1.0) < 1e-12  # a perfect gradient scores exactly 1
