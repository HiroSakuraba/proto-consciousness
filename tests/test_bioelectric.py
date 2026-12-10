import numpy as np
import pytest

from proto_consciousness import bioelectric_study as bs
from proto_consciousness.bioelectric import (
    BIO,
    DEPOLARIZED_MV,
    BioelectricTissue,
    grid_edges,
    stable_states,
)


def test_single_cell_has_three_expression_regimes():
    low, mid, high = stable_states(0.20), stable_states(0.50), stable_states(0.80)
    assert len(low) == 1 and low[0] > DEPOLARIZED_MV  # only the depolarized state
    assert len(mid) == 2 and min(mid) < DEPOLARIZED_MV < max(mid)  # bistable
    assert len(high) == 1 and high[0] < -60.0  # only the polarized state


def test_pump_failure_depolarizes_and_recovery_repolarizes():
    t = BioelectricTissue(4, grid_edges(2, 2), v=np.full(4, -70.0), x=np.full(4, BIO.x_hi))
    t.relax(1.0, electrical_s=3600.0)
    assert np.all(t.v < -65.0)
    t.relax(0.0, electrical_s=3600.0)
    assert np.all(t.v > DEPOLARIZED_MV)
    t.relax(1.0, electrical_s=3600.0)
    assert np.all(t.v < -65.0)


def test_gap_junctions_carry_voltage_and_block_isolates():
    def neighbour_shift(junction):
        t = BioelectricTissue(2, grid_edges(2, 1), v=np.full(2, -70.0), x=np.full(2, BIO.x_hi))
        t.junction = np.array([junction])
        t.relax(1.0, steps=600)
        ref = t.v[1]
        t.relax(1.0, extra=np.array([60.0, 0.0]), steps=600)
        return t.v[1] - ref

    assert neighbour_shift(1.0) > 1.0
    assert abs(neighbour_shift(0.0)) < 1e-6


def test_strong_coupling_stays_stable():
    t = BioelectricTissue(16, grid_edges(4, 4), v=np.full(16, -70.0), x=np.full(16, BIO.x_hi))
    t.junction = t.junction * 8.0
    t.relax(1.0, extra=np.where(np.arange(16) == 5, 60.0, 0.0), steps=600)
    assert np.all(np.isfinite(t.v)) and np.all(np.abs(t.v) < 200.0)


@pytest.fixture(scope="module")
def body48():
    return bs.new_body(bs.PLANS["organism48"], 0)


def test_developed_body_is_one_headed_with_a_polarity_gradient(body48):
    assert bs.morphology(body48)["label"] == "one_head"
    w = body48.plan.width
    s = body48.tissue.s.reshape(-1, w).mean(axis=0)
    assert s[0] < 0.2 and s[-1] > 0.8
    assert np.all(np.diff(s) > 0)  # the signal rises away from the head


def test_octanol_makes_a_two_headed_form_that_persists_in_water(body48):
    plan = body48.plan
    water = bs.regenerate(bs.cut(body48, plan.cut))
    octanol = bs.regenerate(bs.cut(body48, plan.cut), octanol_hours=bs.OCTANOL_HOURS)
    assert bs.morphology(water)["label"] == "one_head"
    assert bs.morphology(octanol)["label"] == "two_heads"
    # Cut the regrown two-headed animal again in plain water: the new body plan holds.
    again = bs.regenerate(bs.cut(bs.regrow(octanol), plan.cut))
    assert bs.morphology(again)["label"] == "two_heads"


def test_fragments_from_front_and_back_find_their_own_polarity(body48):
    # The decision reads the direction of the signal, not its level, so a fragment from
    # the front (low signal) and one from the back (high signal) both make one head.
    w = body48.plan.width
    for keep in ((2, w // 2 + 2), (w // 2 - 1, w - 1)):
        assert bs.morphology(bs.regenerate(bs.cut(body48, keep)))["label"] == "one_head"


def test_cancer_patch_needs_disconnection_and_is_rescued_by_hyperpolarization():
    res = bs.cancer(bs.PLANS["organism48"], range(1))["summary"]
    assert res["control"]["patch_depolarized"] == 0.0
    assert res["oncogene_coupled"]["patch_depolarized"] == 0.0  # neighbours hold it
    assert res["oncogene_uncoupled"]["patch_depolarized"] == 1.0  # disconnected: escapes
    assert res["uncoupled_hyperpolarized"]["patch_depolarized"] == 0.0  # forced Kir rescues


def test_short_brownout_is_survived(body48):
    body = body48.copy()
    body.fuel[:] = bs.NORMAL_FUEL * 0.02
    body.step(6)
    assert body.atp().max() == 0.0
    assert np.all(body.tissue.depolarized[body.tissue.alive])  # the outage wipes the voltage pattern
    body.fuel[:] = bs.NORMAL_FUEL
    body.step(48)
    assert bs.morphology(body)["label"] == "one_head"  # expression held the memory


def test_regrowth_carries_patches_and_blocked_junctions_with_their_cells(body48):
    plan = body48.plan
    w = plan.width
    body = bs.cut(body48, plan.cut)
    t = body.tissue
    cols = body.cols
    patch = t.alive & (cols == plan.cut[1] - 2)  # one column near the back of the fragment
    t.g_leak_scale = np.where(patch, 4.0, 1.0)
    t.kir_scale = np.where(patch, 3.0, 1.0)
    t.x_clamp = np.where(patch, 0.7, np.nan)
    touching = patch[t.edges[:, 0]] | patch[t.edges[:, 1]]
    t.junction = np.where(touching, 0.0, 1.0)
    grown = bs.regrow(body, days=0).tissue
    moved = grown.g_leak_scale > 1.0
    assert moved.any() and not moved[: w].all()
    assert np.all(grown.kir_scale[moved] == 3.0) and np.all(grown.x_clamp[moved] == 0.7)
    assert np.all(np.isnan(grown.x_clamp[~moved]))
    # The patch is still cut off from its neighbours; the rest of the body is still coupled.
    touching = moved[grown.edges[:, 0]] | moved[grown.edges[:, 1]]
    assert np.all(grown.junction[touching] == 0.0)
    assert np.all(grown.junction[~touching] == 1.0)
