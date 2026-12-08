import pytest

from proto_consciousness.embodied_study import region
from proto_consciousness.front_study import (
    INFLOW_FRACTION, Front, SheetNetwork, SheetTissue, affected_sites, fronts, run_front, sheet_links,
)
from proto_consciousness.tissue import Metabolism, Physiology


def test_sheet_uses_face_neighbors_and_open_boundaries():
    size = 1024
    links = sheet_links(size)
    network = SheetNetwork(size, links)
    assert len(network.neighbors[0]) == 2
    assert 32 not in network.neighbors[31]
    assert network.distance(31, 32) == 32
    assert all(region(a, size) == region(b, size) for a, b in links)


def test_wider_sheet_exposes_extra_rows_to_same_wave():
    small, large = [
        affected_sites(size, Front(size // 2 + 32 + 15, size // 2 - 17, 9, 4, 6, 0, True))
        for size in (512, 1024)
    ]
    assert len(large) > len(small)
    assert min(large.values()) == 6
    assert max(large.values()) == 15
    assert all(region(node, 1024) == 1 for node in large)


def test_preparation_still_draws_through_the_damaged_inlet():
    size = 1024
    node = 600
    body = SheetTissue(SheetNetwork(size, sheet_links(size)), 1, False, site=node, witness=400,
                       physiology=Physiology(metabolism=Metabolism()))
    assert body.node_reserves[node] == body.node_reserves[node - 1] == 1.5
    assert body.gift_goal(node) == body.gift_goal(node - 1)
    body.prepared.add(node)
    body.stressed = set()
    normal = body.ambient_inflow(node, 1)
    body.stressed.add(node)
    assert body.ambient_inflow(node, 1) == pytest.approx(normal * INFLOW_FRACTION)
    body.advance()
    assert body.energy_error < 1e-7


@pytest.mark.parametrize("size", (512, 1024))
def test_front_has_matched_true_and_sham_trials_and_conserves_energy(size):
    cases = fronts(size, seed=0, repeats=4)
    assert sum(case.occurs for case in cases) == 54
    active = next(case for case in cases if case.occurs)
    sham = next(case for case in cases if not case.occurs)
    baseline = run_front(size, active, "local_production")
    parcel = run_front(size, active, "parcel_forecast")
    placebo = run_front(size, sham, "parcel_affordable")
    assert baseline["demand"] == parcel["demand"] > 0
    assert not baseline["sent"] and parcel["sent"]
    assert placebo["demand"] == placebo["distressed"] == 0
    assert max(row["energy_error"] for row in (baseline, parcel, placebo)) < 1e-7
