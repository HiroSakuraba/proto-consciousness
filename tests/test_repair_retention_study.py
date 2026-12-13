from copy import deepcopy

import pytest

from proto_consciousness.paired_repair_study import BRIDGE_UPKEEP, fit
from proto_consciousness.repair_retention_study import GRACE, hold_gap, repaired_body, run_study


def test_retirement_requires_restored_primary_and_cannot_refund_spent_energy():
    body, zone = repaired_body(700, fit(3), held=True)
    target = body.zones[zone]
    assert target.demand in body.network.neighbors[0]
    body.move_lesion(zone, "shortage")
    assert not body.retire_bridge(zone)
    body.restore_primary()
    reserve = body.reserves.copy()
    assert body.retire_bridge(zone)
    assert not body.retire_bridge(zone)
    assert target.demand not in body.network.neighbors[0]
    assert target.demand in body.network.neighbors[target.supply]
    assert body.reserves == reserve
    assert body.energy_error < 1e-9


def test_grace_expires_after_paid_idle_ticks():
    parent, zone = repaired_body(700, fit(3), held=True)
    before_expiry, at_expiry, retired = (deepcopy(parent) for _ in range(3))
    before = hold_gap(before_expiry, zone, GRACE - 1, "grace")
    after = hold_gap(at_expiry, zone, GRACE, "grace")
    dropped = hold_gap(retired, zone, GRACE, "retire")
    assert zone in before_expiry.bridges
    assert zone not in at_expiry.bridges
    assert before.upkeep == pytest.approx((GRACE - 1) * BRIDGE_UPKEEP)
    assert after.upkeep == pytest.approx(GRACE * BRIDGE_UPKEEP)
    assert dropped.upkeep == 0
    assert after.service == pytest.approx(dropped.service)


def test_retained_structure_only_helps_when_the_repair_can_be_reused():
    study = run_study(development=6, seeds=6, start=660)
    short = study["paired_effects"]["3"]
    assert short["retain_vs_retire"]["return"]["difference"] > 0
    assert short["retain_vs_retire"]["move"]["difference"] < 0
    assert short["retain_vs_retain_blind"]["return"]["difference"] > 0
    assert study["summary"]["3"]["return"]["retain"]["reused"] > 0
    assert study["summary"]["3"]["move"]["retain"]["reused"] == 0
    assert all(row["second"]["network_size"] <= 32 and row["second"]["energy_error"] < 1e-9
               for row in study["trials"])
