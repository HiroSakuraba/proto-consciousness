from dataclasses import replace

import pytest

from proto_consciousness.second_lesion_endurance import describe_trial
from proto_consciousness.second_lesion_study import Body, DEADLINE, Layout, run_study, run_trial


def test_same_body_changes_route_after_the_second_lesion():
    short = run_trial(4, 16, "backup_open", "adaptive")
    long = run_trial(4, 16, "backup_cut", "adaptive")
    frozen = run_trial(4, 16, "backup_cut", "frozen")
    cut = long["second_tick"]
    assert short["ticks"][:cut] == long["ticks"][:cut] == frozen["ticks"][:cut]
    assert short["ticks"][cut] == long["ticks"][cut]
    assert long["first"]["dominant_route"] == "near"
    assert short["second"]["dominant_route"] == "backup"
    assert long["second"]["dominant_route"] == "bridge"
    assert long["second"]["recovery_tick"] <= DEADLINE < frozen["second"]["recovery_tick"]
    assert frozen["second"]["dominant_route"] == "far"
    for trial in (short, long, frozen):
        assert trial["energy_error"] < 1e-9
        assert trial["second"]["by_route"]["local"] > 0
        assert sum(trial["second"]["by_route"].values()) == pytest.approx(trial["second"]["service"])


def test_both_transport_repairs_recover_in_both_second_lesions():
    for world in ("backup_open", "backup_cut"):
        detour = run_trial(4, 16, world, "detour")["second"]
        bridge = run_trial(4, 16, world, "bridge")["second"]
        assert detour["recovery_confirmed_tick"] and bridge["recovery_confirmed_tick"]
        assert (detour["net"] > bridge["net"]) == (world == "backup_open")
        assert bridge["costs"]["build"] > 0


@pytest.mark.parametrize("draw, result", [(0.05, None), (0.15, True), (0.50, False)])
def test_probe_checks_a_remote_contact_and_charges_for_lost_or_false_replies(draw, result):
    body = Body(replace(Layout.make(4, 8), probe_draw=draw))
    body.cut("backup")
    body.advance(probe=True)
    body.advance()
    sent, reply = body.rows
    assert sent["probe_reading"] is None
    assert reply["probe_reading"] is result
    assert sent["costs"]["probe"] == reply["costs"]["probe"] > 0
    assert body.ledger_error() < 1e-9


def test_archive_gate_pairs_whole_seeds_and_masks_only_readout():
    study = run_study(4, 4, 40)
    assert study["oracle_gate"]["passed"]
    assert study["oracle_gate"]["independent_seeds"] == 4
    assert study["oracle_choices"] == {"backup_open": "detour", "backup_cut": "bridge"}
    assert study["max_energy_error"] < 1e-9
    assert study["probe_comparisons"]["probe_masked"]["independent_seeds"] == 4
    trials = [case for case in study["cases"] if case["seed"] == 40 and case["width"] == 8
              and case["world"] == "backup_cut" and case["policy"] in ("probe", "probe_masked")]
    active, masked = [[row for row in case["ticks"] if row["costs"]["probe"] > 0] for case in trials]
    assert len(active) == 2
    assert active == masked


def test_extending_the_window_preserves_the_prefix_and_optional_budget():
    initial = run_trial(900, 16, "backup_open", "adaptive")
    longer = run_trial(900, 16, "backup_open", "adaptive", window=160, trace_stocks=True)
    assert longer["ticks"][:len(initial["ticks"])] == initial["ticks"]
    report = describe_trial(longer)
    assert report["depleted"]["optional"] == 40
    assert report["windows"]["40"]["net"] == initial["second"]["net"]
    assert report["bridge_commissioned_after_depot_empty"]
    assert report["windows"]["160"]["net"] < report["windows"]["80"]["net"]
    assert report["energy_error"] < 1e-9


def test_bridge_fallback_consumes_existing_fuel_after_maintenance_runs_out():
    fixed = run_trial(900, 16, "backup_cut", "bridge", window=160, trace_stocks=True)
    fallback = run_trial(900, 16, "backup_cut", "bridge_then_detour", window=160, trace_stocks=True)
    stopped = describe_trial(fixed)
    resumed = describe_trial(fallback)
    assert stopped["bridge_retired"] == resumed["bridge_retired"] == [58]
    tick_after_retirement = fixed["second_tick"] + stopped["bridge_retired"][0]
    assert fixed["ticks"][:tick_after_retirement] == fallback["ticks"][:tick_after_retirement]
    assert stopped["stock_at_retirement"]["supply"] > 0
    assert stopped["sustained_detour_after_retirement"] is None
    assert resumed["sustained_detour_after_retirement"] == 89
    assert resumed["windows"]["160"]["by_route"]["far"] > 0
    assert resumed["final_stock"]["supply"] == 0
    assert resumed["energy_error"] < 1e-9
