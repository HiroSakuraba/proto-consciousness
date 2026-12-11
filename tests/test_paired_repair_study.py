import pytest

from proto_consciousness.paired_repair_study import (
    CAUSES, CUT_TICKS, DEMAND, make_body, run_study,
)


def test_hidden_causes_share_visible_history_and_startup_blocks_early_commands():
    worlds = [make_body(604, held=True) for _ in CAUSES]
    for body, cause in zip(worlds, CAUSES, strict=True):
        body.advance_to(CUT_TICKS[0])
        body.move_lesion(0, cause, actuator_delay=1)
        body.step()
        assert not body.commit(0, "detour")
    shortage, brownout = worlds
    assert shortage.visible(0).last_service == brownout.visible(0).last_service
    assert shortage.visible(0).reserve == pytest.approx(brownout.visible(0).reserve, abs=1e-12)
    assert shortage.inlet(0) < brownout.inlet(0)
    shortage.step()
    assert shortage.commit(0, "detour")


def test_lesion_moves_in_a_live_body_after_a_bridge_is_physically_installed():
    body = make_body(604, held=True)
    original_size = body.network.size
    body.advance_to(CUT_TICKS[0])
    body.move_lesion(0, "shortage", actuator_delay=1)
    body.advance_to(body.commands_ready)
    assert body.commit(0, "bridge")
    body.advance_to(CUT_TICKS[1])
    assert 0 in body.bridges
    assert body.route_delivery["bridge"] > DEMAND
    previous_reserve = body.substrate
    body.move_lesion(1, "brownout")
    original, new = body.zones
    assert original.demand in body.network.neighbors[original.supply]
    assert new.demand not in body.network.neighbors[new.supply]
    assert original.demand in body.network.neighbors[0]
    assert body.substrate == previous_reserve
    body.advance_to(body.commands_ready)
    assert body.commit(1, "detour")
    body.advance_to(CUT_TICKS[1] + 20)
    assert body.route_delivery["detour"] > DEMAND
    assert body.network.size == original_size <= 32
    assert body.energy_error < 1e-9


def test_timing_and_masked_controls_separate_reading_content_from_reading_cost():
    study = run_study(development=12, seeds=12, start=560)
    immediate = study["timing"]["immediate"]
    held = study["timing"]["one_tick_actuator_startup"]
    assert all(regime["viability"]["passed"] and regime["pre_probe_alias"] and regime["passed"]
               for regime in (immediate, held))
    assert immediate["summary"]["active"]["timely_reads"] == 0
    assert immediate["comparisons"]["active_vs_fixed"]["difference"] == 0
    assert held["comparisons"]["active_vs_masked"]["difference"] > 0
    assert held["comparisons"]["active_vs_late"]["difference"] > 0
    assert held["summary"]["active"]["timely_reads"] == held["summary"]["late"]["late_reads"] > 0
    indexed = {(row["seed"], *(phase["cause"] for phase in row["phases"]), row["policy"]): row["phases"]
               for row in held["trials"]}
    for (*world, policy), phases in indexed.items():
        if policy != "active":
            continue
        for epoch, late in zip(phases, indexed[(*world, "late")], strict=True):
            assert epoch["decision_tick"] == late["decision_tick"]
            assert epoch["costed_read"] == late["costed_read"]
            if late["costed_read"]:
                assert late["late_tick"] > late["decision_tick"]
