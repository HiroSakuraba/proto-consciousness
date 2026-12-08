"""Tests for diffusive valence, fixed-weight GRN memory, emergent waves, inner screen, and light cone."""

from __future__ import annotations

from dataclasses import replace
from math import pi

import pytest

from proto_consciousness.contract import H_PLAN
from proto_consciousness.emergent_waves import MIN_FORWARD_PHASE, FastBurst, WaveTissue, run_emergent_wave_study
from proto_consciousness.front_study import SheetNetwork, sheet_links
from proto_consciousness.grn_memory import run_grn_memory_assay, training_events
from proto_consciousness.inner_screen import FlexibleAccessSuite, InnerScreenWorkspace, PatchProposal
from proto_consciousness.light_cone import ARMS, CognitiveLightCone, _evaluate_bin
from proto_consciousness.vesicles import VesicleChannel
from proto_consciousness.valence_field import ValenceTissue, run_stress_sharing_comparison


def test_valence_stress_sharing_conserves_energy_and_recruits_tissue() -> None:
    report = run_stress_sharing_comparison(size=512, seeds=2)
    arms = report["arms"]
    for stats in arms.values():
        assert stats["max_energy_error"] < 1e-6
    assert (
        arms["shared_valence"]["fraction_exposed_distressed"]
        <= arms["selfish_cells"]["fraction_exposed_distressed"]
    )


def test_grn_fixed_weight_attractor_memory_and_extinction() -> None:
    report = run_grn_memory_assay(size=512, seeds=2, washout_ticks=36)
    for gap, result in report["by_gap_windows"].items():
        events = training_events(int(gap))
        assert sum(cue for cue, _, _ in events) == 8
        assert sum(paired for _, paired, _ in events) == sum(unpaired for _, _, unpaired in events) == 8
        assert all(not (cue and unpaired) for cue, _, unpaired in events)
        assert result["hardware_weights_identical"]
        assert result["max_yoked_reserve_gap"] == 0.0
        assert result["max_energy_error"] < 1e-5
        rates = result["probe_preparation_rates"]
        assert rates["unpaired"] == rates["no_probe"] == rates["latch_cleared"] == rates["extinguished"] == 0.0
    assert report["by_gap_windows"]["0"]["probe_preparation_rates"]["paired"] == 1.0
    assert report["by_gap_windows"]["2"]["probe_preparation_rates"]["paired"] == 0.0


def test_wave_study_uses_paid_warnings_and_preserves_the_ledger() -> None:
    report = run_emergent_wave_study(size=512, seeds=4)
    for stats in report["arms"].values():
        assert stats["max_energy_error"] < 1e-6
        assert 0.0 < stats["warning_opened_rate"] <= stats["warning_sent_rate"]
        assert stats["mean_warning_energy"] > 0.0


def test_burst_cannot_echo_to_its_origin() -> None:
    body = WaveTissue(SheetNetwork(512, sheet_links(512)), 1, False, site=364, witness=236)
    source, neighbor = body.site, body.baseline_contacts[body.site][0]
    body.theta[:] = pi
    body.theta[[source, neighbor]] = 0.0
    body.inject_burst(source, FastBurst("diagnostic", source, 0.0, due=30, ttl=8))
    for _ in range(8):
        body._propagate_bursts()
    assert body.wave_gated_propagations == 1
    assert not body.bursts
    assert not body._burst_receivers
    assert body.energy_error < 1e-6


def test_inner_screen_workspace_and_flexible_access() -> None:
    res = FlexibleAccessSuite().run("all")
    assert res["energy_error"] < 1e-6
    assert res["world_shock"]["ignited"] is True
    assert res["world_shock"]["attribution"] == "world_shock"
    assert res["world_shock"]["consumers"]["covert_precision_modulated"] is True
    assert res["world_shock"]["consumers"]["metabolic_preparation"] is True
    assert res["world_shock"]["consumers"]["relay_woken"] is True

    assert res["internal_brownout"]["ignited"] is True
    assert res["internal_brownout"]["attribution"] == "internal_brownout"
    assert res["internal_brownout"]["consumers"]["metabolic_preparation"] is False
    assert res["internal_brownout"]["consumers"]["relay_woken"] is True

    assert res["ambiguous_shortfall"]["attribution"] == "ambiguous_abstain"
    assert res["closed_wave_gate_suppressed"] is True


def test_only_a_sleeping_shortcut_can_be_woken() -> None:
    links = sheet_links(512)
    shortcut = (364, 366)
    workspace = InnerScreenWorkspace()
    # Brownout dispatch provides only the relay and precision consumers.
    proposal = PatchProposal(1, 364, "brownout", 0.8, 0.85, 0.9, True)
    result = workspace.contest([proposal])[0]
    scaffold = WaveTissue(SheetNetwork(512, links), 1, False, site=364, witness=236)
    assert not workspace.apply_covert_action(scaffold, result)["relay_woken"]
    assert scaffold.wake_count == 0
    assert not scaffold.awake_until
    body = WaveTissue(SheetNetwork(512, links | {shortcut}), 1, False, site=364, witness=236)
    assert not body._awake(shortcut)
    assert workspace.apply_covert_action(body, result)["relay_woken"]
    assert body._awake(shortcut)
    assert body.ready_at[shortcut] == body.tick + 1
    assert body.wake_energy > 0
    assert not workspace.apply_covert_action(body, result)["relay_woken"]
    assert body.wake_count == 1


def test_light_cone_depends_on_vesicle_delivery(monkeypatch) -> None:
    reached = _evaluate_bin(512, 2, 10, ARMS["full_inner_screen"], 0)
    assert reached["warning_arrival_tick"] is not None
    assert reached["ignited"]
    def drop(self, body, from_node, to_node, *args, **kwargs):
        assert body.patch_of(from_node) != body.patch_of(to_node)
        return None

    monkeypatch.setattr(VesicleChannel, "release", drop)
    blocked = _evaluate_bin(512, 2, 10, ARMS["full_inner_screen"], 0)
    assert not blocked["warning_sent"]
    assert blocked["warning_arrival_tick"] is None
    assert not blocked["ignited"]
    assert blocked["warning_energy"] == 0.0
    monkeypatch.undo()
    report = CognitiveLightCone(seeds=1).score(512, 2, 10)
    assert report["mean_warning_energy"] > 0.0
    assert report["max_energy_error"] < 1e-6


def test_restoring_gift_targets_preserves_reserves_at_long_horizon() -> None:
    fixed = ARMS["stress_sharing"]
    legacy = replace(fixed, forecast_preparation=False, guard_gift_transfers=False)
    targets_corrected = replace(legacy, raise_gift_targets=False)
    old, targets, both = [_evaluate_bin(512, 2, 14, arm, 0) for arm in (legacy, targets_corrected, fixed)]
    assert old["warning_arrival_tick"] is None
    assert targets["viability"] > old["viability"]
    assert both["viability"] > old["viability"]
    for horizon in (6, 10):
        old = _evaluate_bin(512, 2, horizon, legacy, 0)
        both = _evaluate_bin(512, 2, horizon, fixed, 0)
        assert both["viability"] >= old["viability"]


@pytest.mark.parametrize(("reserve", "prepares"), [(1.4, True), (5.9, False)])
def test_valence_forecast_responds_to_projected_shortfall(monkeypatch, reserve, prepares) -> None:
    site = 364
    body = ValenceTissue(SheetNetwork(512, sheet_links(512)), 1, False, site=site, witness=236)
    monkeypatch.setattr(body, "_update_valence_and_g", lambda: None)
    body.source -= reserve - body.node_reserves[site]
    body.node_reserves[site] = reserve
    body.current_forecast[site] = 0.0
    body.g[site, H_PLAN] = 3.0
    body.d_eff[site] = 0.4
    body.advance()
    assert (site in body.prepared) is prepares
    assert body.valence_preparations == int(prepares)
    assert body.energy_error < 1e-6


@pytest.mark.parametrize(("source_phase", "neighbor_phase", "hops"), [
    (0.04, 0.0, 0),
    (0.0, 0.2, 0),
    (0.2, 0.0, 1),
    (0.1, 2 * pi - 0.1, 1),
])
def test_wave_hop_requires_forward_phase_drop(source_phase, neighbor_phase, hops) -> None:
    body = WaveTissue(SheetNetwork(512, sheet_links(512)), 1, False, site=364, witness=236,
                      min_forward_phase=MIN_FORWARD_PHASE)
    neighbor = body.baseline_contacts[body.site][0]
    body.theta[:] = pi
    body.theta[body.site] = source_phase
    body.theta[neighbor] = neighbor_phase
    body.inject_burst(body.site, FastBurst("diagnostic", body.site, 0.0, due=30, ttl=3))
    body._propagate_bursts()
    assert body.wave_gated_propagations == hops


def test_slow_grn_state_supports_spaced_reinforcement_and_extinction() -> None:
    result = run_grn_memory_assay(size=512, seeds=1, reinforcement_trace=True)
    for gap in ("1", "2"):
        rates = result["by_gap_windows"][gap]["probe_preparation_rates"]
        assert rates["paired"] == 1.0
        assert rates["unpaired"] == rates["no_probe"] == rates["latch_cleared"] == rates["extinguished"] == 0.0
        assert rates["single_pair"] == 0.0
