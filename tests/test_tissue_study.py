import pytest

from proto_consciousness.adaptive_relay import Network, edge, route_incident, seed_ring
from proto_consciousness.embodied_study import SIZE, World
from proto_consciousness.tissue import DONOR_FLOOR, NODE_ALARM, Physiology, Tissue
from proto_consciousness.tissue_study import WarningCase, experiment, warning_episode
from proto_consciousness.two_organisms import Observation


def test_local_gift_reserves_stock_then_arrives_one_tick_later():
    body = Tissue(Network(SIZE, seed_ring(SIZE)), 0, False)
    assert body.pay_at(0, 3.65)
    body.advance(conserving=True)
    incoming = [gift for gift in body.pending if gift.recipient == 0]
    assert incoming
    assert body.shared_energy == 0
    assert all(body.node_reserves[gift.donor] >= DONOR_FLOOR - 1e-10 for gift in incoming)
    before = body.node_reserves[0]
    body.advance(conserving=True)
    assert body.node_reserves[0] >= before + sum(gift.energy for gift in incoming)
    assert body.energy_error < 1e-10


def test_sleeping_wire_costs_a_paid_tick_and_saves_idle_upkeep():
    shortcut = edge(0, 16)
    links = seed_ring(SIZE) | {shortcut}
    full = Tissue(Network(SIZE, links), 0, False, physiology=Physiology(sleep=False))
    sleeper = Tissue(Network(SIZE, links), 0, False)
    for body in (full, sleeper):
        body.advance()
    assert sleeper.upkeep_energy < full.upkeep_energy
    assert sleeper.send(0, 16, "watch", "shortfall", 7, training=False)
    assert sleeper.tick == 3
    assert sleeper.wake_count == 1
    assert sleeper.wake_energy > 0
    assert sleeper.authorize_hop(16, 0, 24)
    assert sleeper.wake_count == 1
    assert sleeper.energy_error < 1e-10
    for _ in range(5):
        sleeper.advance()
    assert shortcut not in sleeper.awake_until


def test_brownout_affordability_causes_paid_route_to_change():
    links = seed_ring(SIZE) | {edge(0, 3)}
    delivery = route_incident(
        Network(SIZE, links),
        4,
        (Observation(0, 0, "watch", "shortfall"),),
        deadline=8, hop_budget=12, cost_budget=180, acknowledge=False,
        authorize_hop=lambda source, target, cost: (source, target) != (0, 3),
        retry_power_after=2,
    )
    assert delivery.paths == [(0, 1, 2, 3, 4)]
    assert delivery.traffic.power_waits == 2
    assert delivery.traffic.power_reroutes > 0
    assert delivery.traffic.cost == 36


def test_sensor_steering_expends_energy_and_opens_a_temporary_view():
    body = Tissue(Network(SIZE, seed_ring(SIZE)), 0, False)
    assert not body.view_is_open(16)
    assert body.open_view(16)
    assert body.tick == 1
    assert body.active_energy > 0
    assert body.view_is_open(16)
    world = World(True, False, False)
    assert world.read(0, 0.97) != world.read(0, 0.97, steered=True)
    for _ in range(3):
        body.advance()
    assert not body.view_is_open(16)
    assert body.energy_error < 1e-10


def test_tissue_can_fund_a_diagnosed_repair_from_local_transfers():
    body = Tissue(Network(SIZE, seed_ring(SIZE)), 0, False)
    assert body.pay_at(0, 2.4)
    assert body.fund_repair(0, 2.4, 15)
    assert 0 < body.tick < 15
    assert body.node_reserves[0] >= NODE_ALARM
    assert body.energy_error < 1e-10


def test_warning_controls_separate_routing_from_allostatic_preparation():
    case = WarningCase(9, 17, 8, 8, True, (1, 4, 6, 11, 21, 24, 27, 30))
    links = seed_ring(SIZE) | {edge(case.source, case.site)}

    def episode(cue=True, clamp=False, prepare=True, turnover=False):
        return warning_episode(
            case, Network(SIZE, links), send_cue=cue, clamp_boundary=clamp,
            turnover=turnover, allow_preparation=prepare,
        )

    intact, clamped, silent, cue_only, replaced = (
        episode(), episode(clamp=True), episode(cue=False),
        episode(prepare=False), episode(turnover=True),
    )
    assert intact.cue_received and intact.prepared_in_time and intact.avoided_shortage
    assert intact.crossing == ((9, 17),)
    assert cue_only.cue_received and not cue_only.prepared_in_time
    assert not cue_only.avoided_shortage
    assert not clamped.cue_received and not silent.cue_received
    assert clamped.prepared_site_reserve == pytest.approx(silent.prepared_site_reserve, abs=1e-12)
    assert replaced.cue_received
    assert max(result.energy_error for result in (intact, clamped, silent, cue_only, replaced)) < 1e-10


def test_small_sweep_runs_all_ablations_on_matched_inputs():
    results = experiment(seeds=1, pairs=4, epochs=2, per_cell=4)
    diagnoses = results["diagnostics"]["shifted_region"]
    assert diagnoses["local_full"]["episodes"] == diagnoses["pooled_original"]["episodes"] == 8
    assert diagnoses["local_no_sharing"]["shared_energy"] == 0
    assert diagnoses["local_always_awake"]["wake_count"] == 0
    assert diagnoses["local_fixed_view"]["steered_observation"] == 0
    assert diagnoses["local_clamp_trend"]["first_action_changes"] == 0
    assert results["boundary_mediation"]["clamped_preparation_changes"] == 0
    assert results["boundary_mediation"]["clamped_reserve_difference_max"] == pytest.approx(0)
