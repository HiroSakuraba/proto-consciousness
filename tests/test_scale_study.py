import pytest

from proto_consciousness.adaptive_relay import Network, distance, seed_ring
from proto_consciousness.embodied_study import region
from proto_consciousness.scale_study import diagnosis_cases, experiment
from proto_consciousness.tissue import Metabolism, Physiology, Tissue
from proto_consciousness.tissue_study import WarningCase, WarningPackets, warning_episode
from proto_consciousness.vesicles import VesicleRule


SIZE = 512


def detached():
    return {link for link in seed_ring(SIZE) if region(link[0], SIZE) == region(link[1], SIZE)}


def test_512_tissue_keeps_per_cell_resources_and_correct_region_boundary():
    body = Tissue(Network(SIZE, detached()), 1, False, site=300, witness=211,
                  physiology=Physiology(metabolism=Metabolism()))
    assert body.patch_of(255) == 0 and body.patch_of(256) == 1
    assert len(body.node_reserves) == SIZE
    assert body.reserves == pytest.approx([384.0, 384.0])
    assert body.source + sum(body.metabolic_fuel) == pytest.approx(2560)
    body.advance()
    assert body.site_energy_produced == pytest.approx(0.16)
    assert body.energy_error < 1e-7


def test_wide_warning_separates_packaging_budget_from_packet_lifetime():
    case = WarningCase(224, 288, 48, 64, True, (), seed=1)
    kwargs = dict(send_cue=True, clamp_boundary=False, turnover=False, site_production_rate=0.20,
                  trace_transport=True)

    def run(packets):
        return warning_episode(case, Network(SIZE, detached()), **kwargs, packets=packets)

    short_life = run(WarningPackets(starting_sender_reserve=3.2))
    unpowered = run(WarningPackets(rule=VesicleRule(ttl=64)))
    powered = run(WarningPackets(rule=VesicleRule(ttl=64), starting_sender_reserve=3.2))
    assert short_life.packet_metrics["packets_expired_before_load"] == 1
    assert unpowered.packet_metrics["packets_sent"] == 0
    assert powered.packet_metrics["packets_sent"] == 1
    assert powered.packet_metrics["packets_expired_before_load"] == 0
    assert max(r.energy_error for r in (short_life, unpowered, powered)) < 1e-7


def test_diagnostic_distance_and_fault_varied_independently():
    cases = diagnosis_cases(0, 9, SIZE, 1, (32, 64, 128))
    for span in (32, 64, 128):
        matches = [case for case in cases if distance(SIZE, case.site, case.witness) == span]
        assert {case.cause for case in matches} == {0, 1, 2}
        assert len(matches) == 6
        assert all(case.site >= 256 > case.witness for case in matches)


def test_scale_runner_reports_paired_controls_and_uses_actual_arena_size():
    report = experiment((32, 512), seeds=1, epochs=1, pairs=3, per_cell=4, jobs=2)
    small, large = (report["studies"][size] for size in ("32", "512"))
    assert "wide" not in small["diagnosis"]
    assert large["diagnosis"]["wide"]["local_only"]["episodes"] == 6
    assert large["warning_grid"]["128"]["48"]["isolated_funded_long_lived"]["true_episodes"] == 3
    assert len(large["example_topology"]["edges"]) >= SIZE
