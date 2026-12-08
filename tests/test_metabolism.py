import pytest

from proto_consciousness.adaptive_relay import Network, seed_ring
from proto_consciousness.embodied_study import SIZE, region
from proto_consciousness.tissue import Metabolism, Physiology, Tissue
from proto_consciousness.tissue_study import experiment
from proto_consciousness.vesicles import DemandNotice, IntakeRule, Offer, VesicleTissue


def network(failed=None):
    links = {link for link in seed_ring(SIZE) if region(link[0]) == region(link[1])}
    return Network(SIZE, links, failed=failed)


def test_local_production_converts_and_exhausts_prepaid_fuel():
    rule = Metabolism(fuel_per_cell=0.5, rate=0.4, efficiency=0.75)
    body = Tissue(network(failed=3), 0, False, physiology=Physiology(metabolism=rule))
    assert body.source == pytest.approx(160.0 - 0.5 * SIZE)
    assert body.energy_error < 1e-9
    body.advance()
    assert body.site_energy_produced == pytest.approx(0.3)
    assert body.metabolic_fuel[0] == pytest.approx(0.1)
    assert body.metabolic_fuel[3] == 0
    body.advance()
    body.advance()
    assert body.site_energy_produced == pytest.approx(0.375)
    assert body.metabolic_fuel[0] == 0.0
    assert body.energy_error < 1e-9


def test_production_retains_fuel_when_reserve_is_full_and_turnover_is_paid():
    body = Tissue(network(), 0, False, physiology=Physiology(metabolism=Metabolism()))
    fuel = body.metabolic_fuel[0]
    body.node_reserves[0] = 6.0
    body._produce(0, body.physiology.metabolism)
    assert body.metabolic_fuel[0] == fuel

    intact = Tissue(network(), 0, False, physiology=Physiology(metabolism=Metabolism()))
    intact.advance()
    old_source = intact.source
    intact.replace_nodes((3,))
    assert intact.metabolic_fuel[3] == pytest.approx(1.2)
    assert old_source - intact.source == pytest.approx(intact.node_reserves[3] + intact.metabolic_fuel[3])
    assert intact.energy_error < 1e-9


def recipient(rate, *, forecast=True):
    body = VesicleTissue(network(), 1, False, site=16, witness=0,
                         physiology=Physiology(metabolism=Metabolism()),
                         intake=IntakeRule(forecast=forecast))
    body.node_reserves[16] = 4.55
    body.current_forecast[16] = 0.0
    body.production_rate[16] = rate
    return body


@pytest.mark.parametrize("signal, notice", [(None, None), (("watch", "shortfall"), DemandNotice(4.3, 4))])
def test_same_current_reserve_can_yield_opposite_uptake_decisions(signal, notice):
    slow, fast = recipient(0.04), recipient(0.28)
    offer = Offer(0, 16, signal, 0.5, notice)
    assert slow.node_reserves[16] == fast.node_reserves[16]
    assert slow.metabolic_fuel[16] == fast.metabolic_fuel[16]
    assert slow.accepts(offer)
    assert not fast.accepts(offer)
    assert fast.refused_sufficient_supply == 1
    assert recipient(0.28, forecast=False).accepts(offer)
    fast.metabolic_fuel[16] = 0.0
    assert fast.accepts(offer)


def test_warning_evaluates_forecast_after_demand_and_plain_information_has_value():
    body = recipient(0.28)
    body.node_reserves[16] = 5.10
    assert not body.accepts(Offer(0, 16, None, 0.5))
    assert body.accepts(Offer(0, 16, ("watch", "shortfall"), 0.5, DemandNotice(4.6, 1)))
    assert body.accepts(Offer(0, 16, ("external", "clear"), 0.0))
    assert not body.accepts(Offer(0, 16, ("watch", "shortfall"), 0.5, DemandNotice(4.6, 0)))
    assert body.refused_late_notice == 1


def test_metabolism_sweep_compares_identical_warning_streams_and_balances_energy():
    report = experiment(1, 4, 2, 4, metabolism=True)
    warning = report["warning"]
    legacy = warning["isolated_metabolic_legacy"]
    supply_aware = warning["isolated_metabolic_forecast"]
    assert legacy["true_episodes"] == supply_aware["true_episodes"]
    assert legacy["packets_sent"] == supply_aware["packets_sent"]
    assert legacy["packets_lost"] == supply_aware["packets_lost"]
    assert supply_aware["sufficient_supply_refusals"] > 0
    assert warning["isolated_metabolic_fast"]["site_production_before_load"] > warning["isolated_metabolic_slow"]["site_production_before_load"]
    assert max(arm["max_energy_error"] for arm in warning.values()) < 1e-9
