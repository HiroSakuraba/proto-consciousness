import numpy as np
import pytest

from proto_consciousness import bioenergetics as be
from proto_consciousness.bioenergetics import (
    PARAMS,
    Drugs,
    Genotype,
    MitoCell,
    Network,
    solve_network,
    stress_test,
)
from proto_consciousness.mitochondrial_validation_battery import (
    check_complementation,
    check_if1,
    check_permeability_transition,
    check_redox_signatures,
    check_spare_capacity_first,
    check_stress_test,
)

G, D = PARAMS.glucose_normal, PARAMS.basal_demand


def test_resting_cell_hits_calibration_targets():
    cell = MitoCell.make()
    rest = cell.energetics(G, D)
    assert rest.essential == pytest.approx(D)
    assert 135 <= rest.psi <= 150  # Gerencser 2012: -139 mV at rest
    assert 0.15 <= rest.leak_fraction <= 0.25  # Rolfe & Brown 1997: ~20%
    st = stress_test(cell)
    assert 1.6 <= st["maximal"] / st["basal"] <= 2.4
    isolated3 = solve_network(cell.net, 1e7, 1e9)
    isolated4 = solve_network(cell.net, 1e7, 0.0, drugs=Drugs(oligomycin=True))
    assert 36 <= isolated3.ocr.sum() <= 48  # 42.3 nmol O2/min/mg
    assert 5 <= isolated4.ocr.sum() <= 9  # 6.9


def test_supply_falls_as_phosphorylation_potential_rises():
    cell = MitoCell.make(pools=1)
    phis = []
    for demand in (0.0, 0.5 * D, D, 1.5 * D):
        phis.append(solve_network(cell.net, G, demand).phi)
    assert phis == sorted(phis, reverse=True)


def test_weak_fragments_sit_lower_and_reverse_when_broken():
    net = Network(np.array([0.5, 0.5]), np.array([0.2, 0.2]), np.array([0.0, 0.97]),
                  np.zeros(2), np.zeros(2), np.zeros(2, dtype=bool))
    loaded = solve_network(net, G, D)
    assert loaded.psi[1] < loaded.psi[0] - 10
    # At low demand ATP/ADP is high, so the broken fragment hydrolyses ATP to hold its potential.
    resting = solve_network(net, G, 0.3 * D)
    assert resting.atp[0] > 0 > resting.atp[1]
    assert resting.psi[1] < resting.psi[0]


def test_glucose_and_mass_ledgers_close_through_stress():
    cell = MitoCell.make(pools=3, h=0.78)
    for hour in range(96):
        glucose = G * (0.35 if 30 <= hour < 42 else 1.0)
        r = cell.step(glucose, 0.8 * D, 0.2 * D, drugs=Drugs(calcium=0.05 if hour > 60 else 0.0))
        assert abs(glucose - r.glucose_oxidized - r.glucose_glycolysed - r.glucose_biogenesis
                   - r.glucose_unused) < 1e-9
    cell.import_mitochondria(0.2)
    assert cell.mass_error() < 1e-12


def test_oxidation_never_exceeds_delivered_glucose():
    cell = MitoCell.make(mass=3.0)
    for glucose in (0.01, 0.5, 2.0, 8.0):
        r = cell.energetics(glucose, 3 * D, drugs=Drugs(uncoupler=50.0))
        assert r.glucose_oxidized + r.glucose_glycolysed <= glucose + 1e-12


def test_dead_cell_makes_nothing():
    cell = MitoCell.make()
    cell.dead = True
    r = cell.step(G, D)
    assert r.essential == 0 and r.glucose_unused == G


@pytest.mark.parametrize("check", [check_stress_test, check_spare_capacity_first, check_complementation,
                                   check_if1, check_permeability_transition, check_redox_signatures])
def test_fast_battery_checks_pass(check):
    result = check()
    assert result["passed"], result


def test_fission_is_needed_for_purifying_selection():
    shifts = {}
    for name, g in (("wild_type", be.WILD_TYPE), ("drp1_knockout", Genotype(fission=False))):
        cell = MitoCell.make(h=0.8, genotype=g)
        for _ in range(24 * 12):
            cell.step(G, 0.8 * D, 0.2 * D)
        shifts[name] = cell.net.mean("h") - 0.8
    assert shifts["wild_type"] < -0.03
    assert abs(shifts["drp1_knockout"]) < 1e-9


def test_quality_control_potential_does_not_double_count_glycolysis():
    # Codex review on PR #27: re-solving with only the mitochondrial share overstated psi.
    cell = MitoCell.make(d=0.85)
    r = cell.energetics(10.0, 50.0)
    assert r.atp_glycolysis > 5.0
    qc = cell._loaded_psi(10.0, r, Drugs())
    assert qc[0] == pytest.approx(r.psi, abs=0.05)


def test_glycolysis_shares_the_glucose_budget_inside_the_solve():
    # Codex review on PR #27: clipping glycolysis after the solve produced false deficits.
    r = MitoCell.make().energetics(0.5, 10.0)
    assert r.essential == pytest.approx(10.0)
    assert r.glucose_oxidized + r.glucose_glycolysed <= 0.5 + 1e-12
    assert r.solve.glyco_atp == pytest.approx(r.atp_glycolysis)
