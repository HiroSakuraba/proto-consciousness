from collections import Counter
from dataclasses import replace

import pytest

from proto_consciousness.embodied_study import region
from proto_consciousness.front_study import SheetNetwork, SheetTissue, fronts, sheet_links
from proto_consciousness.wave_study import ARMS, PERIOD, neighborhood, phase_pattern, run_trial


def test_wave_propagates_over_local_links_and_controls_match_duty_cycles():
    body = SheetTissue(SheetNetwork(512, sheet_links(512)), 1, False, site=301, witness=209)
    area = neighborhood(body.baseline_contacts, body.site)
    assert all(region(node, 512) == 1 for node in area.nodes)
    forward = phase_pattern(area, "traveling", body.site, first_open=5, tick=0, seed=10)
    shuffled = phase_pattern(area, "shuffled", body.site, first_open=5, tick=0, seed=10)
    assert forward.phases != shuffled.phases
    assert forward.phases[body.site] == shuffled.phases[body.site]
    assert Counter(forward.phases.values()) == Counter(shuffled.phases.values())

    for arm in ARMS:
        schedule = phase_pattern(area, arm, body.site, first_open=5, tick=0, seed=10)
        all_samples = Counter()
        for tick in range(1, PERIOD + 1):
            old_phases = schedule.phases.copy()
            schedule.step()
            expected = phase_pattern(area, arm, body.site, first_open=5, tick=tick, seed=10)
            assert schedule.phases == expected.phases
            for node, parent in schedule.relay_from.items():
                assert parent in body.baseline_contacts[node]
                assert schedule.phases[node] == old_phases[parent]
            all_samples.update(node for node, phase in schedule.phases.items() if phase == 0)
        assert all_samples == Counter(dict.fromkeys(area.nodes, 1))


def test_false_warning_uses_matched_budgets_and_all_preparation_clears():
    case = fronts(512, seed=0, repeats=4)[0]
    assert not case.occurs
    baseline, trace = run_trial(512, case, "silent", 1)
    for arm in ARMS[:-1]:
        outcome, _ = run_trial(512, case, arm, 1, trace)
        assert outcome["opened"]
        assert outcome["model_samples"] == outcome["allocated_samples"] == baseline["model_samples"]
        assert outcome["prepaid_rhythm_energy"] == baseline["prepaid_rhythm_energy"]
        assert outcome["prepaid_relay_energy"] == baseline["prepaid_relay_energy"]
        assert outcome["active_warning_cells_at_end"] == 0
        assert outcome["ticks_to_clear_after_expected_onset"] > 0
        assert outcome["work_due"] == outcome["distressed_cells"] == 0
        assert outcome["energy_error"] < 1e-7


def test_preparation_cap_limits_paid_warning_actions_without_changing_clock_budget():
    case = fronts(512, seed=0, repeats=4)[0]
    for arm in ARMS[:-1]:
        capped, _ = run_trial(512, case, arm, 1, preparation_cap=10)
        uncapped, _ = run_trial(512, case, arm, 1)
        assert capped["prepared_cells"] == 10 < uncapped["prepared_cells"]
        assert capped["prepaid_rhythm_energy"] == uncapped["prepaid_rhythm_energy"]
        assert capped["model_samples"] == uncapped["model_samples"]
        assert capped["energy_error"] < 1e-7


@pytest.mark.parametrize("size", [512, 1024])
def test_faster_shortage_preserves_load_and_warning_receipt(size):
    sham = fronts(size, seed=0, repeats=4)[0]
    case = replace(sham, occurs=True)
    matched, _ = run_trial(size, case, "traveling", 1)
    faster, _ = run_trial(size, case, "traveling", 2)
    assert matched["work_due"] == pytest.approx(faster["work_due"])
    assert matched["affected_cells"] == faster["affected_cells"]
    assert matched["opened"] == faster["opened"]
    assert matched["prepaid_rhythm_energy"] == faster["prepaid_rhythm_energy"]
    assert max(matched["energy_error"], faster["energy_error"]) < 1e-7
