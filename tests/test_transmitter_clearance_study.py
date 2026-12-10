from dataclasses import replace

import numpy as np

from proto_consciousness.transmitter_clearance_study import CUTOVER, arena, medium, prepare, trial


def test_gate_counts_two_live_sources_and_uses_no_future_onsets():
    world = arena(3, "single_decoy")
    inlet = np.full_like(world.inlet, 0.49)
    tick = CUTOVER + 1
    receiver = 7
    left, right = np.flatnonzero(world.links[tick + 2, receiver])[:2]
    inlet[tick, left] = 0.05
    inlet[tick + 1, right] = 0.05
    filled = replace(world, inlet=inlet)
    entries = medium(filled, "single_decoy", uptake=False)
    assert entries["ports"][tick, receiver] == 0
    assert entries["ports"][tick + 1, receiver] == 1
    assert entries["ports"][tick + 2, receiver] == 2
    assert entries["ports"][tick + 5, receiver] == 0
    cues = prepare(filled, "single_decoy")
    assert cues["gate"][0][tick + 1, receiver] == 0
    assert cues["duplicates"][0][tick + 1, receiver] > 0
    np.testing.assert_array_equal(cues["gate"][1], cues["duplicates"][1])


def test_paid_uptake_reduces_background_and_conserves_fuel():
    world = arena(4, "electrical_noise")
    inputs = prepare(world, "electrical_noise")
    assert inputs["uptake_paid"] > 0
    assert inputs["background_uptake"] < inputs["background_passive"]
    for arm in ("passive", "uptake", "combined", "duplicates"):
        assert trial(world, inputs, arm, (0.12, 0.12)).error < 1e-8
