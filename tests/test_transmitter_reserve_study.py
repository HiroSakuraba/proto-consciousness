from dataclasses import replace

import numpy as np

from proto_consciousness.transmitter_reserve_study import (
    ARMS, EVALUATE, Setting, calculate_cues, local_forecasts, make_environment, run_trial,
)


def test_signal_timing_control_preserves_exposure_and_release_cost():
    world = make_environment(17, "noisy")
    cues = calculate_cues(world)
    np.testing.assert_array_equal(cues.chemical[:EVALUATE], cues.shuffled[:EVALUATE])
    np.testing.assert_array_equal(np.sort(cues.chemical[EVALUATE:], axis=0),
                                  np.sort(cues.shuffled[EVALUATE:], axis=0))
    assert not np.array_equal(cues.chemical[EVALUATE:], cues.shuffled[EVALUATE:])
    settings = Setting(0.32, 0.4)
    trials = {arm: run_trial(world, cues, arm, settings) for arm in ARMS}
    assert trials["fixed"]["release_cost"] == trials["shuffled"]["release_cost"]
    assert trials["learned"]["release_cost"] == trials["reset"]["release_cost"]
    assert all(trial["ledger_error"] < 1e-8 for trial in trials.values())


def test_local_learning_uses_only_observed_outcomes_and_oracle_warning_is_early():
    world = make_environment(41, "clean")
    cues = calculate_cues(world)
    cutoff = 80
    altered = world.starts.copy()
    altered[cutoff:] = ~altered[cutoff:]
    original, _ = local_forecasts(world, cues.chemical)
    changed, _ = local_forecasts(replace(world, starts=altered), cues.chemical)
    np.testing.assert_array_equal(original[:cutoff], changed[:cutoff])
    oracle = run_trial(world, cues, "oracle", Setting(0.32, 0.5))
    assert oracle["timely_warnings"] == oracle["warning_opportunities"] > 0
    assert oracle["false_alarms"] == 0
