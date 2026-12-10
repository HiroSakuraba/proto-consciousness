from dataclasses import replace

import numpy as np

from proto_consciousness.cellular_mechanisms_study import (
    make_large_environment,
    simulate_ei_myelin,
)
from proto_consciousness.option5_two_tier_study import (
    ARMS,
    eval_two_tier_arm,
    make_partitioned_large_environment,
    run_two_tier_v2,
)
from proto_consciousness.transmitter_reserve_study import EVALUATE, Setting


def test_partitioned_environment_severs_full_central_seam_in_eval_only():
    std = make_large_environment(19, "noisy")
    part = make_partitioned_large_environment(19, "noisy")

    # Calibration phase contacts are identical to the standard 48-cell sheet.
    np.testing.assert_array_equal(std.contacts[0], part.contacts[0])

    # Evaluation phase severs all 4 horizontal links between columns 5 and 6.
    for y in range(4):
        a = y * 12 + 5
        b = a + 1
        assert part.contacts[1, a, b] == 0.0
        assert part.contacts[1, b, a] == 0.0


def test_two_tier_v2_conserves_fuel_across_all_arms_and_arenas():
    setting = Setting(0.14, 0.10)
    for env_fn in (make_large_environment, make_partitioned_large_environment):
        world = env_fn(23, "burst")
        trace = simulate_ei_myelin(world, mode="adaptive_1hop", seed=23)
        results = {arm: eval_two_tier_arm(world, arm, setting, trace) for arm in ARMS}
        assert all(r["ledger_error"] < 1e-9 for r in results.values())

        # Local ENS threshold is untouched by adrenal priming: hits/false alarms match ens_only.
        for arm in ("adrenal_always", "two_tier_full", "two_tier_yoked_adrenal"):
            assert results[arm]["timely_warnings"] == results["ens_only"]["timely_warnings"]
            assert results[arm]["false_alarms"] == results["ens_only"]["false_alarms"]

        # Yoked control preserves exact ignition count while shifting timing.
        assert results["two_tier_yoked_adrenal"]["ignitions"] == results["two_tier_full"]["ignitions"]
        assert results["two_tier_full"]["ignitions"] > 0.0
        assert results["two_tier_full"]["circ_mobilized"] > 0.0
        assert results["ens_only"]["circ_mobilized"] == 0.0


def test_two_tier_workspace_gating_is_causal():
    world = make_large_environment(29, "clean")
    trace = simulate_ei_myelin(world, mode="adaptive_1hop", seed=29)
    setting = Setting(0.14, 0.10)

    # Zeroing all evaluation-phase starts removes evaluation-phase ignitions and circulation
    # without breaking conservation or altering pre-evaluation state.
    altered_starts = world.starts.copy()
    altered_starts[EVALUATE:] = False
    altered_world = replace(world, starts=altered_starts)

    res_full = run_two_tier_v2(
        world, "two_tier_full", setting, trace, use_ens=True, use_adrenal=True, require_crossing=True
    )
    res_quiet = run_two_tier_v2(
        altered_world,
        "two_tier_full",
        setting,
        trace,
        use_ens=True,
        use_adrenal=True,
        require_crossing=True,
    )
    assert res_full["ledger_error"] < 1e-9
    assert res_quiet["ledger_error"] < 1e-9
    assert res_quiet["ignitions"] == 0.0
    assert res_full["ignitions"] > 0.0
