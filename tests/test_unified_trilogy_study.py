import numpy as np

from proto_consciousness.cellular_mechanisms_study import (
    make_large_environment,
    simulate_ei_myelin,
)
from proto_consciousness.transmitter_reserve_study import EVALUATE, Setting
from proto_consciousness.unified_trilogy_study import (
    ANESTHESIA_STRENGTH,
    make_lesioned_environment,
    make_mixed_brownout_environment,
    run_levin_plastic_trial,
    run_ramstead_attribution_trial,
    run_wave_two_tier_trial,
)


def test_miller_wave_conserves_fuel_and_anesthesia_dissociates_global_from_local():
    world = make_large_environment(19, "burst")
    trace = simulate_ei_myelin(world, mode="adaptive_1hop", seed=19)
    setting = Setting(0.14, 0.05)

    ens = run_wave_two_tier_trial(world, setting, trace, seed=19, use_adrenal=False, use_wave=False)
    wake = run_wave_two_tier_trial(world, setting, trace, seed=19, use_adrenal=True, use_wave=True)
    scr = run_wave_two_tier_trial(
        world, setting, trace, seed=19, use_adrenal=True, use_wave=True, scramble_wave=True
    )
    anes = run_wave_two_tier_trial(
        world,
        setting,
        trace,
        seed=19,
        use_adrenal=True,
        use_wave=True,
        anesthesia_strength=ANESTHESIA_STRENGTH,
    )

    assert all(r["ledger_error"] < 1e-9 for r in (ens, wake, scr, anes))
    # Miller & Brown dissociation: anesthesia locks phase (high R, low gradient) and collapses
    # global workspace ignitions, while leaving local ENS hits/false alarms completely intact.
    assert anes["order_param"] > 0.95
    assert anes["phase_gradient"] < 0.08
    assert anes["ignitions"] == 0.0
    assert wake["ignitions"] > 0.0
    assert anes["timely_warnings"] == ens["timely_warnings"]
    assert anes["false_alarms"] == ens["false_alarms"]


def test_ramstead_attribution_separates_brownouts_and_conserves_fuel():
    world, brownout = make_mixed_brownout_environment(23, "noisy")
    trace = simulate_ei_myelin(world, mode="adaptive_1hop", seed=23)
    setting = Setting(0.14, 0.05)

    assert brownout[EVALUATE:].any()
    ens = run_ramstead_attribution_trial(world, brownout, setting, trace, use_workspace=False, seed=23)
    full = run_ramstead_attribution_trial(
        world, brownout, setting, trace, use_workspace=True, use_attribution=True, use_covert=True, seed=23
    )
    blind = run_ramstead_attribution_trial(
        world, brownout, setting, trace, use_workspace=True, use_attribution=False, use_covert=False, seed=23
    )
    no_cov = run_ramstead_attribution_trial(
        world, brownout, setting, trace, use_workspace=True, use_attribution=True, use_covert=False, seed=23
    )
    yoked = run_ramstead_attribution_trial(
        world,
        brownout,
        setting,
        trace,
        use_workspace=True,
        use_attribution=True,
        use_covert=True,
        yoke_attribution=True,
        seed=23,
    )

    assert all(r["ledger_error"] < 1e-9 for r in (ens, full, blind, no_cov, yoked))
    assert full["brownout_attributions"] > 0.0
    assert blind["brownout_attributions"] == 0.0
    assert blind["world_ignitions"] >= full["world_ignitions"]


def test_levin_plastic_compartments_conserve_fuel_and_mobilize_around_lesion():
    std = make_large_environment(31, "clean")
    lesioned = make_lesioned_environment(31, "clean")
    # Pre-evaluation inlet matches unlesioned sheet; evaluation inlet is knocked down in focal tiles.
    np.testing.assert_array_equal(std.inlet[:EVALUATE], lesioned.inlet[:EVALUATE])
    assert lesioned.inlet[EVALUATE:].sum() < std.inlet[EVALUATE:].sum()

    trace = simulate_ei_myelin(lesioned, mode="adaptive_1hop", seed=31)
    setting = Setting(0.14, 0.05)
    arms = [
        run_levin_plastic_trial(lesioned, setting, trace, use_adrenal=False, gap_mode="none", seed=31),
        run_levin_plastic_trial(lesioned, setting, trace, use_adrenal=True, gap_mode="none", seed=31),
        run_levin_plastic_trial(lesioned, setting, trace, use_adrenal=True, gap_mode="uniform", seed=31),
        run_levin_plastic_trial(lesioned, setting, trace, use_adrenal=True, gap_mode="plastic", seed=31),
        run_levin_plastic_trial(lesioned, setting, trace, use_adrenal=True, gap_mode="yoked", seed=31),
    ]
    assert all(r["ledger_error"] < 1e-9 for r in arms)
    assert arms[3]["gap_flow"] > 0.0
    assert 0.0 < arms[3]["mean_gap_g"] < arms[2]["mean_gap_g"]


def test_bioelectric_junctions_conserve_fuel_and_seal_off_a_dead_lesion():
    setting = Setting(0.14, 0.05)

    def run(knockout, mode):
        world = make_lesioned_environment(31, "clean", knockout=knockout)
        trace = simulate_ei_myelin(world, mode="adaptive_1hop", seed=31)
        return run_levin_plastic_trial(world, setting, trace, use_adrenal=True, gap_mode=mode, seed=31)

    standard = {m: run(0.80, m) for m in ("plastic", "bio_gated", "bio_replaced")}
    total = {m: run(1.00, m) for m in ("plastic", "bio_gated", "bio_replaced")}
    for res in (*standard.values(), *total.values()):
        assert res["ledger_error"] < 1e-9
    # A partial knockout leaves the lesion fed: little depolarization, junctions stay open.
    for m in ("bio_gated", "bio_replaced"):
        assert standard[m]["lesion_depolarized"] < 0.05
        assert standard[m]["mean_tile_gate"] > 0.95
    # A total knockout starves the pumps: the lesion depolarizes, voltage gating closes the
    # junctions around it, and rescue flow collapses compared with the fuel-only rule.
    for m in ("bio_gated", "bio_replaced"):
        assert total[m]["lesion_depolarized"] > 0.3
        assert total[m]["other_depolarized"] < 0.05
        assert total[m]["gap_flow"] < 0.5 * total["plastic"]["gap_flow"]
        assert total[m]["essential"] < total["plastic"]["essential"]
