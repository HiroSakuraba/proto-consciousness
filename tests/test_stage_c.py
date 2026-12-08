"""Stage C mechanisms, then the five pass conditions.

Gates are the alarms and the one-hop travel rule in stage_c.py. The tests
compare each policy with its control. They do not treat Result.passed as the
measurement.
"""

from proto_consciousness.stage_c import (
    ALARM_E,
    COOL_BASE,
    COOL_NEED,
    COOL_PER_UNIT,
    COOL_SPIKE,
    HEAT_COMFORT,
    HEAT_DISTRESS,
    SHORTAGE_GIFT,
    SHORTAGE_HOPS,
    coupling_separation,
    failure_boundary,
    memory_versus_structure,
    mutable_connection,
    noisy_strain_is_seeded,
    opacity,
    organs_coordinate,
    preparation_before_distress,
    quantize,
    run_coupling,
)


def test_mechanisms_are_separable_before_the_combined_episode():
    coupling = coupling_separation()
    shortage = preparation_before_distress()
    repair = mutable_connection()
    # Each mechanism returns its own numbers. None of these is the combined row.
    assert coupling.condition.startswith("Slow regional")
    assert coupling.details["tw_error"] < coupling.details["ff_error"] / 2.0
    assert coupling.details["bytes_up"] == coupling.details["ff_bytes_up"]
    assert coupling.details["bytes_down"] == coupling.details["bytes_up"]
    assert coupling.details["preserved"] == 1.0
    assert shortage.details["delivery_tick"] == SHORTAGE_HOPS
    assert repair.details["strain_tick"] == 1
    assert repair.details["feedback_tick"] == 2
    assert coupling.passed and shortage.passed and repair.passed


def test_preparation_precedes_distress_and_the_controls_do_not():
    result = preparation_before_distress()
    d = result.details
    assert d["prep_tick"] == 0
    assert d["delivery_tick"] == SHORTAGE_HOPS
    assert d["distress_tick"] == -1
    assert d["final_energy"] >= ALARM_E
    assert d["warning_to_action"] == 0
    assert d["nonanticipating_distress"] >= 0
    assert d["nonanticipating_prep"] >= d["nonanticipating_distress"]
    assert d["nonanticipating_final"] < ALARM_E
    assert d["risk_prep"] == -1
    assert d["risk_local_prep"] == 0
    assert d["false_alarm_waste"] == SHORTAGE_GIFT
    assert d["gated_false_alarm_waste"] == 0.0
    boundary = failure_boundary()
    assert [row["min_horizon"] for row in boundary] == [row["hops"] for row in boundary]
    assert result.passed


def test_mutable_body_restores_and_resets_pick_structure():
    repair = mutable_connection()
    assert repair.details["strain_open"] is True
    assert repair.details["static_open"] is False
    assert repair.details["fixed_open"] is False
    assert repair.details["feedback_open"] is True
    assert repair.details["strain_tick"] < repair.details["feedback_tick"]
    resets = memory_versus_structure()
    assert resets.details["trained_open"] == 1.0
    assert resets.details["memory_reset_open"] == 1.0
    assert resets.details["structure_reset_open"] == 0.0
    assert resets.details["shuffled_open"] == 0.0
    assert resets.details["static_open"] == 0.0
    assert resets.details["structure_label"] == 1.0
    assert resets.details["memory_label"] == 0.0
    assert resets.details["trained_conductance"] == 1.0
    assert repair.passed and resets.passed


def test_opacity_keeps_delivery_and_loses_the_new_discrimination():
    result = opacity()
    d = result.details
    assert d["trained_delivery_with_readout"] == 1.0
    assert d["trained_delivery_silenced"] == 1.0
    assert d["test_choice_with_readout"] == d["fatigued_index"]
    assert d["test_choice_silenced"] != d["fatigued_index"]
    assert result.passed
    noise = noisy_strain_is_seeded(0)
    assert noise["match"] is True
    assert noise["above_repair_threshold"] is True
    assert noisy_strain_is_seeded(0)["reading"] == noise["reading"]
    assert noisy_strain_is_seeded(1)["reading"] != noise["reading"]


def test_combined_constraint_against_solos_and_the_failure_boundary():
    result = organs_coordinate()
    d = result.details
    assert d["tw_heat"] <= 50.0
    assert d["ff_heat"] <= 50.0
    assert d["tw_waste"] < d["ff_waste"]
    assert d["ff_units"] == quantize(float(COOL_NEED), 0.0, 15.0, bits=2)
    assert d["solo_cooler_heat"] > 50.0
    assert d["solo_hauler_heat"] == COOL_BASE + COOL_SPIKE
    assert d["static_heat"] > 50.0
    assert d["late_prep"] >= d["late_distress"]
    assert d["late_distress"] == 6
    assert d["risk_prep"] == 6
    assert d["fixed_heat"] > 50.0
    assert d["feedback_waste"] > d["tw_waste"]
    assert d["severed_heat"] >= HEAT_DISTRESS
    assert d["forecast_preserved"] == 1.0
    # Comfort and distress lines are the ones declared with the mechanism.
    uncooled = COOL_BASE + COOL_SPIKE
    assert uncooled >= HEAT_DISTRESS
    assert COOL_BASE + max(0.0, COOL_SPIKE - COOL_PER_UNIT * COOL_NEED) <= HEAT_COMFORT
    tw = run_coupling("two_way", steps=2)
    ff = run_coupling("feedforward", steps=2)
    assert tw.bytes_up == ff.bytes_up and tw.updates == ff.updates
    assert result.passed
