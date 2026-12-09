import pytest

from proto_consciousness.reserve_goal_study import (
    FLOOR, GOAL_TICKS, RENEWAL_COST, ReserveTissue, acquire, challenge, history_schedules, quiet_schedule,
)


def test_matched_training_energy_can_write_distinct_reserve_targets():
    seed = 1900
    schedules = history_schedules(seed)
    trained = acquire(seed)
    assert sum(schedules["steady"]) == pytest.approx(sum(schedules["interrupted"]))
    assert trained["steady"]["target"] == FLOOR
    assert trained["interrupted"]["target"] > FLOOR + 0.5
    assert max(row["energy_error"] for row in trained.values()) < 1e-9


@pytest.mark.parametrize("start", ["below", "above"])
def test_intact_transplant_and_single_carrier_repair_keep_the_donor_target(start):
    seed = 1900
    trained = acquire(seed)
    inlet = quiet_schedule(seed, GOAL_TICKS)
    intact = challenge(seed, trained, "interrupted", "retained", start, inlet)
    transplant = challenge(seed, trained, "steady", "swapped", start, inlet)
    partial = challenge(seed, trained, "interrupted", "one_carrier_erased", start, inlet)
    erased = challenge(seed, trained, "interrupted", "erased", start, inlet)
    sham = challenge(seed, trained, "interrupted", "renewal_blocked", start, inlet)
    assert intact["rows"] == transplant["rows"] == partial["rows"]
    assert intact["settled"]
    assert intact["tail_reserve"] > sham["tail_reserve"] > erased["tail_reserve"]
    assert intact["maintenance"] == sham["maintenance"]
    assert max(row["energy_error"] for row in (intact, transplant, partial, erased, sham)) < 1e-9


def test_arriving_surplus_funds_a_write_after_local_fuel_is_exhausted():
    tissue = ReserveTissue(0.0)
    for _ in range(3):
        assert tissue.advance(0.0)["maintenance"] == 0
    row = tissue.advance(0.80)
    assert row["maintenance"] == RENEWAL_COST
    assert row["target"] > FLOOR
    assert tissue.reserve >= 0.0
