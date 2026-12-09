import pytest

from proto_consciousness.repeated_lesion_study import LESIONS, POLICIES, run_trial, update_cut_belief


def test_repeated_lesions_keep_the_body_and_budget_with_matched_dry_receipts():
    runs = [run_trial(1202, 16, policy) for policy in POLICIES]
    baseline = runs[0]
    for run in runs:
        assert len(run["lesions"]) == LESIONS
        assert run["initial_total"] == baseline["initial_total"]
        assert all(row["initial_dry_receipt"] for row in run["lesions"])
        assert [row["backup_cut"] for row in run["lesions"]] == [row["backup_cut"] for row in baseline["lesions"]]
        for previous, current in zip(run["lesions"], run["lesions"][1:]):
            assert previous["ending_supply"] == current["starting_supply"]
            assert previous["ending_port_bank"] - current["port_refill"] == pytest.approx(current["ending_port_bank"])
        assert run["energy_error"] < 1e-9


def test_history_and_fresh_probes_pay_for_identical_observations():
    history = run_trial(1202, 12, "history_probe")["lesions"]
    fresh = run_trial(1202, 12, "paid_probe")["lesions"]
    assert history[0] == fresh[0]
    assert [row["reply"] for row in history] == [row["reply"] for row in fresh]
    assert all(row["costs"]["probe"] == pytest.approx(0.012) for row in (*history, *fresh))
    assert any(row["prior_cut"] != 0.5 for row in history[1:])
    assert update_cut_belief(0.3, None) == 0.3
    assert update_cut_belief(0.5, False) == pytest.approx(8 / 9)
