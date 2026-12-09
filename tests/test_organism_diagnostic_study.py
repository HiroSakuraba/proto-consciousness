import pytest

from proto_consciousness.organism_diagnostic_study import ISSUES, POLICIES, TTL, Receipt, Record, trial


def test_diagnostic_record_checks_provenance_age_and_conflicting_reports():
    record = Record()
    first = Receipt("depot", 1, 0, False)
    record.deliver(first, 2)
    record.deliver(first, 3)
    record.deliver(Receipt("depot", 2, 3, True), 4)
    assert record.rejected == 1
    assert record.evidence("depot", 4, corroborate=True) is None
    assert record.evidence("depot", 4, corroborate=False) is True
    record.deliver(Receipt("depot", 3, 0, False), TTL + 1)
    assert record.rejected == 2
    assert record.evidence("depot", TTL + 1, corroborate=True) is True


def test_matrix_matches_initial_outages_and_conserves_resources():
    assert len(ISSUES) == 12
    for issue in ISSUES:
        rows = [trial(1601, 12, issue, policy) for policy in POLICIES]
        assert len({row["first_remote"] for row in rows}) == 1
        assert all(row["energy_error"] < 1e-9 for row in rows)
        if issue.satiation:
            assert all(row["dry_while_satiated"] == issue.satiation for row in rows)
            assert all(row["scouts"] == 0 and row["costs"]["diagnosis"] == 0 for row in rows)
        if issue.replay:
            assert rows[-1]["rejected"] > 0


def test_confirmed_empty_depot_prevents_an_unproductive_bridge():
    issue = next(issue for issue in ISSUES if issue.name == "empty_depot")
    results = [trial(seed, 12, issue, "record") for seed in range(1600, 1608)]
    assert sum(row["scouts"] for row in results) < len(results)
    assert all(row["costs"]["diagnosis"] == pytest.approx(0.072) for row in results)
