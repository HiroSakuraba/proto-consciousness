from proto_consciousness import caregiving_onset_study as co


def _by_day(arm, seed=30_000):
    return {t["day"]: t for t in co.run(arm, seed)["tests"]}


def test_instructive_pruning_switches_caregiving_on_overnight():
    t = _by_day("normal")
    assert t[14]["rescue"] < 0.1 and t[15]["rescue"] > 0.4  # a step between P14 and P15
    assert t[14]["tsi"] < 0 < t[15]["tsi"]  # tuning flips from caregiver to dependent
    assert t[14]["gal_convergence"] > 50 and t[15]["gal_convergence"] < 25  # inputs pruned
    assert t[15]["gal_mature_fraction"] > t[14]["gal_mature_fraction"]
    assert t[15]["bystander_convergence"] == t[14]["bystander_convergence"]  # cell-type specific
    assert t[40]["rescue"] > 0.4


def test_microglia_are_needed_to_build_the_circuit_not_to_run_it():
    chronic, transient, adult = _by_day("chronic_ablation"), _by_day("transient_ablation"), _by_day("adult_ablation")
    assert max(x["rescue"] for x in chronic.values()) < 0.1
    assert transient[15]["rescue"] < 0.1 and transient[19]["rescue"] > 0.4 and transient[40]["rescue"] > 0.4
    assert adult[40]["rescue"] > 0.4


def test_activation_before_remodeling_and_silencing_after_do_what_the_paper_saw():
    assert _by_day("early_activation")[14]["rescue"] < 0.2
    assert _by_day("hub_silenced")[15]["rescue"] == 0.0


def test_activity_dependent_rules_do_not_produce_onset():
    for arm in ("rule_H", "rule_Q"):
        assert max(x["rescue"] for x in _by_day(arm).values()) < 0.2
