import pytest

from proto_consciousness.conditioning_study import HISTORIES, WASHOUTS, run_pair, training_schedule


@pytest.mark.parametrize("seed", [0, 1, 10])
def test_training_matches_exposure_but_changes_cue_contingency(seed):
    schedule = training_schedule(seed, blocks=4)
    assert len(schedule) == 16
    for start in range(0, len(schedule), 4):
        block = schedule[start:start + 4]
        assert sum(shortage for shortage, _, _ in block) == 2
        assert sum(shuffled for _, _, shuffled in block) == 2
        assert all(shortage == paired for shortage, paired, _ in block)
        assert sum(shortage and shuffled for shortage, _, shuffled in block) == 1


def test_probe_replays_same_packet_draw_and_explicit_notice_can_prepare():
    row = run_pair((512, 1), blocks=1)
    for name in HISTORIES:
        assert row["training"][name]["shortages"] == row["training"][name]["cues_sent"] == 2
    for quiet in WASHOUTS:
        for condition in ("natural", "storage_matched"):
            histories = row["washouts"][str(quiet)]["outcomes"][condition]
            for trials in histories.values():
                assert trials["cue"]["opened_before_onset"]
                assert trials["cue"]["packet_energy"] == pytest.approx(trials["explicit_warning"]["packet_energy"])
                assert trials["cue"]["prepared_before_onset"] == 0
                assert trials["explicit_warning"]["prepared_before_onset"] == 1
                assert trials["silent"]["packet_energy"] == 0
                assert trials["shifted_shortage"]["exposed_below_floor"] > 0
                assert min(trial["minimum_ambient_stock"] for trial in trials.values()) > 0
                assert max(trial["energy_error"] for trial in trials.values()) < 1e-6
