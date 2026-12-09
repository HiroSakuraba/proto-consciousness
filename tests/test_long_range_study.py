import pytest

from proto_consciousness.long_range_study import ARMS, FAR_ARMS, Case, make_tissue, run_trial
from proto_consciousness.vesicles import VesicleChannel


def test_long_trial_uses_exact_size_and_cross_boundary_distance():
    body, sites = make_tissue(Case(28, 80, 1), ARMS["native_crest"])
    assert body.network.size == 2056
    assert sum(body.patch_of(node) == 0 for node in range(body.network.size)) == 1028
    assert body.site in sites
    assert all(body.patch_of(node) == 1 for node in sites)
    assert body.network.distance(body.site, body.witness) == 28


def test_early_and_delayed_responses_share_arrival_in_paid_sham():
    case = Case(4, 48, 1, sham=True)
    delayed = run_trial(case, ARMS["retry_open_relay"])
    early = run_trial(case, ARMS["retry_open_early"])
    assert delayed["warning_arrival"] == early["warning_arrival"]
    assert early["warning_dispatch"] == early["warning_arrival"]
    assert delayed["warning_dispatch"] == 40
    assert delayed["prepared_cell_ticks"] < early["prepared_cell_ticks"]
    for trial in (early, delayed):
        assert trial["viability"] is None
        assert trial["warning_energy"] > 0
        assert trial["energy_error"] < 1e-5


def test_distributed_senders_use_distinct_paid_sources_at_equal_distance(monkeypatch):
    case = Case(28, 80, 1)
    release = VesicleChannel.release
    distances = {}
    prices = []

    def observe(channel, body, source, target, *args, **kwargs):
        distances[source] = body.network.distance(source, target)
        before = channel.release_energy
        token = release(channel, body, source, target, *args, **kwargs)
        prices.append(channel.release_energy - before)
        return token

    monkeypatch.setattr(VesicleChannel, "release", observe)
    distributed = run_trial(case, FAR_ARMS["eight_several_senders"])
    assert len(distances) == distributed["warning_packets_sent"] == 8
    assert set(distances.values()) == {28}
    assert prices == pytest.approx([prices[0]] * 8)
    assert prices[0] > 0
    assert distributed["energy_error"] < 1e-5
