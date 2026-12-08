import pytest

from proto_consciousness.adaptive_relay import Network, edge, seed_ring
from proto_consciousness.embodied_study import SIZE, region
from proto_consciousness.tissue_study import WarningCase, WarningPackets, experiment, warning_episode
from proto_consciousness.vesicles import VesicleChannel, VesicleRule, VesicleTissue


SIGNAL = ("watch", "shortfall")


def detached_links():
    return {link for link in seed_ring(SIZE) if region(link[0]) == region(link[1])}


def make_body(channel, **kwargs):
    return VesicleTissue(Network(SIZE, detached_links()), 1, False, site=16, witness=0,
                         channel=channel, **kwargs)


def test_accepted_packet_delivers_signal_and_conserved_cargo_without_a_link():
    channel = VesicleChannel(1)
    body = make_body(channel)
    donor_before = body.node_reserves[0]
    token = channel.release(body, 0, 16, SIGNAL, 0.7)
    assert token is not None
    assert token not in channel.received
    assert channel.in_transit_energy == pytest.approx(0.7)
    assert body.node_reserves[0] == pytest.approx(donor_before - 0.7 - channel.release_energy)
    assert body.energy_error < 1e-9
    arrived = body.await_offer(token, 10)
    assert arrived is not None and arrived.signal == SIGNAL
    assert body.tick == 9
    assert channel.delivered_energy == pytest.approx(0.56)
    assert channel.unpack_energy == pytest.approx(0.12)
    assert channel.in_transit_energy == 0
    assert 16 not in body.network.neighbors[0]
    assert body.energy_error < 1e-9


def test_release_cooldown_is_shared_by_one_organism_but_not_the_other():
    body = make_body(VesicleChannel(1))
    channel = body.channel
    assert channel.release(body, 0, 16, SIGNAL, 0) is not None
    assert channel.release(body, 1, 16, SIGNAL, 0) is None
    assert channel.release(body, 16, 0, SIGNAL, 0) is not None
    for _ in range(2):
        body.advance()
    assert channel.release(body, 0, 16, SIGNAL, 0) is None
    body.advance()
    assert channel.release(body, 0, 16, SIGNAL, 0) is not None
    assert channel.cooldown_blocked == 2
    assert channel.sent == 3


@pytest.mark.parametrize(
    "seed,ttl,intake,counter",
    [(0, 9, True, "lost"), (1, 9, False, "rejected"), (1, 2, True, "expired")],
)
def test_bypassed_lost_and_rejected_cargo_never_enriches_recipient(seed, ttl, intake, counter):
    channel = VesicleChannel(seed, VesicleRule(ttl=ttl))
    body = make_body(channel, permit_intake=intake)
    token = channel.release(body, 0, 16, SIGNAL, 0.7)
    assert token is not None
    assert body.await_offer(token, 12) is None
    assert getattr(channel, counter) == 1
    assert channel.packaged_energy == pytest.approx(0.7)
    assert channel.delivered_energy == channel.in_transit_energy == channel.unpack_energy == 0
    assert body.energy_error < 1e-9


def test_channel_does_not_create_or_use_a_formed_link():
    network = Network(SIZE, detached_links() | {edge(0, 16)})
    body = VesicleTissue(network, 1, False, site=16, witness=0)
    before = body.node_reserves.copy()
    assert body.channel.release(body, 0, 16, SIGNAL, 0.7) is None
    assert body.node_reserves == before
    assert body.channel.sent == 0
    assert edge(0, 16) in network.links


def test_warning_and_cargo_can_be_separated_across_disconnected_organisms():
    case = WarningCase(9, 17, 8, 8, True, (), seed=0)

    def run(packets):
        return warning_episode(case, Network(SIZE, detached_links()), send_cue=packets.signal,
                               clamp_boundary=False, turnover=False, packets=packets)

    message = run(WarningPackets())
    energy = run(WarningPackets(signal=False, energy=0.9))
    combined = run(WarningPackets(energy=0.9))
    rejected = run(WarningPackets(energy=0.9, accept=False))
    assert message.cue_received and message.prepared_in_time
    assert message.packet_metrics["packet_energy_before_load"] == 0
    assert not energy.cue_received and not energy.prepared_in_time
    assert energy.packet_metrics["packet_energy_before_load"] > 0
    assert combined.cue_received and combined.packet_metrics["packet_energy_before_load"] > 0
    assert not rejected.cue_received
    assert rejected.packet_metrics["packets_rejected"] == 1
    assert rejected.packet_metrics["packet_energy_before_load"] == 0
    assert combined.crossing == energy.crossing == ()


def test_optional_sweep_adds_disconnected_controls_without_opening_crossing_links():
    report = experiment(1, 4, 2, 4, vesicles=True)
    warnings = report["warning"]
    assert warnings["isolated_no_packet"]["received"] == 0
    assert warnings["isolated_packet_message"]["received"] > 0
    assert warnings["isolated_packet_message"]["gateway_pairs"] == []
    assert warnings["isolated_packet_rejected"]["packets_accepted"] == 0
    assert warnings["isolated_packet_rejected"]["packets_rejected"] > 0
    diagnoses = report["diagnostics"]["shifted_region"]
    assert diagnoses["isolated_local_probes"]["remote_read"] == 0
    assert diagnoses["isolated_packet_message_energy"]["max_energy_error"] < 1e-9
