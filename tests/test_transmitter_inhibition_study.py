import numpy as np

from proto_consciousness.transmitter_battery_core import make_world, simulate
from proto_consciousness.transmitter_inhibition_study import (
    interference, mechanism_probe, readout, variant,
)
from proto_consciousness.transmitter_study import RELEASE_COST


def test_capping_and_faster_recovery_reduce_carried_inhibition():
    linear = mechanism_probe(variant("linear_zero"), 53000, coherent=True, delay=4)
    capped = mechanism_probe(variant("capped_zero"), 53000, coherent=True, delay=4)
    fast = mechanism_probe(variant("fast_capped_zero"), 53000, coherent=True, delay=4)
    assert linear["inhibition_after_burst"] > capped["inhibition_after_burst"] > fast["inhibition_after_burst"]
    assert linear["clean_increment"] == capped["clean_increment"] == fast["clean_increment"]
    assert fast["clean_increment"] > 0


def test_clearance_and_dropped_transmission_are_debited():
    world = make_world(53000)
    _, arriving, intended = interference(world, "drop")
    assert arriving.sum() < intended.sum()
    zero, release = readout(world, "drop", variant("capped_zero"))
    active, spent = readout(world, "drop", variant("capped_low"))
    np.testing.assert_allclose(release, intended * RELEASE_COST)
    assert spent.sum() > release.sum()
    for cue, cost in ((zero, release), (active, spent)):
        assert simulate(world, cue, threshold=0.15, charge=cost).error < 1e-8
