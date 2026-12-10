
import numpy as np

from proto_consciousness.transmitter_battery_core import CUTOVER, make_world
from proto_consciousness.transmitter_selective_insulation import UPKEEP, act, bank, wire


def test_sparse_budgets_and_causal_reassignment():
    world = make_world(56001, reverse=True)
    initial = world.starts * 0.55
    adaptive = wire(world, initial, "predictive", 56001)
    alternate = initial.copy()
    alternate[CUTOVER:] = 0.55
    changed = wire(world, alternate, "predictive", 56001)
    np.testing.assert_array_equal(adaptive.active[:CUTOVER + 1], changed.active[:CUTOVER + 1])
    for policy in ("fixed", "random", "predictive"):
        wiring = wire(world, initial, policy, 56001)
        assert not (wiring.active & ~world.links).any()
        assert wiring.active[CUTOVER:].sum() == adaptive.active[CUTOVER:].sum()
        assert wiring.active.sum(axis=2).max() == 1


def test_price_replay_keeps_topology_and_warning_decisions_fixed():
    world, inputs = bank(56001, "extra")
    high = act(world, inputs, "fixed", (0.12, 0.15), upkeep=2 * UPKEEP)
    free = act(world, inputs, "fixed", (0.12, 0.15), upkeep=0.0)
    np.testing.assert_array_equal(high.actions, free.actions)
    np.testing.assert_array_equal(inputs["directed_bare"][2].active, inputs["fixed"][2].active)
    assert high.signaling > free.signaling
    assert max(high.error, free.error) < 1e-8
