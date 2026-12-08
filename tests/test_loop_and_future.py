"""Simulator schedule, the stage seams, and the runner."""

import numpy as np

from proto_consciousness.future import STAGES, AccessSuite, LearningTrack, LightCone, Workspace
from proto_consciousness.physics import TransferRequest
from proto_consciousness.runner import main, render
from proto_consciousness.simulator import Arena, Simulator, make_single, make_unit


def test_async_schedule_is_deterministic_for_a_seed():
    def run(seed: int):
        units = [make_unit(i, energy=e) for i, e in enumerate((12.0, 4.0, 9.0, 7.0))]
        sim = Simulator(units, Arena(rows=1, cols=4, sigma_e=0.0, sigma_t=0.0, source=30.0), seed=seed, schedule="async")
        sim.step(
            {i: "rest" for i in range(4)},
            [
                TransferRequest(0, 1, 5.0, tid=1),
                TransferRequest(1, 2, 6.0, tid=2),
                TransferRequest(2, 3, 4.0, tid=3),
                TransferRequest(3, 0, 3.0, tid=4),
            ],
        )
        return [u.E for u in sim.units], sim.conservation_error()

    first, err = run(5)
    second, _err2 = run(5)
    assert first == second
    assert abs(err) < 1e-9


def test_sensing_noise_is_seeded_and_recorded():
    def hats(seed: int):
        sim = make_single(energy=20.0, heat=30.0)
        sim.arena.sigma_e = 0.5
        sim.arena.sigma_t = 0.5
        sim.rng = np.random.Generator(np.random.PCG64(seed))
        sim.step({0: "rest"})
        packet = sim.provenance[-1]
        return packet["E_hat"], packet["T_hat"], packet["provenance"]

    assert hats(3) == hats(3)
    assert hats(3) != hats(4)
    assert hats(3)[2] == "sensor"


def test_workspace_hook_is_empty_and_later_stages_are_not_implemented():
    sim = make_single()
    sim.learning_track = LearningTrack()
    sim.step({0: "rest"})
    assert sim.workspace_calls == 1
    assert sim.learning_declined is True
    assert Workspace().contest([]) == []
    try:
        Workspace().contest([{"id": 1}])
    except NotImplementedError:
        pass
    else:
        raise AssertionError("a non-empty contest should not be silently dropped")
    try:
        LightCone().score(8, 1, 1)
    except NotImplementedError:
        pass
    else:
        raise AssertionError("light-cone scoring is stage G")
    try:
        AccessSuite().run("bind")
    except NotImplementedError:
        pass
    else:
        raise AssertionError("access tests are stage F")
    status = {spec.stage: spec.status for spec in STAGES}
    assert status["A"] == "implemented"
    assert status["B"] == "implemented"
    assert status["H"] == "documentation_only"
    assert status["C"] == "implemented"
    assert status["D"] == "implemented"
    for stage in "EFG":
        assert status[stage] == "deferred"


def test_runner_lists_every_pass_condition():
    text, ok = render()
    assert ok
    for phrase in (
        "Energy transfers balance",
        "different history",
        "different probe decision",
        "risk cost",
        "message cut",
        "which information",
        "third cause",
        "before local distress",
        "opacity ablation",
        "untrained combined constraint",
        "matching initial errors",
        "correlated brownout",
        "Welfare log",
        "H. Theory-specific",
    ):
        assert phrase in text
    assert "FAIL" not in text
    assert main() == 0
