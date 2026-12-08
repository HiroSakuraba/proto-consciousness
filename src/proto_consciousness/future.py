"""Seams for stages C–G, the learning track, and stage H.

Nothing in this module is a result. The simulator calls the workspace hook
so a later one-slot contest can sit in the tick without a rewrite, and it
will not take actions from a learning track until that track reports itself
ready. Stage H and the welfare review are documentation; see the README.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StageSpec:
    stage: str
    title: str
    status: str
    summary: str


STAGES: tuple[StageSpec, ...] = (
    StageSpec("A", "One loop", "implemented", "Single unit, two-cause arena, energy ledger, bounded g, Bayesian table, hand-written policy."),
    StageSpec("B", "Collective inference", "implemented", "Complementary probes, 8-unit lattice, communication cost, residual monitor."),
    StageSpec("C", "Anticipation, body, and repair", "implemented", "Slow regional states, both couplings, delayed shortages, mutable links, opacity ablation."),
    StageSpec("D", "Organism as a target of inference", "implemented", "Diagnostic probes, learned fault likelihoods, correlated brownouts, abstention."),
    StageSpec("E", "Collective attention", "deferred", "One-slot workspace, delayed relays, priority against R_local."),
    StageSpec("F", "Flexible access", "deferred", "Bound records, rehearsal, query interface, attention model."),
    StageSpec("G", "Growth", "deferred", "Same rules at 8, 32, and 128 units. Welfare review before scaling past 32."),
    StageSpec("H", "Theory-specific substrate experiments", "documentation_only", "No hardware port. No pass condition here is a claim of experience. Welfare review required before physical stakes."),
)


class LearningTrack:
    """Matched NCA or message-passing track. Not trained in this pass.

    The design asks for learned control only after hand-written forecasts are
    already useful. ``ready`` stays false so the simulator keeps the
    hand-written policy.
    """

    name = "untrained"

    def ready(self) -> bool:
        return False

    def predict(self, history, action):
        raise NotImplementedError(
            "No predictor is trained in this pass. Fit one on short rollouts of this simulator first."
        )

    def act(self, observation, g):
        raise NotImplementedError(
            "Learned control stays off until predict() has been checked against the simulator."
        )


class Workspace:
    """One-slot contest. Stage E fills this in. Stage A/B send no reports."""

    def contest(self, reports: list) -> list:
        if reports:
            raise NotImplementedError("Workspace selection is stage E.")
        return []


class LightCone:
    """Operational cognitive-light-cone surface. Scoring is stage G."""

    def __init__(self) -> None:
        self.bins: list[tuple[int, int]] = []

    def score(self, body_size: int, separation: int, horizon: int) -> dict:
        raise NotImplementedError(
            "Light-cone sweeps are stage G. Gates have to be frozen on a pilot set before any bin is counted."
        )


class AccessSuite:
    """Access-consciousness comparisons. Stage F."""

    def run(self, name: str) -> dict:
        raise NotImplementedError(f"Access test {name!r} is stage F and is not run in this pass.")
