"""Action-conditioned sensing of physical disturbances on the 2,056-cell body."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from math import log2
from random import Random
from statistics import mean

from .long_range_study import Arm, Case, LongTrialTissue, make_tissue
from .tissue import NODE_CAP

CAUSES = ("external", "internal", "sham", "mixed")
ACTIONS = ("wait", "pause_work", "probe_remote")
POLICIES = ("wait", "pause_work", "probe_remote", "random", "active")
START = 5
DECISION = 9
OBSERVE = 35
STOP = 44
PAUSE_TICKS = 4
PAUSE_COST = 0.10
PACKET = "intake_sample"


@dataclass
class SensorTissue(LongTrialTissue):
    intake_readings: dict[int, float] = field(default_factory=dict, init=False)

    def ambient_inflow(self, node: int, patch: int) -> float:
        inflow = super().ambient_inflow(node, patch)
        if node == self.site or node == self.witness:
            self.intake_readings[node] = min(inflow, NODE_CAP - self.node_reserves[node], self.source)
        return inflow


def entropy(probabilities: tuple[float, ...]) -> float:
    return -sum(p * log2(p) for p in probabilities if p > 0)


def normalize(weights) -> tuple[float, ...]:
    weights = tuple(weights)
    total = sum(weights)
    return tuple(weight / total for weight in weights)


@dataclass
class ActionModel:
    cues: Counter = field(default_factory=Counter)
    outcomes: Counter = field(default_factory=Counter)
    counts: Counter = field(default_factory=Counter)
    mean_costs: dict[str, float] = field(default_factory=dict)

    @classmethod
    def fit(cls, rows: list[dict]) -> ActionModel:
        model = cls()
        for row in rows:
            cause, action, cue = row["cause"], row["action"], row["cue"]
            model.counts[cause, action, cue] += 1
            model.outcomes[cause, action, cue, row["outcome"]] += 1
            if action == "wait":
                model.cues[cause, cue] += 1
        model.mean_costs = {
            action: mean(row["probe_energy"] + row["paused_work"] for row in rows
                         if row["action"] == action)
            for action in ACTIONS
        }
        return model

    def prior(self, cue: int) -> tuple[float, ...]:
        return normalize(
            (1 + self.cues[cause, cue]) / (3 + sum(self.cues[cause, c] for c in range(3)))
            for cause in CAUSES
        )

    def likelihood(self, cause: str, action: str, cue: int, outcome: int) -> float:
        # 3 local trend bins × 3 remote states (missing, low, normal).
        return (0.5 + self.outcomes[cause, action, cue, outcome]) / (
            4.5 + self.counts[cause, action, cue]
        )

    def posterior(self, prior: tuple, action: str, cue: int, outcome: int) -> tuple[float, ...]:
        return normalize(p * self.likelihood(cause, action, cue, outcome)
                         for p, cause in zip(prior, CAUSES, strict=True))

    def information_gain(self, prior: tuple, action: str, cue: int) -> float:
        expected_entropy = 0.0
        for outcome in range(9):
            chance = sum(p * self.likelihood(cause, action, cue, outcome)
                         for p, cause in zip(prior, CAUSES, strict=True))
            expected_entropy += chance * entropy(self.posterior(prior, action, cue, outcome))
        return max(0.0, entropy(prior) - expected_entropy)


@dataclass(frozen=True)
class Hypothesis:
    cause: str
    probability: float
    evidence_source: str


@dataclass
class HypothesisBuffer:
    """Only the two highest-scoring action proposals occupy the workspace."""
    incumbent: Hypothesis | None = None
    challenger: Hypothesis | None = None
    revisions: int = 0

    def revise(self, probabilities: tuple[float, ...], evidence_source: str) -> None:
        ranked = sorted(zip(CAUSES, probabilities, strict=True), key=lambda pair: -pair[1])
        first, second = (Hypothesis(cause, probability, evidence_source)
                         for cause, probability in ranked[:2])
        self.revisions += int(self.incumbent is not None and self.incumbent.cause != first.cause)
        self.incumbent, self.challenger = first, second


def trend_bin(value: float) -> int:
    return 0 if value < -0.20 else 2 if value > 0.10 else 1


def advance_world(body: SensorTissue, cause: str, rng: Random,
                  treatment: str = "none") -> tuple[float, float, float]:
    """Apply a finite inlet shock and optional work, then settle real tissue energy."""
    # Hold random draws constant across actions, including across skipped loads.
    inlet_site = rng.uniform(0.11, 0.18)
    inlet_witness = rng.uniform(0.08, 0.19)
    background = rng.uniform(0.08, 0.24)
    optional = rng.uniform(0.19, 0.32)
    essential = rng.uniform(0.10, 0.18)
    # Raise offered essential work during the scoring window. Otherwise the
    # low background demand has a service ceiling even when attribution fails.
    if body.tick >= OBSERVE:
        essential += 0.26
    inside = body.tick >= START and cause in ("internal", "mixed")
    external = body.tick >= START and cause in ("external", "mixed")
    body.inflow_local[body.site] = inlet_site * (0.16 if external else 1.0)
    body.inflow_local[body.witness] = inlet_witness * (0.38 if external else 1.0)
    paused = treatment == "curtail"
    curtailed = optional if inside and paused else 0.0
    body.apply_load(body.site, background + (optional if inside and not paused else 0.0))
    unserved = body.apply_load(body.site, essential)
    body.advance()
    return essential - unserved, curtailed, essential


def run_trial(seed: int, separation: int, cause: str, policy: str,
              model: ActionModel | None = None) -> dict:
    body, _ = make_tissue(Case(separation, 48, seed), Arm(packet_ttl=24), tissue_type=SensorTissue)
    rng = Random(seed + 6053)
    sensor_rng = Random(seed + 8871)
    for _ in range(DECISION):
        previous = body.node_reserves[body.site]
        advance_world(body, cause, rng)
    cue = trend_bin(body.node_reserves[body.site] - previous + sensor_rng.gauss(0, 0.16))
    prior = model.prior(cue) if model else (0.25,) * len(CAUSES)
    board = HypothesisBuffer()
    board.revise(prior, "local_cue")
    first_hypothesis = board.incumbent
    if policy == "active":
        assert model is not None
        action = max(ACTIONS, key=lambda item: (
            model.information_gain(prior, item, cue) - 0.20 * model.mean_costs[item]
        ))
    else:
        action = Random(seed + 1933).choice(ACTIONS) if policy == "random" else policy
    arm_paid = action == "pause_work" and body.pay_at(body.site, PAUSE_COST)
    before_probe = body.node_reserves[body.site]
    read_trend = 0.0
    paused_work = 0.0
    remote = 0
    if action == "probe_remote":
        body.channel.release(body, body.site, body.witness, (PACKET, "request"), 0.0)
    while body.tick < OBSERVE:
        pausing = arm_paid and body.tick < DECISION + PAUSE_TICKS
        _, curtailed, _ = advance_world(body, cause, rng, "curtail" if pausing else "none")
        paused_work += curtailed
        if body.tick == DECISION + PAUSE_TICKS:
            read_trend = (body.node_reserves[body.site] - before_probe) / PAUSE_TICKS + sensor_rng.gauss(0, 0.10)
        offers = [offer for offer, _ in body.channel.received.values()]
        body.channel.received.clear()
        for offer in offers:
            if offer.signal == (PACKET, "request") and offer.recipient == body.witness:
                measured = body.intake_readings[body.witness] + sensor_rng.gauss(0, 0.035)
                reading = "low" if measured < 0.075 else "normal"
                body.channel.release(body, body.witness, body.site, (PACKET, reading), 0.0)
            if offer.source == body.witness and offer.signal in ((PACKET, "low"), (PACKET, "normal")):
                remote = 1 if offer.signal[1] == "low" else 2
    probe_energy = (PAUSE_COST if arm_paid else 0.0) + body.channel.release_energy + body.channel.unpack_energy
    outcome = 3 * trend_bin(read_trend) + remote
    posterior = model.posterior(prior, action, cue, outcome) if model else prior
    board.revise(posterior, "local_and_remote" if remote else "local_followup")
    diagnosis = board.incumbent.cause if board.incumbent.probability >= 0.45 else None
    response = "none"
    if diagnosis in ("external", "mixed"):
        if body.prepare(body.site, 1.5, STOP - OBSERVE):
            response = "prepare"
    elif diagnosis == "internal" and body.pay_at(body.site, PAUSE_COST):
        response = "curtail"
    service = offered_work = response_paused = 0.0
    while model is not None and body.tick < STOP:
        delivered, curtailed, offered = advance_world(body, cause, rng, response)
        service += delivered
        offered_work += offered
        response_paused += curtailed
    return {
        "seed": seed, "separation": separation, "cause": cause, "policy": policy,
        "cue": cue, "action": action, "outcome": outcome, "probe_energy": probe_energy,
        "paused_work": paused_work, "remote_received": remote != 0, "diagnosis": diagnosis,
        "prior": prior, "posterior": posterior, "initial_incumbent": asdict(first_hypothesis),
        "incumbent": asdict(board.incumbent), "challenger": asdict(board.challenger),
        "revisions": board.revisions,
        "response": response, "essential_service": service, "offered_work": offered_work,
        "response_paused_work": response_paused, "active_energy": body.active_energy,
        "energy_error": body.energy_error,
    }


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for separation in sorted({row["separation"] for row in rows}):
        summary[str(separation)] = {}
        for policy in POLICIES:
            trials = [row for row in rows if row["policy"] == policy and row["separation"] == separation]
            summary[str(separation)][policy] = {
                "trials": len(trials),
                "correct": sum(row["diagnosis"] == row["cause"] for row in trials),
                "wrong": sum(row["diagnosis"] not in (None, row["cause"]) for row in trials),
                "abstained": sum(row["diagnosis"] is None for row in trials),
                "brier": mean(sum((p - (c == row["cause"]))**2 for p, c in zip(row["posterior"], CAUSES))
                              for row in trials),
                "mean_service": mean(row["essential_service"] for row in trials),
                "mean_offered_work": mean(row["offered_work"] for row in trials),
                "mean_response_paused_work": mean(row["response_paused_work"] for row in trials),
                "mean_probe_energy": mean(row["probe_energy"] for row in trials),
                "mean_paused_work": mean(row["paused_work"] for row in trials),
                "remote_reads": sum(row["remote_received"] for row in trials),
                "revisions": sum(row["revisions"] for row in trials),
                "actions": dict(Counter(row["action"] for row in trials)),
                "max_energy_error": max(row["energy_error"] for row in trials),
            }
    return summary
